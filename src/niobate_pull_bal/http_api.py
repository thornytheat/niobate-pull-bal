"""Standard-library ThreadingHTTPServer API exposing lithium niobate alignment and journal endpoints."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from niobate_pull_bal.crystal_journal.contracts import (
    DuplicateShardError,
    OptimisticLockConflictError,
    ShardNotFoundError,
)
from niobate_pull_bal.melt_zscore.contracts import ScalerVersionMismatchError
from niobate_pull_bal.pipeline import NiobatePullPipeline
from niobate_pull_bal.pull_update.contracts import RecipeVersionLockError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness probe and active recipe version"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route inventory"},
    {
        "method": "POST",
        "path": "/niobate/ingest-align",
        "summary": "Ingest furnace shards, run deterministic reduction, ridge step, and five-state audit",
    },
    {"method": "GET", "path": "/niobate/journal", "summary": "Inspect WAL checkpoint, commits, and shards"},
    {
        "method": "POST",
        "path": "/niobate/retract-shard",
        "summary": "Atomically retract a committed furnace shard and roll back weights",
    },
    {
        "method": "POST",
        "path": "/niobate/publish-rule",
        "summary": "Publish a new process recipe generation and isolate accumulators",
    },
    {
        "method": "GET",
        "path": "/niobate/baseline",
        "summary": "Inspect system-adjudicated thermal baselines and adjudication events",
    },
)


class NiobateHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server bound to a shared NiobatePullPipeline instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: NiobatePullPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, NiobateRequestHandler)


class NiobateRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for lithium niobate crystal pulling endpoints."""

    server: NiobateHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            self._send_json(HTTPStatus.OK, self.server.pipeline.health_status())
            return
        if parsed.path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)})
            return
        if parsed.path == "/niobate/journal":
            self._send_json(HTTPStatus.OK, self.server.pipeline.journal_snapshot())
            return
        if parsed.path == "/niobate/baseline":
            query = parse_qs(parsed.query)
            recipe = query.get("recipe_version", [None])[0]
            self._send_json(HTTPStatus.OK, self.server.pipeline.baseline_snapshot(recipe_version=recipe))
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": parsed.path})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
            return

        if parsed.path == "/niobate/ingest-align":
            self._handle_ingest_align(body)
            return
        if parsed.path == "/niobate/retract-shard":
            self._handle_retract_shard(body)
            return
        if parsed.path == "/niobate/publish-rule":
            self._handle_publish_rule(body)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": parsed.path})

    def _handle_ingest_align(self, body: dict[str, Any]) -> None:
        required = ("commit_key", "shard_id", "expected_occ_version", "frames")
        missing = [key for key in required if key not in body]
        if missing:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "missing_fields", "fields": missing},
            )
            return
        try:
            result = self.server.pipeline.ingest_and_align(
                raw_frames=body["frames"],
                commit_key=str(body["commit_key"]),
                shard_id=str(body["shard_id"]),
                expected_occ_version=int(body["expected_occ_version"]),
                recipe_version=body.get("recipe_version"),
                window_start_ms=body.get("window_start_ms"),
                window_end_ms=body.get("window_end_ms"),
                chunk_size=int(body.get("chunk_size", 16)),
                verify_equivalence=bool(body.get("verify_equivalence", True)),
                batch_id=(str(body["batch_id"]) if body.get("batch_id") is not None else None),
                finalize_batch=bool(body.get("finalize_batch", False)),
            )
        except OptimisticLockConflictError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": "occ_conflict", "expected": exc.expected, "actual": exc.actual, "detail": str(exc)},
            )
            return
        except DuplicateShardError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "duplicate_shard", "detail": str(exc)})
            return
        except (RecipeVersionLockError, ScalerVersionMismatchError) as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "recipe_mismatch", "detail": str(exc)})
            return
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)

    def _handle_retract_shard(self, body: dict[str, Any]) -> None:
        shard_id = body.get("shard_id")
        if not shard_id:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing_fields", "fields": ["shard_id"]})
            return
        reason = str(body.get("reason", "late_furnace_retraction"))
        try:
            result = self.server.pipeline.retract_shard(shard_id=str(shard_id), reason=reason)
        except ShardNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "shard_not_found", "detail": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)

    def _handle_publish_rule(self, body: dict[str, Any]) -> None:
        recipe_version = body.get("recipe_version")
        if not recipe_version:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing_fields", "fields": ["recipe_version"]})
            return
        try:
            result = self.server.pipeline.publish_rule(
                recipe_version=str(recipe_version),
                l2_lambda=float(body.get("l2_lambda", 0.08)),
                learning_rate=float(body.get("learning_rate", 0.12)),
                max_grad_norm=float(body.get("max_grad_norm", 4.5)),
                reset_weights=bool(body.get("reset_weights", False)),
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_hyperparams", "detail": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str | Path = ":memory:",
) -> NiobateHTTPServer:
    """Instantiate a NiobateHTTPServer ready for serve_forever()."""
    pipeline = NiobatePullPipeline(db_path=db_path)
    return NiobateHTTPServer((host, port), pipeline)
