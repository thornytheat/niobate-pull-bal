"""Integration tests for CLI commands and standard-library HTTP API endpoints."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from niobate_pull_bal.boule_feed.service import synthesize_furnace_stream
from niobate_pull_bal.cli import execute_cli
from niobate_pull_bal.http_api import create_server


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = Path(self._tmpdir.name) / "api_journal.sqlite3"
        self.server = create_server(host="127.0.0.1", port=0, db_path=self._db_path)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self._thread.join(timeout=2.0)
        self._tmpdir.cleanup()

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        status, health = self._request("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"], "wal")
        self.assertEqual(health["occ_version"], 0)

        r_status, routes_body = self._request("GET", "/routes")
        self.assertEqual(r_status, 200)
        paths = {r["path"] for r in routes_body["routes"]}
        self.assertIn("/niobate/ingest-align", paths)
        self.assertIn("/niobate/retract-shard", paths)
        self.assertIn("/niobate/publish-rule", paths)

    def test_ingest_align_idempotency_and_occ_conflict(self) -> None:
        frames = [f.to_dict() for f in synthesize_furnace_stream(boules=16, seed=1403)]
        payload = {
            "commit_key": "http-ck-001",
            "shard_id": "http-shard-001",
            "expected_occ_version": 0,
            "chunk_size": 4,
            "frames": frames,
        }
        s1, r1 = self._request("POST", "/niobate/ingest-align", payload)
        self.assertEqual(s1, 200)
        self.assertFalse(r1["replayed"])
        self.assertEqual(r1["occ_version"], 1)
        self.assertTrue(r1["reconciliation"]["all_equivalent"])

        # Same commit_key replays idempotently.
        s2, r2 = self._request("POST", "/niobate/ingest-align", payload)
        self.assertEqual(s2, 200)
        self.assertTrue(r2["replayed"])
        self.assertEqual(r2["occ_version"], 1)

        # New commit_key with stale occ_version returns 409 conflict.
        stale = {**payload, "commit_key": "http-ck-002", "shard_id": "http-shard-002", "expected_occ_version": 0}
        s3, r3 = self._request("POST", "/niobate/ingest-align", stale)
        self.assertEqual(s3, 409)
        self.assertEqual(r3["error"], "occ_conflict")

    def test_retract_shard_and_journal_inspection(self) -> None:
        frames = [f.to_dict() for f in synthesize_furnace_stream(boules=12, seed=21)]
        self._request(
            "POST",
            "/niobate/ingest-align",
            {
                "commit_key": "ck-ret-1",
                "shard_id": "sh-ret-1",
                "expected_occ_version": 0,
                "frames": frames,
            },
        )
        s_ret, r_ret = self._request(
            "POST",
            "/niobate/retract-shard",
            {"shard_id": "sh-ret-1", "reason": "sensor_drift"},
        )
        self.assertEqual(s_ret, 200)
        self.assertTrue(r_ret["retracted"])
        self.assertEqual(r_ret["occ_version"], 2)

        s_j, journal = self._request("GET", "/niobate/journal")
        self.assertEqual(s_j, 200)
        self.assertEqual(journal["checkpoint"]["occ_version"], 2)
        self.assertEqual(journal["shards"][0]["status"], "retracted")

    def test_publish_rule_enforces_recipe_generation_lock(self) -> None:
        s_pub, pub = self._request(
            "POST",
            "/niobate/publish-rule",
            {"recipe_version": "cz-ln-2026.08", "l2_lambda": 0.1, "learning_rate": 0.1, "max_grad_norm": 4.0},
        )
        self.assertEqual(s_pub, 200)
        self.assertEqual(pub["recipe_version"], "cz-ln-2026.08")
        self.assertEqual(pub["occ_version"], 1)

        old_frames = [f.to_dict() for f in synthesize_furnace_stream(boules=8, recipe_version="cz-ln-2026.04")]
        s_bad, bad = self._request(
            "POST",
            "/niobate/ingest-align",
            {
                "commit_key": "ck-old-ver",
                "shard_id": "sh-old-ver",
                "expected_occ_version": 1,
                "recipe_version": "cz-ln-2026.04",
                "frames": old_frames,
            },
        )
        self.assertEqual(s_bad, 422)
        self.assertEqual(bad["error"], "recipe_mismatch")

    def test_cli_demo_and_fault_replay_commands(self) -> None:
        code_demo, out_demo = execute_cli(["demo", "--boules", "24", "--chunk", "6"])
        self.assertEqual(code_demo, 0)
        assert out_demo is not None
        self.assertTrue(out_demo["all_equivalent"])
        self.assertEqual(out_demo["max_weight_diff"], 0.0)

        code_fr, out_fr = execute_cli(["fault-replay"])
        self.assertEqual(code_fr, 0)
        assert out_fr is not None
        self.assertTrue(out_fr["idempotent_replay_flag"])
        self.assertTrue(out_fr["weights_restored_after_retract"])
        self.assertTrue(out_fr["batch_a_five_state_ok"])

    def test_cli_bench_command_output(self) -> None:
        code, out = execute_cli(["bench", "--boules", "100", "--chunk", "20"])
        self.assertEqual(code, 0)
        assert out is not None
        self.assertEqual(out["boules"], 100)
        self.assertTrue(out["five_state_verified"])
        self.assertGreater(float(out["throughput_frames_per_sec"]), 0.0)
        self.assertGreater(float(out["peak_kb"]), 0.0)

    def test_batch_mode_split_reporting_over_http(self) -> None:
        frames = [f.to_dict() for f in synthesize_furnace_stream(boules=24, seed=1403, include_shoulder_tail=True)]
        shoulder = [f for f in frames if f["growth_stage"] == "shoulder"]
        rest = [f for f in frames if f["growth_stage"] != "shoulder"]

        s1, r1 = self._request(
            "POST",
            "/niobate/ingest-align",
            {
                "commit_key": "batch-sh-rest", "shard_id": "sh-rest", "expected_occ_version": 0,
                "batch_id": "lot-http-1", "frames": rest,
            },
        )
        self.assertEqual(s1, 200)
        self.assertEqual(r1["status"], "batch_pending")
        self.assertEqual(r1["occ_version"], 0)

        s2, r2 = self._request(
            "POST",
            "/niobate/ingest-align",
            {
                "commit_key": "batch-sh-shoulder", "shard_id": "sh-shoulder", "expected_occ_version": 0,
                "batch_id": "lot-http-1", "finalize_batch": True, "frames": shoulder,
            },
        )
        self.assertEqual(s2, 200)
        self.assertEqual(r2["status"], "batch_finalized")
        self.assertEqual(r2["occ_version"], 1)
        self.assertEqual(r2["shard_count"], 2)
        self.assertTrue(r2["reconciliation"]["all_equivalent"])
        self.assertIn("baseline_statement", r2)
        self.assertEqual(r2["baseline_statement"]["decision"], "seed")

        # Retrying the finalize call replays the stored batch statement.
        s3, r3 = self._request(
            "POST",
            "/niobate/ingest-align",
            {
                "commit_key": "batch-sh-shoulder", "shard_id": "sh-shoulder", "expected_occ_version": 0,
                "batch_id": "lot-http-1", "finalize_batch": True, "frames": shoulder,
            },
        )
        self.assertEqual(s3, 200)
        self.assertTrue(r3["replayed"])
        self.assertEqual(r3["occ_version"], 1)

        s4, baseline = self._request("GET", "/niobate/baseline")
        self.assertEqual(s4, 200)
        self.assertEqual(len(baseline["active_baselines"]), 1)
        self.assertEqual(baseline["active_baselines"][0]["generation"], 1)
        self.assertEqual(baseline["recent_events"][0]["event_type"], "seed")

    def test_cli_baseline_replay_command(self) -> None:
        code, out = execute_cli(["baseline-replay"])
        self.assertEqual(code, 0)
        assert out is not None
        self.assertTrue(out["split_vs_whole"]["within_tolerance"])
        self.assertEqual(out["split_vs_whole"]["max_abs_weight_diff"], 0.0)
        self.assertEqual(out["single_furnace_anomaly"]["decision"], "reused")
        self.assertTrue(out["single_furnace_anomaly"]["alarm_preserved"])
        self.assertEqual(out["insulation_aging"]["first_batch"]["decision"], "held")
        self.assertEqual(out["insulation_aging"]["second_batch"]["decision"], "adopted")
        self.assertTrue(out["recipe_rollback"]["baseline_restored"])
        self.assertTrue(out["retry"]["replayed"])
        self.assertTrue(out["retry"]["occ_unchanged"])


if __name__ == "__main__":
    unittest.main()
