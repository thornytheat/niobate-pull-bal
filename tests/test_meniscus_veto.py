"""Unit tests for meniscus_veto physical bounds, oscillation down-weighting, and shoulder preservation."""

from __future__ import annotations

import unittest

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame
from niobate_pull_bal.melt_zscore.service import fit_thermal_scaler, transform_frame, transform_frames
from niobate_pull_bal.meniscus_veto.service import (
    evaluate_batch_veto,
    evaluate_sample_veto,
    load_thermal_envelope,
)


def _build_frame(
    seq: int,
    stage: str = "body",
    melt_temp_c: float = 1255.0,
    radial_grad: float = 34.0,
    axial_grad: float = 28.0,
    pull_mm_hr: float = 2.45,
    meniscus_mm: float = 3.8,
    osc_mm: float = 0.12,
) -> FurnaceFrame:
    return FurnaceFrame(
        furnace_id="CZ-02",
        boule_lot="LN-V",
        growth_stage=stage,
        sample_seq=seq,
        ts_ms=10_000_000 + seq * 1000,
        melt_temp_c=melt_temp_c,
        radial_grad_k_cm=radial_grad,
        axial_grad_k_cm=axial_grad,
        crucible_rpm=12.5,
        pull_mm_hr=pull_mm_hr,
        meniscus_mm=meniscus_mm,
        meniscus_osc_mm=osc_mm,
    )


class TestMeniscusVeto(unittest.TestCase):
    def setUp(self) -> None:
        self.envelope = load_thermal_envelope()
        base = [
            _build_frame(1, radial_grad=30.0, axial_grad=25.0),
            _build_frame(2, radial_grad=35.0, axial_grad=29.0),
            _build_frame(3, radial_grad=40.0, axial_grad=33.0),
        ]
        self.profile = fit_thermal_scaler(base, recipe_version="cz-ln-2026.04")

    def test_shoulder_high_gradient_long_tail_preserved(self) -> None:
        shoulder_tail = _build_frame(10, stage="shoulder", radial_grad=63.0, axial_grad=56.0, osc_mm=0.18)
        body_same_grad = _build_frame(11, stage="body", radial_grad=63.0, axial_grad=56.0, osc_mm=0.18)

        v_shoulder = evaluate_sample_veto(transform_frame(shoulder_tail, self.profile), self.envelope)
        v_body = evaluate_sample_veto(transform_frame(body_same_grad, self.profile), self.envelope)

        self.assertEqual(v_shoulder.status, "shoulder_preserved")
        self.assertTrue(v_shoulder.preserved_long_tail)
        self.assertEqual(v_shoulder.effective_weight, 1.0)

        self.assertEqual(v_body.status, "downweighted")
        self.assertFalse(v_body.preserved_long_tail)
        self.assertLess(v_body.effective_weight, 0.4)

    def test_shoulder_with_moderate_oscillation_respects_floor_weight(self) -> None:
        shoulder_osc = _build_frame(12, stage="shoulder", radial_grad=60.0, axial_grad=54.0, osc_mm=0.85)
        verdict = evaluate_sample_veto(transform_frame(shoulder_osc, self.profile), self.envelope)
        self.assertEqual(verdict.status, "shoulder_preserved")
        self.assertGreaterEqual(verdict.effective_weight, self.envelope.shoulder_floor_weight)
        self.assertTrue(verdict.preserved_long_tail)

    def test_meniscus_oscillation_runaway_hard_vetoed(self) -> None:
        runaway = _build_frame(20, stage="body", osc_mm=1.35)
        verdict = evaluate_sample_veto(transform_frame(runaway, self.profile), self.envelope)
        self.assertEqual(verdict.status, "vetoed")
        self.assertEqual(verdict.effective_weight, 0.0)
        self.assertIn("meniscus_oscillation_runaway", verdict.reasons)

    def test_melt_temperature_and_gradient_hard_ceilings_vetoed(self) -> None:
        overheat = _build_frame(21, melt_temp_c=1280.0)
        extreme_grad = _build_frame(22, stage="shoulder", radial_grad=92.0)

        v_temp = evaluate_sample_veto(transform_frame(overheat, self.profile), self.envelope)
        v_grad = evaluate_sample_veto(transform_frame(extreme_grad, self.profile), self.envelope)
        self.assertEqual(v_temp.status, "vetoed")
        self.assertIn("melt_temp_out_of_bounds", v_temp.reasons)
        self.assertEqual(v_grad.status, "vetoed")
        self.assertIn("radial_grad_hard_ceiling", v_grad.reasons)

    def test_moderate_oscillation_downweighted_smoothly(self) -> None:
        mild = _build_frame(30, stage="body", osc_mm=0.55)
        strong = _build_frame(31, stage="body", osc_mm=0.95)
        v_mild = evaluate_sample_veto(transform_frame(mild, self.profile), self.envelope)
        v_strong = evaluate_sample_veto(transform_frame(strong, self.profile), self.envelope)
        self.assertEqual(v_mild.status, "downweighted")
        self.assertEqual(v_strong.status, "downweighted")
        self.assertGreater(v_mild.effective_weight, v_strong.effective_weight)

    def test_batch_veto_summary_counts_and_order_invariance(self) -> None:
        frames = [
            _build_frame(1, stage="body", osc_mm=0.10),
            _build_frame(2, stage="shoulder", radial_grad=61.0, axial_grad=55.0, osc_mm=0.10),
            _build_frame(3, stage="body", osc_mm=0.70),
            _build_frame(4, stage="body", osc_mm=1.40),
        ]
        s_fwd = evaluate_batch_veto(transform_frames(frames, self.profile), self.envelope)
        s_rev = evaluate_batch_veto(transform_frames(list(reversed(frames)), self.profile), self.envelope)
        self.assertEqual(s_fwd.accepted_count, 1)
        self.assertEqual(s_fwd.shoulder_preserved_count, 1)
        self.assertEqual(s_fwd.downweighted_count, 1)
        self.assertEqual(s_fwd.vetoed_count, 1)
        self.assertEqual(s_fwd.to_dict(), s_rev.to_dict())
        from niobate_pull_bal.meniscus_veto.service import summarize_stage_veto_rates
        rates = summarize_stage_veto_rates(s_fwd)
        self.assertEqual(rates["shoulder"]["shoulder_preserved_rate"], 1.0)
        self.assertGreater(rates["body"]["veto_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
