"""Unit tests for melt_zscore sentinel isolation, extreme scale stability, and version locking."""

from __future__ import annotations

import math
import unittest

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame
from niobate_pull_bal.melt_zscore.contracts import (
    ScalerVersionMismatchError,
    ThermalScalerProfile,
)
from niobate_pull_bal.melt_zscore.service import (
    fit_thermal_scaler,
    is_missing_reading,
    transform_frame,
    transform_frames,
)


def _frame_with(
    seq: int,
    rg: float | None = 34.0,
    ag: float | None = 28.0,
    rpm: float | None = 12.0,
    pull: float | None = 2.4,
    men: float | None = 3.8,
    recipe: str = "cz-ln-2026.04",
    is_pad: bool = False,
) -> FurnaceFrame:
    return FurnaceFrame(
        furnace_id="CZ-01",
        boule_lot="LN-Z",
        growth_stage="body",
        sample_seq=seq,
        ts_ms=16_000_000 + seq * 1000,
        melt_temp_c=1255.0,
        radial_grad_k_cm=rg,
        axial_grad_k_cm=ag,
        crucible_rpm=rpm,
        pull_mm_hr=pull,
        meniscus_mm=men,
        recipe_version=recipe,
        slot_mask=0 if is_pad else 1,
        is_pad=is_pad,
    )


class TestMeltZscore(unittest.TestCase):
    def test_extreme_scale_1e120_and_1e_neg120_no_overflow_underflow(self) -> None:
        frames = [
            _frame_with(1, rg=1.0e120, ag=1.0e-120, rpm=10.0, pull=2.0, men=3.0),
            _frame_with(2, rg=2.0e120, ag=2.0e-120, rpm=12.0, pull=2.5, men=3.5),
            _frame_with(3, rg=3.0e120, ag=3.0e-120, rpm=14.0, pull=3.0, men=4.0),
        ]
        profile = fit_thermal_scaler(frames, recipe_version="cz-ln-2026.04")
        rg_stat = profile.stats["radial_grad_k_cm"]
        ag_stat = profile.stats["axial_grad_k_cm"]

        self.assertFalse(rg_stat.constant_channel)
        self.assertTrue(math.isfinite(rg_stat.mean) and math.isfinite(rg_stat.std))
        self.assertGreater(rg_stat.std, 0.0)

        self.assertFalse(ag_stat.constant_channel)
        self.assertTrue(math.isfinite(ag_stat.mean) and math.isfinite(ag_stat.std))
        self.assertGreater(ag_stat.std, 0.0)

        scaled = transform_frames(frames, profile)
        expected_z = [-math.sqrt(1.5), 0.0, math.sqrt(1.5)]
        for idx, item in enumerate(scaled):
            self.assertAlmostEqual(item.z_features[0], expected_z[idx], places=9)
            self.assertAlmostEqual(item.z_features[1], expected_z[idx], places=9)

    def test_missing_sentinels_and_nonfinite_isolated_from_stats(self) -> None:
        frames = [
            _frame_with(1, rg=30.0, ag=-9999.0),
            _frame_with(2, rg=40.0, ag=20.0),
            _frame_with(3, rg=-999.0, ag=30.0),
            _frame_with(4, rg=float("nan"), ag=None),
            _frame_with(5, rg=float("inf"), ag=40.0),
        ]
        profile = fit_thermal_scaler(frames, recipe_version="cz-ln-2026.04")
        self.assertEqual(profile.stats["radial_grad_k_cm"].valid_count, 2)
        self.assertEqual(profile.stats["radial_grad_k_cm"].missing_count, 3)
        self.assertAlmostEqual(profile.stats["radial_grad_k_cm"].mean, 35.0, places=9)

        s_missing = transform_frame(frames[2], profile)
        self.assertEqual(s_missing.valid_mask[0], 0)
        self.assertEqual(s_missing.z_features[0], 0.0)
        self.assertEqual(s_missing.valid_mask[1], 1)

    def test_zero_variance_constant_channel_protected(self) -> None:
        frames = [
            _frame_with(1, rg=35.0, rpm=12.5),
            _frame_with(2, rg=35.0, rpm=12.5),
            _frame_with(3, rg=35.0, rpm=12.5),
        ]
        profile = fit_thermal_scaler(frames, recipe_version="cz-ln-2026.04")
        self.assertTrue(profile.stats["radial_grad_k_cm"].constant_channel)
        self.assertEqual(profile.stats["radial_grad_k_cm"].std, 0.0)
        scaled = transform_frame(frames[0], profile)
        self.assertEqual(scaled.z_features[0], 0.0)
        self.assertEqual(scaled.valid_mask[0], 1)

    def test_padding_frames_do_not_pollute_fitted_profile(self) -> None:
        clean = [_frame_with(1, rg=30.0), _frame_with(2, rg=50.0)]
        padded = _frame_with(3, rg=0.0, is_pad=True)
        prof_clean = fit_thermal_scaler(clean, recipe_version="cz-ln-2026.04")
        prof_with_pad = fit_thermal_scaler([*clean, padded], recipe_version="cz-ln-2026.04")
        self.assertEqual(prof_clean.fitted_frames, 2)
        self.assertEqual(prof_with_pad.fitted_frames, 2)
        self.assertEqual(prof_clean.stats["radial_grad_k_cm"], prof_with_pad.stats["radial_grad_k_cm"])

    def test_recipe_version_mismatch_rejected(self) -> None:
        frames = [_frame_with(1, recipe="cz-ln-2026.04"), _frame_with(2, recipe="cz-ln-2026.04")]
        profile = fit_thermal_scaler(frames, recipe_version="cz-ln-2026.04")
        other_ver = _frame_with(3, recipe="cz-ln-2026.05")
        with self.assertRaises(ScalerVersionMismatchError):
            transform_frame(other_ver, profile)
        with self.assertRaises(ScalerVersionMismatchError):
            fit_thermal_scaler([*frames, other_ver], recipe_version="cz-ln-2026.04")

    def test_profile_serialization_and_sentinel_predicate(self) -> None:
        self.assertTrue(is_missing_reading(-9999.0))
        self.assertTrue(is_missing_reading(None))
        self.assertTrue(is_missing_reading(float("-inf")))
        self.assertFalse(is_missing_reading(34.25))

        frames = [_frame_with(1, rg=31.0), _frame_with(2, rg=39.0)]
        profile = fit_thermal_scaler(frames, recipe_version="cz-ln-2026.04")
        restored = ThermalScalerProfile.from_dict(profile.to_dict())
        self.assertEqual(restored, profile)
        from niobate_pull_bal.melt_zscore.service import audit_scaler_profile
        audit = audit_scaler_profile(profile)
        self.assertEqual(audit["fitted_frames"], 2)
        self.assertIn("radial_grad_k_cm", audit["missing_rates"])


if __name__ == "__main__":
    unittest.main()
