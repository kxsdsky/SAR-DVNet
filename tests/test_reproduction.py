"""Reproduction checks for paired intervals, curve summaries and score conventions."""
import io
import unittest
from contextlib import redirect_stdout
import numpy as np

from evaluation.calibration import energy_score
from evaluation.figure_checks import verify_curves
from experiments.sea_trials.paired import newcombe_paired, paired_from_counts
from verify import rows, config


class PairedTests(unittest.TestCase):
    def test_paired_limits_and_p_value(self):
        result = paired_from_counts(16, 6, 0, 2)
        lo, hi = result["ci95_pp"]
        self.assertEqual((round(lo, 1), round(hi, 1)), (5.0, 44.3))
        self.assertEqual(result["p_exact"], .03125)
        self.assertEqual(result["gain_pp"], 25.)

    def test_reversing_groups(self):
        for a, b, c, d in [(16, 6, 0, 2), (2, 8, 6, 1), (0, 6, 0, 0), (1, 4, 2, 9)]:
            np.testing.assert_allclose(newcombe_paired(a, b, c, d),
                                       -np.array(newcombe_paired(a, c, b, d))[::-1])

    def test_positive_correction_and_zero_margin(self):
        # A constant margin has zero correlation adjustment.
        lo, hi = newcombe_paired(24, 0, 0, 0)
        self.assertAlmostEqual(lo, -hi)
        self.assertLess(lo, 0.)
        # The paired interval must depend on the joint cells even with fixed margins.
        self.assertNotEqual(newcombe_paired(16, 6, 0, 2), newcombe_paired(14, 8, 2, 0))

    def test_invalid_cells(self):
        for cells in ((0, 0, 0, 0), (10, -1, 1, 1), (10, 2.5, 0, 1)):
            with self.assertRaises(ValueError):
                newcombe_paired(*cells)
        with self.assertRaises(ValueError):
            newcombe_paired(16, 6, 0, 2, level=1.0)


class ReproductionTests(unittest.TestCase):
    def test_energy_sample_count(self):
        settings = config("inference/calibration")
        n = settings["energy_score_samples"]
        self.assertEqual(n, 1000)
        self.assertEqual(n, settings["reference_energy_score"]["draws_per_match"])
        draws = np.random.default_rng(1).standard_normal((1000, 2))
        expected = np.linalg.norm(draws, axis=1).mean()
        expected -= .5 * np.linalg.norm(draws[:500] - draws[500:], axis=1).mean()
        self.assertAlmostEqual(energy_score([[0, 0]], [np.eye(2)], seed=1), expected)
        with self.assertRaises(ValueError):
            energy_score([[0, 0]], [np.eye(2)], samples=1)

    def test_figure_coordinates(self):
        with redirect_stdout(io.StringIO()) as log:
            verify_curves(rows, config)
        self.assertIn("Fig. 4 | 5 detectors x 2 views x 76 thresholds", log.getvalue())
        self.assertIn("Fig. 5 | 70 coverage points, 10 held-out lags", log.getvalue())

    def test_coverage_checks_reject_shifted_points(self):
        def changed(name):
            data = rows(name)
            if name == "figure5_coverage":
                data[0]["empirical_pct"] = "100"
            return data

        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "rounding"):
            verify_curves(changed, config)

    def test_rtmdet_marker_requires_the_selected_score(self):
        for view in ("aerial", "surface"):
            def shifted(name, view=view):
                settings = config(name)
                if name == "inference/operating_points":
                    op = settings["views"][view]
                    op["rtmdet_tiny_score"] = round(op["rtmdet_tiny_score"] + .01, 2)
                return settings

            with self.subTest(view=view), self.assertRaisesRegex(ValueError, f"RTMDet-Tiny {view}"):
                verify_curves(rows, shifted)

    def test_threshold_scopes(self):
        cfg = config("inference/operating_points")
        self.assertEqual(cfg["person_recall"]["match_iou"], .50)
        self.assertEqual(cfg["nms_iou"], .60)
        self.assertEqual(cfg["association"]["min_iou"], .30)
        self.assertEqual(cfg["association"]["max_center_distance_diagonals"], .5)
        self.assertEqual(cfg["validation_budget_events_h"], 6.0)
        self.assertEqual([cfg["views"][k]["score"] for k in ("aerial", "surface")],
                         [.42, .45])
        self.assertEqual(cfg["ap_iou_thresholds"], [i / 100 for i in range(50, 100, 5)])
        self.assertEqual([cfg["views"][k]["rtmdet_tiny_score"] for k in ("aerial", "surface")],
                         [.36, .38])
        self.assertEqual(cfg["surface_confirmation"]["minimum_score_inclusive"],
                         cfg["views"]["surface"]["score"])
