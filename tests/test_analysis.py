"""Regression tests on small, synthetic inputs and manuscript totals."""
import csv
import unittest
from pathlib import Path

import numpy as np

from datasets.split_dataset import audit, split
from evaluation.calibration import calibrate, diagnostics, energy_score, fit
from evaluation.detection_metrics import Box, ap_report, common_far_recall, nms, person_recall
from evaluation.false_alarm_rate import count_events
from evaluation.localization_error import propagate, waterline
from evaluation.temporal_correlation import acf, inflation, tau
from experiments.closed_loop.filtering import replay, stand_off, update
from experiments.closed_loop.scoring import endpoint_errors, score
from experiments.communication.metrics import common_lock_rmse, packet_rates
from experiments.sea_trials.paired import exact_mcnemar, paired_bootstrap, wilson
from verify import config, rows

ROOT = Path(__file__).resolve().parents[1]


class PartitionTests(unittest.TestCase):
    def setUp(self):
        with (ROOT / "examples/synthetic_samples/clips.csv").open(encoding="utf8") as f:
            self.clips = list(csv.DictReader(f))

    def test_links(self):
        assignment = split(self.clips)
        self.assertEqual(assignment, split(self.clips[::-1]))
        self.assertEqual(assignment["A01"], assignment["S01"])
        self.assertEqual(assignment["A03"], assignment["A04"])
        self.assertEqual(audit(self.clips, assignment)["aerial", "train"], 80)
        assignment["S01"] = "test" if assignment["A01"] != "test" else "train"
        with self.assertRaises(ValueError):
            audit(self.clips, assignment)

    def test_exclude_external(self):
        self.clips[0]["cohort"] = "external"
        with self.assertRaises(ValueError):
            split(self.clips)


class DetectionTests(unittest.TestCase):
    def test_trajectory_weight(self):
        boxes = [Box(str(i), "Person", (0, 0, 4, 5), trajectory="ABBB"[i]) for i in range(4)]
        self.assertEqual(person_recall(boxes, boxes[1:], .42, .50), .5)
        self.assertEqual(ap_report(boxes, boxes, ["Person"])["Person"], (1., 1., 1.))
        self.assertEqual(ap_report(boxes, [], ["Person"])["macro"], (0., 0., 0.))
        self.assertEqual(len(nms(boxes + boxes)), 4)

    def test_persistence(self):
        hit = [Box("example", "Person", (0, 0, 6, 7), .7)]
        self.assertEqual(count_events([hit] * 2, .42), 0)
        self.assertEqual(count_events([hit] * 8, .42), 1)
        self.assertEqual(count_events([hit] * 3 + [[]] * 4 + [hit] * 3, .42), 1)
        self.assertEqual(count_events([hit] * 3 + [[]] * 5 + [hit] * 3, .42), 2)

    def test_interpolation(self):
        curves = [[(4, 50), (4, 60), (8, 70)], [(5, 58), (7, 62)]]
        self.assertEqual(common_far_recall(curves), 62.5)
        with self.assertRaises(ValueError):
            common_far_recall(curves, 10)


class UncertaintyTests(unittest.TestCase):
    def test_calibration(self):
        cfg = config("inference/calibration")
        c = calibrate(np.eye(2), 8, "aerial", cfg)
        np.testing.assert_allclose(c, [[1.60, -.032], [-.032, 1.56]])
        errors = np.array([[0., 0.], [3., 0.]])
        cov = np.stack([np.eye(2)] * 2)
        result = diagnostics(errors, cov)
        self.assertEqual(result["coverage"][5], .5)
        self.assertGreater(energy_score(errors, cov), 0)

    def test_fit_known_moments(self):
        errors, raw, strides = [], [], []
        for stride, scale in ((8, 1.2), (16, 1.4), (32, 1.6)):
            for v in (1., 3., 7.):
                x = np.sqrt(2 * (.5 + v * scale))
                errors.extend([[0., x], [0., -x], [x, 0.], [-x, 0.]])
                raw.extend([np.eye(2) * v] * 4)
                strides.extend([stride] * 4)
        bias, kappa, sigma = fit(raw, np.asarray(errors) + 2, strides)
        np.testing.assert_allclose(bias, 2)
        np.testing.assert_allclose(list(kappa.values()), [1.2, 1.4, 1.6])
        np.testing.assert_allclose(sigma, np.eye(2) * .5, atol=1e-7)

    def test_temporal_model(self):
        self.assertAlmostEqual(tau() * 1000, 44.9, places=1)
        self.assertEqual(round(inflation(.04), 2), 2.39)
        self.assertEqual(round(inflation(.2), 3), 1.023)
        self.assertEqual(round(inflation(.4), 4), 1.0003)
        self.assertAlmostEqual(acf([[[1, 0], [-1, 0], [1, 0], [-1, 0]]], 1), -1.)

    def test_ray(self):
        args = (np.diag([500., 500., 1.]), np.diag([1., -1., -1.]), [0., 0., 100.], 0.)
        p, j = waterline((0., 0.), *args)
        q, _ = waterline((.01, 0.), *args)
        np.testing.assert_allclose(p, 0., atol=1e-9)
        np.testing.assert_allclose((q - p)[:2] / .01, j[:, 0])
        self.assertGreater(np.linalg.det(propagate(j, np.eye(10))), 0)
        with self.assertRaises(ValueError):
            waterline((0., 0.), np.eye(3), np.eye(3), [0., 0., 10.], 0.)


class TrialTests(unittest.TestCase):
    def test_ordered_replay(self):
        reports = [(.3, .4, [0., 0.], np.eye(2)), (.1, .5, [1., 1.], np.eye(2))]
        x, p, log = replay(np.zeros(4), np.eye(4), 0., .6, reports, 2)
        self.assertTrue(all(r["accepted"] for r in log))
        self.assertGreater(np.linalg.eigvalsh(p).min(), 0)
        np.testing.assert_allclose(x, replay(np.zeros(4), np.eye(4), 0., .6, reports[::-1], 2)[0])

    def test_all_gates(self):
        for z, age, variance in [([50, 0], .2, 1), ([0, 0], 1.6, 1), ([0, 0], .2, 10)]:
            x, _, stats = update(np.zeros(4), np.eye(4), z, np.eye(2) * variance, age, 3)
            self.assertFalse(stats["accepted"])
            np.testing.assert_allclose(x, 0.)

    def test_deadline(self):
        record = dict(aerial=True, acquisition_s=70., entry_s=160.,
                      confirmation_start_s=161., confirmation_end_s=164., termination_s=172.)
        good = score(**record, held_s=8.)
        self.assertEqual(good["rendezvous_s"], 164.)
        record["termination_s"] = 168.
        stopped = score(**record, held_s=4.)
        self.assertEqual(stopped["rendezvous_s"], 600.)
        self.assertEqual(stopped["endpoint_s"], 168.)
        self.assertEqual(stopped["ttff_s"], 70.)
        record.update(aerial=False, acquisition_s=None, entry_s=None,
                      confirmation_start_s=None, confirmation_end_s=None)
        result = score(**record, held_s=0.)
        self.assertIsNone(result["ttff_s"])
        self.assertEqual(result["acquisition_s"], 600.)

    def test_vector_radial_distinction(self):
        self.assertEqual(endpoint_errors([3, 0], [0, 0], [1, 0]), (6., 0.))
        self.assertEqual(endpoint_errors([8, 0], [0, 0]), (None, 5.))
        np.testing.assert_allclose(stand_off([0, 0, 1, 0], [1, 0]), [-1, 0])

    def test_pairs(self):
        self.assertEqual(exact_mcnemar(6, 0), .03125)
        self.assertEqual(exact_mcnemar(0, 0), 1.)
        self.assertEqual([round(x * 100, 1) for x in wilson(22, 24)], [74.2, 97.7])
        _, bounds = paired_bootstrap([2, 3], [3, 4], replicates=32)
        np.testing.assert_allclose(bounds, [-1, -1])

    def test_link_denominators(self):
        self.assertIsNone(packet_rates(0, 0, 1, 100)["replay_pct"])
        m = common_lock_rmse({1: [[3., 4.]], 2: [[1., 0.]]}, {1: [[0., 1.]]})
        self.assertEqual(m, {"n": 1, "off_m": 5., "on_m": 1.})

    def test_all_tables(self):
        expected = {"splits": 6, "detection": 34, "false_alarms": 6,
                    "common_far": 5, "interpolated_recall": 1,
                    "components": 8, "conditions": 7, "calibration": 10, "acf": 3,
                    "filter": 3, "rescue": 8, "sea_comparison": 1, "ablation": 6,
                    "replays": 8, "hil": 6}
        for name, count in expected.items():
            self.assertEqual(len(rows(name)), count)
