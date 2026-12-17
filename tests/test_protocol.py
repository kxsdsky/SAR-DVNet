"""Split integrity and decision-time gating under synthetic inputs."""
import csv
from pathlib import Path
import unittest

import numpy as np

from datasets.split_dataset import audit, split, summary
from experiments.closed_loop.filtering import replay


def clips():
    """Three independent single-view groups per platform."""
    return [
        dict(clip=str(i), view="aerial" if i < 3 else "surface", sortie=f"s{i}",
             trajectories=f"t{i}", sync="", sea_state="2", frames="50", cohort="primary")
        for i in range(6)
    ]


class SplitIntegrityTests(unittest.TestCase):
    def test_complete_coverage_with_six_groups(self):
        rows = clips()
        expected = {(v, s): 50 for v in ("aerial", "surface")
                    for s in ("train", "validation", "test")}
        self.assertEqual(audit(rows, split(rows)), expected)
        incomplete = dict(zip("012345", ["train", "train", "test", "train", "train", "validation"]))
        with self.assertRaisesRegex(ValueError, "Missing aerial trajectory support"):
            audit(rows, incomplete)

    def test_distinct_tracks_and_strata(self):
        source = Path(__file__).resolve().parents[1] / "examples/synthetic_samples/clips.csv"
        with source.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        stats = summary(rows, split(rows))
        self.assertEqual(stats["aerial", "train"]["trajectories"], 3)
        for view in ("aerial", "surface"):
            for subset in ("validation", "test"):
                self.assertEqual(stats[view, subset]["frames_by_sea_state"], {"2": 5, "3": 5})

    def test_no_trajectory_in_one_group(self):
        rows = clips()
        assignment = split(rows)
        rows[-1]["trajectories"] = ""
        with self.assertRaisesRegex(ValueError, "Missing surface trajectory"):
            audit(rows, assignment)
        with self.assertRaisesRegex(ValueError, "separable"):
            split(rows)

    def test_impossible_strata(self):
        rows = clips()
        assignment = split(rows)
        for i in range(3):
            rows[i]["sea_state"] = str(i + 2)
        with self.assertRaisesRegex(ValueError, "sea strata differ"):
            audit(rows, assignment)
        with self.assertRaisesRegex(ValueError, "No valid split"):
            split(rows)

    def test_two_views_cannot_share_one_sortie(self):
        rows = clips()
        rows[0]["sortie"] = rows[3]["sortie"]
        with self.assertRaisesRegex(ValueError, "one platform view"):
            split(rows)


class DecisionTimeTests(unittest.TestCase):
    @staticmethod
    def run_window(reports):
        return replay(np.zeros(4), np.eye(4), 0., 2., reports, 2)

    def test_decision_delay_crosses_age_limit(self):
        def gate(decision):
            record = (0., 1.49, decision, [0., 0.], np.eye(2))
            return self.run_window([record])[2][0]

        self.assertTrue(gate(1.5)["accepted"])
        delayed = gate(1.55)
        self.assertFalse(delayed["accepted"])
        self.assertEqual(delayed["age_s"], 1.55)
        self.assertLess(delayed["r95_m"], 5.)
        self.assertGreater(delayed["r95_m"], gate(1.5)["r95_m"])

    def test_immediate_decision_compatibility(self):
        short = (0., .2, [0., 0.], np.eye(2))
        full = (0., .2, .2, [0., 0.], np.eye(2))
        x, p, history = self.run_window([short])
        explicit_x, explicit_p, explicit_history = self.run_window([full])
        np.testing.assert_allclose(x, explicit_x)
        np.testing.assert_allclose(p, explicit_p)
        self.assertEqual(history, explicit_history)
        self.assertTrue(history[0]["accepted"])

    def test_reordered_packets_keep_their_decision_times(self):
        reports = [(.5, .6, .7, [0., 0.], np.eye(2)),
                   (.1, 1.5, 1.7, [0., 0.], np.eye(2))]
        _, _, log = self.run_window(reports)
        self.assertEqual([entry["decision_s"] for entry in log], [1.7, .7])
        np.testing.assert_allclose([entry["age_s"] for entry in log], [1.6, .2])
        self.assertEqual([entry["accepted"] for entry in log], [False, True])

    def test_invalid_packet_times(self):
        for times in ((.3, .1, .5), (.1, .5, .4), (.1, .5, 2.1)):
            with self.subTest(times=times), self.assertRaises(ValueError):
                self.run_window([(*times, [0., 0.], np.eye(2))])
