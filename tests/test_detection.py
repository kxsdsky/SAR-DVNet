"""Operating-point and threshold checks on synthetic detections."""
import unittest

from evaluation.detection_metrics import Box, common_far_recall, nms, person_recall
from evaluation.false_alarm_rate import count_events, linked


def frames(scores):
    for index, score in enumerate(scores):
        yield [] if score is None else [Box(str(index), "Person", (0, 0, 8, 6), score)]


class DetectionBoundaryTests(unittest.TestCase):
    def test_strict_event_start(self):
        for score in (.42, .45):
            self.assertEqual(count_events(frames([score] * 3), score), 0)
            self.assertEqual(count_events(frames([.7, .7, score, .7, .7]), score), 0)
            self.assertEqual(count_events(frames([score, .7, .7, .7]), score), 1)

    def test_strict_event_end(self):
        hit = [.6] * 3
        for miss in (.2, None):
            gap = [miss] * 4 + [.42] + [miss] * 4
            self.assertEqual(count_events(frames(hit + gap + hit), .42), 1)
            self.assertEqual(count_events(frames(hit + [miss] * 5 + hit), .42), 2)

    def test_link_and_nms_boundaries(self):
        # The center distance is exactly half a 10-pixel diagonal.
        self.assertTrue(linked((0, 0, 8, 6), (5, 0, 13, 6)))
        self.assertFalse(linked((0, 0, 8, 6), (5.1, 0, 13.1, 6)))
        kept = nms([Box("f", "Person", (0, 0, 8, 6)),
                    Box("f", "Person", (2, 0, 10, 6))])
        self.assertEqual(len(kept), 2)  # IoU of exactly 0.60

    def test_recall_uses_supplied_iou_and_one_match_per_detection(self):
        truth = [Box("f", "Person", (0, 0, 6, 4), trajectory=t) for t in ["a", "b"]]
        prediction = [Box("f", "Person", (2, 0, 8, 4), .7)]
        self.assertEqual(person_recall(truth, prediction, .42), .5)
        self.assertEqual(person_recall(truth, prediction, .42, .50), .5)
        self.assertEqual(person_recall(truth, prediction, .42, .75), 0.)
        for invalid in (0, -1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                person_recall(truth, prediction, .42, invalid)

    def test_equal_trajectory_weights_and_frame_matching(self):
        box = (0, 0, 6, 4)
        truth = [Box(f, "Person", box, trajectory=t)
                 for f, t in (("0", "a"), ("1", "b"), ("2", "b"))]
        pred = [Box("0", "Person", (2, 0, 8, 4), .42),  # score and IoU at the cutoffs
                Box("1", "Craft", box, .9),
                Box("1", "Person", (2.01, 0, 8.01, 4), .9),
                Box("2", "Person", box, .41),
                Box("3", "Person", box, .9)]
        # One of one and zero of two. Each trajectory contributes half.
        self.assertEqual(person_recall(truth, nms(pred), .42), .5)

    def test_matches_follow_descending_scores(self):
        truth = [Box("0", "Person", (0, 0, 6, 4), trajectory="a"),
                 Box("0", "Person", (3, 0, 9, 4), trajectory="b")]
        # The higher score claims the first box. The lower score can match only that box.
        pred = [Box("0", "Person", (-1, 0, 5, 4), .6),
                Box("0", "Person", (1, 0, 7, 4), .9)]
        self.assertEqual(person_recall(truth, pred, .42), .5)
        self.assertEqual(person_recall(truth, pred[::-1], .42), .5)

    def test_invalid_sweep_input(self):
        for point in ((-1, 50), (5, float("nan")), (6, 101)):
            with self.assertRaises(ValueError):
                common_far_recall([[(4, 50), (8, 70), point]])
