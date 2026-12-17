"""Small synthetic examples. No trial or training files are needed."""
import csv
from pathlib import Path
import numpy as np

from evaluation.calibration import calibrate, diagnostics
from evaluation.detection_metrics import Box, ap_report, nms, person_recall
from evaluation.false_alarm_rate import count_events
from evaluation.localization_error import propagate, waterline
from experiments.closed_loop.scoring import score
from verify import config


def main():
    print("Illustrative synthetic inputs")
    gt = [Box(str(k), label, (0, 0, 15, 20), trajectory="sample")
          for k, label in enumerate(("Person", "Craft", "Vessel"))]
    pred = [Box(g.frame, g.label, (0, 1, 15, 21), score=.8) for g in gt]
    op = config("inference/operating_points")
    aerial_score = op["views"]["aerial"]["score"]
    pred = nms(pred, threshold=op["nms_iou"])
    print("AP50, AP75, AP50:95:", ap_report(gt, pred))
    recall = person_recall(gt, pred, aerial_score, op["person_recall"]["match_iou"])
    print("Trajectory recall:", recall)
    unmatched = [[Box(str(t), "Person", (2, 1, 7, 8), .7)] for t in range(4)]
    print("False alarms in four unmatched frames:", count_events(unmatched, aerial_score))
    constants = config("inference/calibration")
    raw = np.stack((np.eye(2), 1.5 * np.eye(2)))
    cov = calibrate(raw, 8, "aerial", constants)
    print("Coverage:", diagnostics([[.2, .1], [1., 1.]], cov)["coverage"])
    point, j = waterline((0, 0), np.diag([600, 600, 1]), np.diag([1, -1, -1]),
                         [0, 0, 50], 0)
    joint = np.diag([1., 1., 1e-6, 1e-6, 1e-6, .01, .01, .01, .02, 1e-6])
    joint[:2, :2] = cov[0]
    print("Synthetic local ENU and projected covariance:", point, propagate(j, joint))
    source = Path(__file__).parent / "synthetic_samples" / "events.csv"
    with source.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row.pop("method")
            times = {k: float(v) if v else None for k, v in row.items()}
            print(name, score(aerial=name != "USV only", **times))


if __name__ == "__main__":
    main()
