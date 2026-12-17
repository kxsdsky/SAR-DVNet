"""Cross-check the numerical inputs for Figs. 4 and 5 against the manuscript tables."""
from math import exp, isclose
from statistics import mean

from .temporal_correlation import tau


def verify_curves(rows, config):
    records = rows("figure4_means")
    methods = {"SAR-DVNet", "RTMDet-Tiny", "NanoDet-Plus", "YOLO11-N", "RT-DETRv2-S"}
    by_view = config("inference/operating_points")["views"]
    detection = rows("detection")
    score_keys = {"SAR-DVNet": "score", "RTMDet-Tiny": "rtmdet_tiny_score"}
    if len(records) != 76 * len(methods) * len(by_view):
        raise ValueError("Unexpected number of Figure 4 points")
    for view, op in by_view.items():
        for method in methods:
            points = [r for r in records if r["space"] == view and r["method"] == method]
            if [float(r["threshold"]) for r in points] != [k / 100 for k in range(5, 81)]:
                raise ValueError(f"Check sweep for {method} on {view}")
            reported = next(r for r in detection if r["method"] == method and r["view"] == view)
            if method in score_keys:
                score = op[score_keys[method]]
                points = [r for r in points if float(r["threshold"]) == score]
            if not any(all(abs(float(p[key]) - float(reported[key])) <= .0501
                           for key in ("person_recall_pct", "far_per_h")) for p in points):
                raise ValueError(f"Missing Table 2 point on {method} {view} curve")
    derived, = rows("interpolated_recall")
    reference, = (r for r in rows("common_far") if r["method"] == "SAR-DVNet")
    avg = mean(float(derived[f"seed{i}_pct"]) for i in range(3))
    if (derived["method"] != "SAR-DVNet" or derived["view"] != "aerial"
            or reference["view"] != "aerial"
            or float(derived["far_per_h"]) != 6 or float(reference["far_per_h"]) != 6
            or round(avg, 1) != float(derived["mean_pct"])
            or round(avg, 1) != float(reference["person_recall_pct"])):
        raise ValueError("Check interpolated aerial recall for SAR-DVNet")
    print("Fig. 4 | 5 detectors x 2 views x 76 thresholds, all Table 2 markers checked")
    cfg = config("inference/calibration")
    coverage = rows("figure5_coverage")
    if len(coverage) != 70:
        raise ValueError("Expected 70 coverage points")
    for result in rows("calibration"):
        group = [p for p in coverage if p["space"] == result["space"]
                 and p["method"] == result["method"]]
        if [int(p["nominal_pct"]) for p in group] != cfg["nominal_percent"]:
            raise ValueError("Incomplete coverage curve")
        for p in group:
            if int(p["nominal_pct"]) == 95 and float(p["empirical_pct"]) != float(result["c95_pct"]):
                raise ValueError("C95 disagrees with Table 5")
            if p["method"] == "Calibrated DFL":
                if not float(p["low_pct"]) <= float(p["empirical_pct"]) <= float(p["high_pct"]):
                    raise ValueError("Invalid coverage interval")
        # Coverage is shown to 0.1 pp and ECE to 0.01 pp. Allow half a unit of each.
        error = mean(abs(float(p["empirical_pct"]) - float(p["nominal_pct"])) for p in group)
        if abs(error - float(result["ece_pp"])) > .0550001:
            raise ValueError("Coverage error exceeds display rounding tolerance")
    corr = rows("figure5_correlation")
    if [int(p["lag_ms"]) for p in corr] != list(range(40, 401, 40)):
        raise ValueError("Check held-out lags")
    acf = cfg["validation_acf"]
    time_constant = tau(acf["lag_s"], acf["rho"])
    for p in corr:
        if not float(p["low95"]) <= float(p["held_out_mean"]) <= float(p["high95"]):
            raise ValueError("Invalid ACF interval")
        prediction = exp(-float(p["lag_ms"]) / (1000 * time_constant))
        if not isclose(prediction, float(p["validation_model"]), abs_tol=1e-9):
            raise ValueError("Check fitted validation curve")
    for p in rows("acf"):
        match = next(r for r in corr if r["lag_ms"] == p["lag_ms"])
        if float(match["held_out_mean"]) != float(p["held_out_mean"]):
            raise ValueError("The ACF differs from Section 5.6")
    print("Fig. 5 | 70 coverage points, 10 held-out lags and validation model checked")
