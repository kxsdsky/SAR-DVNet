"""Recompute quantities identifiable from the supplied manuscript aggregates."""
import csv
import json
from math import isclose, prod
from pathlib import Path
from statistics import mean, stdev

from evaluation.false_alarm_rate import rate
from evaluation.temporal_correlation import inflation, tau
from experiments.communication.metrics import kbps
from experiments.sea_trials.paired import paired_from_counts, wilson
from evaluation.figure_checks import verify_curves

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / "visualization" / "data" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    if not records or any(None in r or None in r.values() for r in records):
        raise ValueError(f"Malformed {name}.csv")
    return records


def config(name):
    return json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))


def check(actual, expected, label, tolerance=1e-8):
    if not isclose(actual, expected, abs_tol=tolerance):
        raise ValueError(f"{label}: expected {expected}, received {actual}")


def main():
    splits = rows("splits")
    for column, expected in dict(sorties=44, clips=110, frames=27713, trajectories=120).items():
        check(sum(int(r[column]) for r in splits), expected, column)
    print("Table 1 | 44 sorties, 110 clips, 27,713 frames, 120 trajectories")
    operating = config("inference/operating_points")
    check(operating["person_recall"]["match_iou"], .50, "Person recall IoU")
    check(operating["nms_iou"], .60, "NMS IoU")
    check(operating["association"]["min_iou"], .30, "cross-frame association IoU")
    check(operating["association"]["max_center_distance_diagonals"], .50, "association radius")
    check(operating["validation_budget_events_h"], 6.0, "validation FAR budget")
    for view, op in operating["views"].items():
        exposure = (op["primary_minutes"] + op["supplementary_minutes"]) / 60
        seeds = [r for r in rows("false_alarms") if r["view"] == view]
        if sorted(int(r["seed"]) for r in seeds) != config("training/protocol")["seeds"]:
            raise ValueError("Inconsistent seed set")
        for r in seeds:
            check(float(r["hours"]), exposure, "exposure")
        rates = [rate(int(r["events"]), exposure) for r in seeds]
        det = next(r for r in rows("detection") if r["method"] == "SAR-DVNet" and r["view"] == view)
        check(mean(rates), float(det["far_per_h"]), "FAR")
        check(stdev(rates), .20, "FAR SD")
        print(f"Table 2 | {view}: {mean(rates):.2f} +/- {stdev(rates):.2f} events/h")
    verify_curves(rows, config)
    components = rows("components")
    full, no_quality = (float(components[i]["rmse_m"]) for i in (0, 3))
    check(round(100 * (1 - full / no_quality), 1), 35.6, "RMSE reduction")
    print(f"Table 3 | localization RMSE reduction: {100 * (1 - full / no_quality):.1f}%")
    for view in ("aerial", "surface"):
        external = [r for r in rows("conditions") if r["cohort"] == "external"]
        best = max(external, key=lambda r: float(r[f"{view}_recall_pct"]))
        if best["condition"] != "Unseen waters":
            raise ValueError(f"Check external recall for {view}")
    print("Table 4 | highest external recall in unseen waters for both views")
    for space in ("image", "sea"):
        estimates = [r for r in rows("calibration") if r["space"] == space]
        for key in ("ece_pp", "nll", "energy_score"):
            if min(estimates, key=lambda r: float(r[key]))["method"] != "Calibrated DFL":
                raise ValueError(f"Check {space} {key}")
    print("Table 5 | lowest ECE, NLL and energy score for calibrated DFL in both spaces")
    acf = config("inference/calibration")["validation_acf"]
    time_constant = tau(acf["lag_s"], acf["rho"])
    check(round(1000 * time_constant, 1), 44.9, "correlation time")
    print(f"Section 5.6 | tau: {1000*time_constant:.1f} ms, inflation at 40 ms: {inflation(.04):.2f}")
    layout = config("simulation/protocol")
    sim = layout["simulation"]
    trials = layout["manikin_trials"]
    n_sim = prod([len(sim["sea_states"]), len(sim["initial_distance_m"]), sim["paired_per_cell"]])
    n_sea = trials["days"] * trials["blocks_per_day"]
    check(n_sea * trials["configurations_per_block"], 96, "sea sorties")
    for r in rows("rescue") + rows("ablation") + rows("replays"):
        lo, hi = wilson(int(r["successes"]), int(r["n"]))
        check(round(100 * lo, 1), float(r["wilson95_low_pct"]), "Wilson lower bound")
        check(round(100 * hi, 1), float(r["wilson95_high_pct"]), "Wilson upper bound")
    for setting, n in (("simulation", n_sim), ("sea", n_sea)):
        data = {r["method"]: r for r in rows("rescue") if r["setting"] == setting}
        check(len(data), 4, f"{setting} configurations")
        for r in data.values():
            check(int(r["n"]), n, "comparison size")
        base, method = data["Baseline"], data["SAR-DVNet"]
        old, new = int(base["successes"]), int(method["successes"])
        saved = float(base["mean_ttff_s"]) - float(method["mean_ttff_s"])
        check(saved, 44.3 if setting == "sea" else 33.3, "TTFF difference")
        check(100 * (new - old) / n, 25.0 if setting == "sea" else 22.5, "success gain")
        print(f"Table 6 | {setting}: {old}/{n} to {new}/{n}, TTFF shorter by {saved:.1f} s")
        if setting == "sea":
            info = rows("sea_comparison")[0]
            check(int(info["blocks"]), n, "block count")
            gains = int(info["method_only_success"])
            losses = int(info["baseline_only_success"])
            check(new - old, gains - losses, "discordant pairs")
            result = paired_from_counts(old - losses, gains, losses, n - old - gains)
            check(result["gain_pp"], float(info["reported_gain_pp"]), "paired gain")
            check(result["p_exact"], float(info["reported_exact_p"]), "exact McNemar")
            lower, upper = result["ci95_pp"]
            check(round(lower, 1), float(info["reported_low_pp"]), "Newcombe lower bound")
            check(round(upper, 1), float(info["reported_high_pp"]), "Newcombe upper bound")
            print(f"Paired sea trials | +{result['gain_pp']:.1f} pp, "
                  f"95% CI [{lower:.1f}, {upper:.1f}], exact p = {result['p_exact']:.5f}")
    for r in rows("ablation") + rows("replays"):
        check(int(r["n"]), n_sim, "simulation count")
        check(sum(int(r[k]) for k in ("successes", "missed_locks", "approach_timeouts")),
              n_sim, "outcome partition")
    ablation = {(r["detector"], r["covariance"]): r for r in rows("ablation")}
    fixed, calibrated = [ablation["SAR-DVNet", key] for key in ("fixed", "calibrated")]
    for detector, expected in (("Baseline", 79), ("SAR-DVNet", 21)):
        check(int(ablation[detector, "fixed"]["missed_locks"]), expected, "fixed missed locks")
    for setting, expected in (("fixed", 6.92), ("calibrated", 5.75)):
        sar = ablation["SAR-DVNet", setting]
        rtm = ablation["RTMDet-Tiny", setting]
        gain = 100 * (int(sar["successes"]) - int(rtm["successes"])) / n_sim
        check(round(gain, 2), expected, f"{setting} rendezvous gain (pp)")
    reference = ablation["RTMDet-Tiny", "calibrated"]
    extra = int(calibrated["successes"]) - int(reference["successes"])
    check(extra, 69, "additional rendezvous")
    for name, expected in (("missed_locks", 25), ("approach_timeouts", 44)):
        check(int(reference[name]) - int(calibrated[name]), expected, f"reduction in {name}")
    print(f"Table 7 | missed locks: 79 to 21, calibrated comparison vs RTMDet-Tiny: +{extra}")
    reduction = 100 * (1 - int(calibrated["approach_timeouts"]) / int(fixed["approach_timeouts"]))
    check(round(reduction, 1), 67.2, "timeout reduction")
    print(f"Table 7 | post-lock timeouts down {reduction:.1f}%")
    for r in rows("hil"):
        check(int(r["n"]), 40, "HIL pairs")
        if r["link"] == "severe":
            gain = float(r["success_on_pct"]) - float(r["success_off_pct"])
            check(gain, 17.5, "severe HIL")
            print(f"Table 8 | severe HIL at {r['hz']} Hz: +{gain:.1f} pp")
    packet = config("deployment/edge")["report"]
    for kind, expected in (("payload", 9.6), ("datagram", 17.6)):
        throughput = kbps(packet[kind + "_bytes"], packet["rate_hz"])
        check(throughput, expected, kind)
        print(f"Link | {kind}: {throughput:.2f} kbps")


if __name__ == "__main__":
    main()
