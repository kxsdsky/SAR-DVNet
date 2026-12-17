"""Original plots of reported summary values and optional user-supplied curves."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.temporal_correlation import tau
from experiments.sea_trials.paired import wilson
from verify import rows

NAVY, TEAL, GOLD, GREY = "#173858", "#007F76", "#CD6927", "#56748D"
COLORS = [NAVY, TEAL, GOLD, "#775B9A", "#748C41"]


def panels(title, names, width=10, height=4.4):
    fig, axes = plt.subplots(1, len(names), figsize=(width, height),
                             layout="constrained", squeeze=False)
    fig.suptitle(title, color=NAVY, weight="bold", size=14)
    for axis, name in zip(axes[0], names):
        axis.set_title(name, color=GREY, loc="left", pad=12, size=11)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#BBC9D3")
        axis.grid(axis="y", color="#E0E9EE", linewidth=.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=NAVY, labelsize=9)
    return fig, axes[0]


def figure4():
    """Plot the means in scan order. Table 2 provides the deployment markers."""
    fig, axes = panels("Person recall across the score sweep", ["Aerial", "Surface"],
                       11.6, 5.3)
    methods = ("SAR-DVNet", "RTMDet-Tiny", "YOLO11-N", "NanoDet-Plus", "RT-DETRv2-S")
    data, table = rows("figure4_means"), rows("detection")
    for ax, view in zip(axes, ("aerial", "surface")):
        inset = ax.inset_axes([.58, .09, .38, .32])
        inset.tick_params(labelsize=7, colors=GREY)
        inset.set(xlim=(0, 200), ylim=(0, 100), xticks=(0, 100, 200), yticks=(0, 50, 100))
        inset.grid(alpha=.15)
        for spine in inset.spines.values():
            spine.set_color(GREY)
        for name, color, symbol, style in zip(methods, COLORS, ("*", "o", "s", "D", "^"),
                                              ("-", "-", "--", ":", "-.")):
            series = [r for r in data if r["space"] == view and r["method"] == name]
            series.sort(key=lambda r: float(r["threshold"]))
            x = [float(p["far_per_h"]) for p in series]
            y = [float(p["person_recall_pct"]) for p in series]
            marker = next(r for r in table if r["method"] == name and r["view"] == view)
            ax.plot(x, y, color=color, ls=style, lw=2.35 if symbol == "*" else 1.6)
            inset.plot(x, y, color=color, ls=style, lw=1.1)
            ax.scatter(float(marker["far_per_h"]), float(marker["person_recall_pct"]),
                       label=name, color=color, marker=symbol, s=140 if symbol == "*" else 53,
                       zorder=4, edgecolors="white", linewidth=.9)
        ax.axvline(6., color=GREY, ls="--", lw=.85)
        ax.set(xlabel="Test FAR (events/h)", ylabel="Person recall (%)", xlim=(0, 20),
               ylim=(45, 85) if view == "aerial" else (35, 75))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    return fig


def figure5():
    """Compare seven-level coverage and held-out residual correlation."""
    fig, axes = panels("Calibration and projection residuals",
                       ["UAV image plane", "Sea surface", "Residual autocorrelation"], 14, 5)
    methods = ("Calibrated DFL", "Raw DFL", "Fixed covariance", "Gaussian-NLL head", "MC dropout")
    data = rows("figure5_coverage")
    for ax, space in zip(axes[:2], ("image", "sea")):
        ax.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1, label="Ideal")
        for name, color, symbol, style in zip(methods, COLORS, ("o", "s", "D", "^", "v"),
                                              ("-", "-", "--", ":", "-.")):
            series = [r for r in data if r["space"] == space and r["method"] == name]
            x = [float(p["nominal_pct"]) for p in series]
            y = [float(p["empirical_pct"]) for p in series]
            if name == "Calibrated DFL":
                ax.fill_between(x, [float(p["low_pct"]) for p in series],
                                [float(p["high_pct"]) for p in series], color=color, alpha=.16)
            ax.plot(x, y, color=color, ls=style, marker=symbol, lw=1.7, label=name,
                    markersize=5, markeredgecolor="white", markeredgewidth=.6)
        ax.set(xlim=(0, 102), ylim=(0, 102), xlabel="Nominal coverage (%)", ylabel="Empirical coverage (%)")
    ax = axes[2]
    acf = rows("figure5_correlation")
    lag = np.array([float(p["lag_ms"]) for p in acf])
    model_x = np.arange(40, 401)
    inset = ax.inset_axes([.44, .48, .52, .46])
    for target in (ax, inset):
        target.fill_between(lag, [float(p["low95"]) for p in acf],
                            [float(p["high95"]) for p in acf], color=TEAL, alpha=.18)
        target.plot(lag, [float(p["held_out_mean"]) for p in acf], color=TEAL, marker="o",
                    markersize=4, label="Held-out ACF")
        target.plot(model_x, np.exp(-model_x / (1000 * tau())), color=GOLD, ls="--",
                    label="Validation model")
    inset.set(xlim=(155, 405), ylim=(-.004, .045), xticks=(160, 280, 400), yticks=(0, .02, .04))
    inset.tick_params(labelsize=7, colors=GREY)
    for spine in inset.spines.values():
        spine.set_color(GREY)
    ax.set(xlabel="Lag (ms)", ylabel="Correlation", ylim=(-.02, .47))
    handles, labels = [], []
    for panel in (axes[0], axes[2]):
        h, names = panel.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(names)
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    return fig


def performance():
    fig, axes = panels("Supplementary comparison at a common test FAR", ["Aerial", "Surface"])
    deployment = {(r["method"], r["view"]): r for r in rows("detection")}
    comparison = {(r["method"], r["view"]): r for r in rows("common_far")}
    for ax, view in zip(axes, ("aerial", "surface")):
        for m, color in zip(("SAR-DVNet", "YoloOW", "Enhanced YOLO11-N"), COLORS):
            point = deployment[m, view]
            ax.scatter(float(point["far_per_h"]), float(point["person_recall_pct"]),
                       s=61, color=color, marker="o", label=m)
            if (m, view) in comparison:
                point = comparison[m, view]
                ax.scatter(float(point["far_per_h"]), float(point["person_recall_pct"]),
                           s=61, color=color, marker="D")
        ax.axvline(6, color=GREY, lw=.8, ls=":", zorder=0)
        ax.set(xlabel="Test FAR (events/h)", ylabel="Person recall (%)", xlim=(2.5, 11))
        ax.margins(y=.22)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.supxlabel("Circles show deployment points. Diamonds compare recall at 6 events/h.",
                  size=9, color=GREY)
    return fig


def calibration():
    fig, axes = panels("Position uncertainty and temporal dependence",
                       ["UAV image plane", "Sea surface", "Residual autocorrelation"], 13, 4.7)
    for ax, space in zip(axes, ("image", "sea")):
        records = [r for r in rows("calibration") if r["space"] == space]
        names = [r["method"] for r in records]
        values = [float(r["c95_pct"]) for r in records]
        ax.barh(names, values, color=[GREY] * 4 + [TEAL], height=.6)
        ax.axvline(95, lw=1.1, color=GOLD, ls="--")
        ax.set(xlim=(0, 103), xlabel="Coverage at nominal 95% (%)")
        for i, v in enumerate(values):
            ax.text(v - 2, i, f"{v:.1f}", ha="right", va="center", color="white", size=9)
    ax = axes[2]
    lag = np.arange(0, 401)
    ax.plot(lag, np.exp(-lag / (1000 * tau())), color=NAVY, label="Validation model")
    points = rows("figure5_correlation")
    ax.scatter([float(r["lag_ms"]) for r in points], [float(r["held_out_mean"]) for r in points],
               color=GOLD, label="Held-out means", zorder=3)
    ax.set(xlabel="Lag (ms)", ylabel="Correlation")
    ax.legend(frameon=False, fontsize=8)
    return fig


def outcomes():
    fig, axes = panels("Rendezvous success", ["Simulation    /    1,200 scenarios",
                                               "Manikin trials    /    24 blocks"], 11)
    for ax, setting in zip(axes, ("simulation", "sea")):
        selected = [r for r in rows("rescue") if r["setting"] == setting]
        for i, r in enumerate(selected):
            n, k = int(r["n"]), int(r["successes"])
            lo, hi = wilson(k, n)
            color = TEAL if r["method"] == "SAR-DVNet" else GREY
            ax.hlines(i, 100 * lo, 100 * hi, color=color, lw=2)
            ax.scatter(100 * k / n, i, color=color, s=60)
            ax.text(103, i, f"{100*k/n:.1f}%", va="center", color=color, weight="bold")
        ax.set_yticks(range(len(selected)), [r["method"] for r in selected])
        ax.set(xlim=(0, 123), xticks=[0, 25, 50, 75, 100], ylim=(3.6, -.6),
               xlabel="Success (%) with Wilson 95% intervals")
    return fig


def timeline(path, label):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = next(csv.DictReader(f))
    keys = ["acquisition_s", "entry_s", "confirmation_start_s", "confirmation_end_s", "termination_s"]
    lock, entry, start, end, stop = (float(r[k]) for k in keys)
    held = float(r["held_s"])
    if not 0 <= lock <= entry <= start <= end <= end + held <= stop:
        raise ValueError("Use a complete event row with ordered times")
    fig, axes = panels("Mission intervals   /   " + label, ["Elapsed time", "Terminal phase"])
    for ax, stages in zip(axes, ([("Search", 0, lock), ("Approach", lock, entry),
                                  ("Terminal", entry, stop)],
                                 [("Confirmation", start, end), ("Station hold", end, end + held)])):
        for j, (name, begin, finish) in enumerate(stages):
            ax.barh(j, finish - begin, left=begin, color=COLORS[j], height=.48)
            ax.text((begin + finish) / 2, j, f"{finish-begin:g} s", ha="center",
                    va="center", color="white", weight="bold", fontsize=8)
        ax.set_yticks(range(len(stages)), [s[0] for s in stages])
        ax.set_xlim(stages[0][1], stages[-1][-1])
        ax.invert_yaxis()
        ax.set_xlabel("Time from mission start (s)")
    return fig


def curves(path, kind):
    """Read complete user-supplied summaries, one mean point per method and abscissa."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        points = list(csv.DictReader(f))
    if kind == "coverage":
        spaces, x, y = ("image", "sea"), "nominal_pct", "empirical_pct"
        xlabel, ylabel = "Nominal coverage (%)", "Observed coverage (%)"
    else:
        spaces, x, y = ("aerial", "surface"), "far_per_h", "person_recall_pct"
        xlabel, ylabel = "Test FAR (events/h)", "Person recall (%)"
    fig, axes = panels("User-supplied " + kind + " curves", [s.capitalize() for s in spaces])
    for ax, space in zip(axes, spaces):
        subset = [r for r in points if r["space"] == space]
        if not subset:
            raise ValueError(f"Missing {space} observations")
        if kind == "coverage":
            ax.plot([0, 100], [0, 100], color=GREY, ls="--", linewidth=1)
        for i, name in enumerate(sorted({r["method"] for r in subset})):
            data = [r for r in subset if r["method"] == name]
            data.sort(key=lambda r: float(r["threshold"]) if kind == "recall" else float(r[x]))
            xs, ys = [float(r[x]) for r in data], [float(r[y]) for r in data]
            color = COLORS[i % len(COLORS)]
            ax.plot(xs, ys, marker="." if len(xs) < 12 else None, color=color, label=name)
            if all(r.get("low_pct") and r.get("high_pct") for r in data):
                ax.fill_between(xs, [float(r["low_pct"]) for r in data],
                                 [float(r["high_pct"]) for r in data], color=color, alpha=.12)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.legend(frameon=False, fontsize=8)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--recall", type=Path)
    p.add_argument("--coverage", type=Path)
    p.add_argument("--timeline", type=Path, help="Draw a separate timeline from a complete event row")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plots = {"figure4_recall": figure4(), "figure5_calibration": figure5(),
             "supplementary_operating_points": performance(), "uncertainty": calibration(),
             "outcomes": outcomes()}
    for kind in ("recall", "coverage"):
        if path := getattr(args, kind):
            plots[kind] = curves(path, kind)
    if args.timeline:
        sample = Path(__file__).resolve().parents[2] / "examples/synthetic_samples/events.csv"
        if args.timeline.resolve() == sample:
            plots["synthetic_timeline"] = timeline(sample, "synthetic example")
        else:
            plots["timeline"] = timeline(args.timeline, "user input")
    for name, fig in plots.items():
        output = args.out / (name + ".svg")
        fig.savefig(output, metadata={"Date": None})
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    main()
