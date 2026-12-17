"""Draw analytical illustrations for selected parts of Figs. 1–3 and 6."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from verify import config
from .plots import GOLD, NAVY, TEAL, GREY, panels


def diagram(title, steps):
    fig, ax = plt.subplots(figsize=(12, 3.1), layout="constrained")
    ax.axis("off")
    ax.set(xlim=(0, len(steps)), ylim=(0, 1))
    ax.text(.05, .88, title, color=NAVY, fontsize=16, weight="bold")
    for i, (name, detail) in enumerate(steps):
        color = [NAVY, TEAL, NAVY, TEAL][i % 4]
        ax.text(i + .5, .54, name, size=12, color="white", weight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=.65", fc=color, ec="none"))
        ax.text(i + .5, .29, detail, size=10, color=GREY, va="top", ha="center")
        if i:
            ax.annotate("", xy=(i + .08, .56), xytext=(i - .08, .56),
                        arrowprops=dict(arrowstyle="-|>", lw=1.6, color=GOLD))
    return fig


def geometry():
    """Illustrate Fig. 3(a) and (c) in relative coordinates."""
    protocol = config("simulation/protocol")
    height = protocol["measurement"]["visible_height_m"]
    radius = protocol["task"]["stand_off_m"]
    fig, (ray, terminal) = panels("Waterline localization and terminal stand-off",
                                   ["Height correction", "Target-centered geometry"], width=10)
    angle = np.linspace(0, 90 - protocol["measurement"]["min_grazing_deg"], 201)
    ray.plot(angle, height * np.tan(np.deg2rad(angle)), color=TEAL, lw=2.5)
    delta = height * np.tan(np.deg2rad(50))
    ray.scatter(50, delta, color=GOLD, zorder=3)
    ray.annotate(f"{delta:.3f} m at 50°", (50, delta), xytext=(-8, 10),
                 textcoords="offset points", ha="right", color=NAVY)
    ray.set(xlabel="Off-nadir angle (degrees)", ylabel="Range correction (m)")
    terminal.add_patch(plt.Circle((0, 0), radius, fill=False, ec=TEAL, lw=2, ls="--"))
    terminal.plot([-radius, 0], [0, 0], lw=1.5, color=GREY)
    terminal.scatter([-radius], [0], color=NAVY, s=88, marker=">", zorder=3)
    terminal.scatter([0], [0], color=GOLD, s=64, zorder=3)
    terminal.text(-.8 * radius, -.16 * radius, "USV", ha="left", va="top", color=NAVY)
    terminal.text(0, -.16 * radius, "Target", ha="center", va="top", color=NAVY)
    terminal.text(-radius / 2, .12 * radius, f"{radius:.1f} m", ha="center", color=TEAL)
    limit = 1.35 * radius
    terminal.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
                 xlabel="Relative east (m)", ylabel="Relative north (m)")
    fig.supxlabel(f"Visible center {height:.2f} m above water    /    Illustrative approach direction",
                  color=GREY, size=10)
    return fig


def detail():
    fig, axes = panels("Detail transfer   /   synthetic nine-site neighborhood",
                       ["Relation path", "Direct value path"])
    amplitude = np.linspace(0., 1., 100)
    # One site has value a, the other eight have value zero. All logits are equal.
    variance = 8 * amplitude ** 2 / 81
    axes[0].plot(variance, (amplitude - amplitude / 9) / 9, color=TEAL, lw=2.5)
    axes[0].set(xlabel="Neighborhood variance", ylabel="Derivative at the varying site",
                ylim=(-.004, .11))
    axes[1].plot(variance, np.ones_like(variance), color=GOLD, lw=2.5)
    axes[1].set(xlabel="Neighborhood variance", ylabel="Derivative w.r.t. projected guidance",
                ylim=(0, 1.1))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    figures = {
        "figure1_perception": diagram("From aerial detection to USV guidance", [
            ("Feature pyramid", "P5 attention and guided\nfeature reassembly"),
            ("Box distributions", "Four boundaries\n16 bins per boundary"),
            ("Position estimate", "Affine calibration and\nwaterline projection"),
            ("USV guidance", "Association, gating and\nstate update at exposure")]),
        "figure2_detail_transfer": detail(),
        "figure3_geometry": geometry(),
        "figure6_rescue": diagram("Four stages of cooperative maritime rescue", [
            ("Wide-area search", "Scan the search area\nwith the UAV camera"),
            ("Target localization", "Detect the target and send\nposition and covariance"),
            ("Guided approach", "Fix the approach axis\nat the 15 m boundary"),
            ("Confirmation", "Confirm for ≥3 s at 3 m\nthen hold position for ≥8 s")]),
    }
    for name, fig in figures.items():
        fig.savefig(out / (name + ".svg"), metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
