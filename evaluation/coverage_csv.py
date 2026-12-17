"""Generate nominal versus empirical coverage from approved, matched residuals."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from .calibration import diagnostics


def coverage_rows(records):
    """Group by coordinate space and estimator. Input must already use common matches."""
    groups = defaultdict(list)
    for r in records:
        if r["space"] not in ("image", "sea") or not r["method"]:
            raise ValueError("Check method and space")
        groups[r["space"], r["method"]].append(r)
    if not groups:
        raise ValueError("No residual records")
    levels = (20, 50, 68, 80, 90, 95, 99)
    for (space, method), group in sorted(groups.items()):
        errors = np.array([[r["ex"], r["ey"]] for r in group], dtype=float)
        cov = np.array([[[r["xx"], r["xy"]], [r["xy"], r["yy"]]] for r in group], dtype=float)
        if not (np.isfinite(errors).all() and np.isfinite(cov).all()):
            raise ValueError("Expected finite residuals and covariance entries")
        result = diagnostics(errors, cov, np.array(levels) / 100)
        for level, observed in zip(levels, result["coverage"]):
            yield space, method, level, 100 * observed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as src:
        values = list(coverage_rows(csv.DictReader(src)))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        writer.writerow(["space", "method", "nominal_pct", "empirical_pct"])
        writer.writerows(values)


if __name__ == "__main__":
    main()
