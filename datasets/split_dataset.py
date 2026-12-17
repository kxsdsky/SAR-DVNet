"""Group primary-benchmark clips without breaking cross-view or trajectory links."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import random

SPLITS = {"train": 0.8, "validation": 0.1, "test": 0.1}
VIEWS = ("aerial", "surface")
FIELDS = ("clip", "view", "sortie", "trajectories", "sync", "sea_state", "frames", "cohort")


def _tracks(row):
    return {t.strip() for t in row["trajectories"].split("|") if t.strip()}


def groups(rows):
    """Return connected components. Use opaque, globally consistent IDs per field."""
    parent = list(range(len(rows)))
    seen = {}
    clips = set()
    sortie_view = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        if any(row.get(k) is None or row[k] != row[k].strip() for k in FIELDS):
            raise ValueError("Check manifest fields and surrounding whitespace")
        if not row["sea_state"]:
            raise ValueError("Supply a sea-condition stratum")
        if row["cohort"] != "primary" or row["view"] not in VIEWS:
            raise ValueError("Expected primary clips with view aerial or surface")
        if not row["clip"] or row["clip"] in clips or not row["sortie"] or int(row["frames"]) <= 0:
            raise ValueError("Supply unique clip IDs, sortie IDs and positive frame counts")
        if sortie_view.setdefault(row["sortie"], row["view"]) != row["view"]:
            raise ValueError("Each sortie must belong to one platform view")
        clips.add(row["clip"])
        keys = [("sortie", row["sortie"]), ("sync", row["sync"])]
        keys += [("track", t) for t in sorted(_tracks(row))]
        for kind, ident in keys:
            if ident:
                other = seen.setdefault((kind, ident), i)
                parent[root(i)] = root(other)
    linked = defaultdict(list)
    for i, row in enumerate(rows):
        linked[root(i)].append(row)
    return list(linked.values())


def split(rows, seed=0, attempts=128):
    """Search for a balanced candidate while keeping connected groups intact."""
    rows = sorted(rows, key=lambda r: r["clip"])
    linked = groups(rows)
    if len(linked) < 3 or attempts < 1:
        raise ValueError("Need three separable components and at least one attempt")
    counts = []
    tracked = []
    for cluster in linked:
        c = Counter()
        for r in cluster:
            c[r["view"]] += int(r["frames"])
            c[r["view"], r["sea_state"]] += int(r["frames"])
        counts.append(c)
        tracked.append({r["view"] for r in cluster if _tracks(r)})
    # Reserve enough independent groups for every view in all three subsets.
    support = Counter(v for views in tracked for v in views)
    if any(support[v] < len(SPLITS) for v in VIEWS):
        raise ValueError("Each view needs at least three separable groups with trajectories")
    totals = sum(counts, Counter())
    rng = random.Random(seed)
    order = list(range(len(linked)))
    best = float("inf")
    result = None
    for _ in range(attempts):
        rng.shuffle(order)
        assigned = {s: [] for s in SPLITS}
        used = {s: Counter() for s in SPLITS}
        covered = {v: set() for v in VIEWS}
        remaining = support.copy()
        unassigned = totals.copy()
        for i in order:
            remaining.subtract(tracked[i])
            unassigned.subtract(counts[i])
            final_strata = [k for k in counts[i] if isinstance(k, tuple) and not unassigned[k]]

            def feasible(s):
                for view in tracked[i]:
                    if len(covered[view] | {s}) + remaining[view] < len(SPLITS):
                        return False
                # When assigning the last group in a stratum, both held-out
                # subsets must cover it or both must leave it to training.
                for key in final_strata:
                    in_val = bool(used["validation"][key]) or s == "validation"
                    in_test = bool(used["test"][key]) or s == "test"
                    if in_val != in_test:
                        return False
                return True

            options = [s for s in SPLITS if feasible(s)]
            if not options:
                break
            rng.shuffle(options)

            def delta(s):
                change = 0
                for key, value in counts[i].items():
                    error = used[s][key] / totals[key] - SPLITS[s]
                    weight = 1 if isinstance(key, str) else 0.25
                    change += weight * ((error + value / totals[key]) ** 2 - error ** 2)
                return change

            choice = min(options, key=delta)
            assigned[choice].append(i)
            used[choice].update(counts[i])
            for view in tracked[i]:
                covered[view].add(choice)
        if sum(map(len, assigned.values())) < len(linked):
            continue
        cost = sum((1 if isinstance(k, str) else 0.25) * (used[s][k] / n - SPLITS[s]) ** 2
                   for s in SPLITS for k, n in totals.items())
        if cost < best:
            best = cost
            result = {r["clip"]: s for s, ids in assigned.items() for i in ids for r in linked[i]}
            if cost == 0:
                break
    if result is None:
        raise ValueError("No valid split found. Check linked groups and sea strata or increase attempts")
    audit(rows, result)
    return result


def summary(rows, assignment):
    """Check split integrity and count independent tracks, frames and strata per view."""
    if set(assignment) != {row["clip"] for row in rows} or set(assignment.values()) != set(SPLITS):
        raise ValueError("Require a complete three-way assignment")
    for cluster in groups(rows):
        if len({assignment[r["clip"]] for r in cluster}) != 1:
            raise ValueError("A linked group spans more than one split")
    trajectories = defaultdict(set)
    strata = defaultdict(Counter)
    for r in rows:
        key = r["view"], assignment[r["clip"]]
        trajectories[key].update(_tracks(r))
        strata[key][r["sea_state"]] += int(r["frames"])
    result = {}
    for view in VIEWS:
        for subset in SPLITS:
            key = view, subset
            if not trajectories[key]:
                raise ValueError(f"Missing {view} trajectory support in {subset}")
            result[key] = {"frames": sum(strata[key].values()),
                           "trajectories": len(trajectories[key]),
                           "frames_by_sea_state": dict(sorted(strata[key].items()))}
        if set(strata[view, "validation"]) != set(strata[view, "test"]):
            raise ValueError(f"Validation and test sea strata differ for {view}")
    return result


def audit(rows, assignment):
    """Validate the assignment and return frame counts by (view, split)."""
    return {k: v["frames"] for k, v in summary(rows, assignment).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=128)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if not rows or any(k not in rows[0] for k in FIELDS):
        parser.error(f"Expected CSV fields {FIELDS}")
    assignment = split(rows, args.seed, args.attempts)
    for (view, subset), stats in summary(rows, assignment).items():
        print(view, subset, stats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as dest:
        out = csv.writer(dest)
        out.writerow(["clip", "split"])
        out.writerows(sorted(assignment.items()))


if __name__ == "__main__":
    main()
