# Dataset partitioning

The primary benchmark covers 36 missions and 44 platform-view sorties. Eight missions have synchronized views, with six in training and one each in validation and testing. The primary split contains 27,713 annotated frames in 110 clips with 120 trajectories. [Table 1 counts](../visualization/data/splits.csv) give the reported totals by view and subset.

| View | Recording | Primary test frames | Continuous FAR exposure |
|---|---|---:|---:|
| Aerial | 1920 × 1080 at 25 FPS | 1,569 | 100 + 200 min |
| Surface | 1920 × 1080 at 30 FPS | 1,202 | 75 + 225 min |

The two exposure terms are the primary and supplementary streams. Use the primary test split for Table 2 AP and trajectory recall. Score FAR on all five hours per view. Keep supplementary, external and closed-loop data out of the partitioner. Fit thresholds and covariance parameters on validation data.

## Build a candidate split

Run from the repository root with a fresh output filename.

~~~sh
python -m datasets.split_dataset examples/synthetic_samples/clips.csv outputs/split.csv --seed 0
~~~

The synthetic example contains 14 clips and 100 annotated frames per view. Each CSV row represents one clip. Use opaque identifiers that remain consistent across the manifest.

| Field | Meaning |
|---|---|
| `clip` | Unique clip key |
| `view` | `aerial` or `surface` |
| `sortie` | Unique to one view and shared by all clips from the same sortie |
| `trajectories` | Global track keys separated by `\|`, blank if absent |
| `sync` | Common key for a synchronized group across views, otherwise blank |
| `sea_state` | Sea-condition stratum |
| `frames` | Number of annotated frames in the clip |
| `cohort` | `primary` |

The splitter joins clips transitively by sortie, trajectory or synchronized group. Within each view, it targets an 80/10/10 allocation of annotated frames while balancing sea conditions. The assignment keeps each linked group in one subset.

## Check a candidate split

The script prints frame counts, distinct trajectories and frames per sea condition for each view and subset. In the example, both views have 80 training frames, 10 validation frames and 10 test frames. Each held-out subset has five frames per sea condition in each view.

| Check | Reference implementation |
|---|---|
| Independent support | Each view has at least one trajectory in each subset. A trajectory spanning several clips counts once per view and subset. |
| Sea conditions | Within a view, validation and test cover the same set of sea conditions. Inspect the counts to assess the balance between them. |
| Incomplete assignment | The search stops before writing a CSV if it cannot meet the checks. Review linked groups and stratum support, or increase `--attempts` above its default of 128. |

For an existing assignment, call `summary(rows, assignment)` with manifest rows and a mapping from clip keys to subset names. It applies the same checks. The frame targets and grouping rules follow Section 5.1. The minimum support, matching stratum sets, search weights, restarts and example seed are reference choices. The historical clip manifest and assignments require separate access.

## Local inputs

Keep approved materials outside version control. The [aerial](aerial/), [surface](surface/) and [annotation](annotations/) directories document the expected inputs. The repository contains no recordings or individual annotations.
