# Plotting the manuscript results

Run both commands from the repository root. The [concept module](source/concepts.py) illustrates the methods and rescue sequence. The [plotting module](source/plots.py) draws the reported curves from numerical summaries. Both write SVG files to `outputs/`.

~~~sh
python -m visualization.source.concepts --out outputs
python -m visualization.source.plots --out outputs
~~~

## Manuscript figures

| Manuscript | Local output | What the code draws |
|---|---|---|
| Fig. 1 | `figure1_perception.svg` | How the USV uses UAV detections and position estimates for guidance |
| Fig. 2(a)–(c) | `figure2_detail_transfer.svg` | Derivatives along the relation and direct value paths in a synthetic nine-site neighborhood |
| Fig. 3(a) and (c) | `figure3_geometry.svg` | Range correction for a visible center 0.18 m above the water and a 3.0 m stand-off in target-centered coordinates |
| Fig. 4 | `figure4_recall.svg` | Person recall versus test false-alarm rate (FAR) for five detectors in each view, with deployment points from Table 2 |
| Fig. 5 | `figure5_calibration.svg` | Coverage in the image and sea-surface planes, confidence bands for calibrated DFL, and residual autocorrelation at ten lags with a fitted decay curve |
| Fig. 6(c1)–(c4) | `figure6_rescue.svg` | Wide-area search, detection and localization, guided approach, and confirmation at stand-off |

The diagrams for Figs. 1–3 and 6 illustrate selected mechanisms. The [LQE implementation](../models/lqe.py) covers the score correction in Fig. 2(d). The public package excludes the mission endpoints in Fig. 3(b), the camera frames in Fig. 6(a) and (b), and the original artwork and image panels.

## Supplementary plots

| Local output | Source | Interpretation |
|---|---|---|
| `supplementary_operating_points.svg` | Table 2 and Section 5.3 | Deployment points for three detectors in both views and recall at 6 events/h for three detectors in the aerial view and two in the surface view |
| `uncertainty.svg` | Table 5 and Section 5.6 | C95 in two spaces, ten held-out autocorrelations and a continuous model fitted on validation data |
| `outcomes.svg` | Table 6 | Rendezvous success rates with Wilson 95% confidence intervals for each configuration |

## Plot data and precision

**Figure 4.** The [threshold sweep](data/figure4_means.csv) contains 760 points across five detectors and two views. Each point pairs the mean test FAR and mean Person recall at one score threshold across three seeds. The plot preserves threshold order, including repeated FAR values. The markers show the validation-selected operating points at Table 2 precision.

The [operating points](../configs/inference/operating_points.json) use a validation budget of 6.0 events/h. The table below gives the resulting test rates. In Section 6.1, both RTMDet-Tiny configurations use the two RTMDet-Tiny thresholds below for frame-by-frame inference.

| Detector | View | Score threshold | Test FAR (events/h) | Person recall |
|---|---|---:|---:|---:|
| SAR-DVNet | Aerial | 0.42 | 3.60 | 75.2% |
| SAR-DVNet | Surface | 0.45 | 4.80 | 64.1% |
| RTMDet-Tiny | Aerial | 0.36 | 9.7 | 73.9% |
| RTMDet-Tiny | Surface | 0.38 | 11.6 | 62.6% |

**Section 5.3.** At a test FAR of 6.0 events/h, SAR-DVNet achieved 77.8% recall in the [aerial view](data/interpolated_recall.csv). For each seed, we kept the highest recall at each repeated FAR and interpolated to 6.0 events/h before averaging across seeds. The [comparison](data/common_far.csv) also includes YoloOW and Enhanced YOLO11-N in both views. Figure 4 averages recall and FAR at each score threshold, so interpolating its mean curves can yield different values.

**Figure 5.** The [coverage file](data/figure5_coverage.csv) reports empirical coverage to one decimal place. For calibrated DFL in the image plane, the mean absolute coverage error across the seven rounded points is 1.43 percentage points (pp). Table 5 reports 1.44 pp. The checker allows 0.05 pp for curve rounding and 0.005 pp for table rounding, and checks coverage at the 95% level directly. The [correlation file](data/figure5_correlation.csv) separates the held-out estimates and confidence limits from the exponential model fitted to the validation correlation of 0.41 at 40 ms.

## Additional inputs

Use an approved local CSV for each optional argument. The renderer reads the following headers. All times are elapsed seconds. Each invocation replaces plots of the same name inside the output directory.

| Option | Columns |
|---|---|
| `--recall` | `space,method,threshold,far_per_h,person_recall_pct` |
| `--coverage` | `space,method,nominal_pct,empirical_pct` and optional `low_pct,high_pct` |
| `--timeline` | First complete event row in the [example schema](../examples/synthetic_samples/events.csv) |

For Fig. 4, use `aerial` and `surface`. Average FAR and recall separately across seeds at each threshold from 0.05 to 0.80. Use [common_far_recall](../evaluation/detection_metrics.py) on the individual seed curves for the comparison at a common FAR.

For Fig. 5, use `image` and `sea` with nominal percentages 20, 50, 68, 80, 90, 95 and 99. Generate a new series from matched errors and covariance matrices with [diagnostics](../evaluation/calibration.py). The reported Table 5 ECE uses all seven levels. A C95 value alone cannot recover the curve or its confidence interval.

### Optional mission timeline

The following example draws a separate `synthetic_timeline.svg` from the first row of the synthetic event file. The timeline illustrates the scoring rules and has no manuscript figure number.

~~~sh
python -m visualization.source.plots --timeline examples/synthetic_samples/events.csv --out outputs
~~~

With a different input file, the command writes `timeline.svg`. Use elapsed times from a complete event record and omit coordinates and identifying metadata.

## Coverage example

Run these commands from the project root. Use a fresh CSV filename on subsequent runs.

~~~sh
python -m evaluation.coverage_csv examples/synthetic_samples/residuals.csv outputs/example_coverage.csv
python -m visualization.source.plots --coverage outputs/example_coverage.csv --out outputs
~~~

The example uses five invented errors per space. Supply one pre-gate common match per row and method. The columns `ex,ey` give signed center errors and `xx,xy,yy` give the symmetric covariance entries. Use pixels and squared pixels for `image`, meters and squared meters for `sea`. Group estimators over the same matched instances within each coordinate space.
