# Results and provenance

The CSV files below distinguish study summaries, averaged plotting coordinates and quantities derived from them. Values in percent use a 0–100 scale. Differences between percentages use percentage points (pp). Empty cells denote unavailable or inapplicable quantities. The [synthetic examples](../examples/synthetic_samples/) use invented inputs and never contribute to the study results.

The [plotting guide](../visualization/README.md#manuscript-figures) maps all six manuscript figures to the public code. Figures 4 and 5 use the curve data listed below. The other four outputs illustrate selected methods and stages of the rescue.

| Manuscript | Data | What the rows describe |
|---|---|---|
| Table 1 | [Splits](../visualization/data/splits.csv) · [Benchmark](../visualization/data/benchmark.csv) | Split counts, annotation durations, class counts and FAR exposure by view |
| Table 2 | [Detection](../visualization/data/detection.csv) · [FAR counts](../visualization/data/false_alarms.csv) · [Class metrics](../visualization/data/class_metrics.csv) | Three-seed means for 17 configurations per view, plus SAR-DVNet class AP, between-seed variation and false-alarm counts by seed |
| Fig. 4 | [Sweep means](../visualization/data/figure4_means.csv) | Five detectors and 76 thresholds for each of two views |
| Section 5.3 | [Common FAR](../visualization/data/common_far.csv) · [Interpolated recall](../visualization/data/interpolated_recall.csv) | Recall at 6 events/h for three aerial detectors and two surface detectors, with per-seed estimates for aerial SAR-DVNet |
| Table 3 | [Component ablations](../visualization/data/components.csv) | Eight combinations, means, SDs, added latency, size and localization RMSE |
| Table 4 | [Conditions](../visualization/data/conditions.csv) · [Reference](../visualization/data/condition_reference.csv) | Panel A reports recall, detection gaps, sample counts and observation time for four overlapping conditions. Panel B includes false-alarm rates for three external sets and calibration results where available. |
| Table 5 | [Calibration](../visualization/data/calibration.csv) · [Filter](../visualization/data/filter.csv) | Five estimators, ellipse area quartiles, matched sample sizes and three inflation models |
| Fig. 5 | [Coverage](../visualization/data/figure5_coverage.csv) · [Correlation](../visualization/data/figure5_correlation.csv) · [Text values](../visualization/data/acf.csv) | Seven nominal levels, ten lags with intervals and the three lags highlighted in Section 5.6 |
| Table 6 and Section 6.2 | [Rescue outcomes](../visualization/data/rescue.csv) · [Paired counts](../visualization/data/sea_comparison.csv) | Four configurations per setting and the sea-trial comparison of SAR-DVNet with baseline |
| Table 7 | [Ablation](../visualization/data/ablation.csv) · [Replays](../visualization/data/replays.csv) | Four ablation settings, two RTMDet-Tiny comparisons and eight link replays. Failures comprise missed locks and approach timeouts. Unrecovered misguidance is a subset of the timeouts |
| Table 8 | [Natural link](../visualization/data/natural_link.csv) · [HIL](../visualization/data/hil.csv) · [Communication settings](../configs/simulation/communication.json) | Six combinations of link and rate. Replay percentage is undefined when no packet was eligible |

## What can be checked directly

Run `python verify.py` from the repository root. It uses the supplied counts and reported summary values.

| Quantity | Calculation | Result |
|---|---|---:|
| Aerial FAR | Mean of 17, 19 and 18 events divided by 5 h | 3.60 events/h |
| Surface FAR | Mean of 24, 23 and 25 events divided by 5 h | 4.80 events/h |
| Correlation time | −40 ms / ln(0.41) | 44.9 ms |
| Success gain over RTMDet-Tiny, fixed covariance | (1,042 − 959) / 1,200 | 6.92 pp |
| Success gain over RTMDet-Tiny, detector-specific calibration | (1,136 − 1,067) / 1,200 | 5.75 pp |
| Simulation timeout reduction | (137 − 45) / 137 | 67.2% |
| Manikin-trial success gain | (22 − 16) / 24 | 25.0 pp |
| Paired 95% interval | Newcombe method 10, paired cell counts 16, 6, 0 and 2 | 5.0–44.3 pp |
| Exact paired test | All six discordant blocks favor SAR-DVNet | *p* = 0.03125 |
| Mean stable-lock time saved at sea | 112.6 − 68.3 s | 44.3 s |
| Datagram throughput | 88 bytes × 8 × 25 Hz | 17.60 kbps |

## Reported intervals and limits of aggregate checks

The [paired analysis](../experiments/sea_trials/paired.py) uses 16 joint successes, six successes for SAR-DVNet alone, zero for baseline alone and two joint failures. It combines Wilson limits and the continuity-adjusted correlation of the paired outcomes using [Newcombe’s method 10 for paired data](https://pubmed.ncbi.nlm.nih.gov/9839354/). The result is 5.0163–44.2511 percentage points before rounding to the reported precision. The outcome plot shows individual Wilson intervals for the four configurations.

Table 5 uses 1,436 common image-plane matches and 1,412 common sea-surface matches. Areas are in px² and m², respectively. Energy scores use pixels and meters. The filter comparison uses 36,240 observations across ten held-out trajectories. The [plot inputs](../visualization/README.md) supply the observed coverage rates and reported bands. Refitting the calibration or bootstrapping the bands requires the matched observations.

Table 6 and the first six rows of Table 7 report vector error for tasks that entered the 15 m circle and radial error for the remaining tasks. The latter group includes one SAR-DVNet manikin trial with a radial error of 46.8 m, so its quartiles are blank. The eight replay rows report each median error with its first and third quartiles.

In Table 7, each missed lock contributes 600 s to the mean time to first stable aerial lock (TTFF). The bracketed means use the 1,118 scenarios in which all four ablation configurations detected the target. Both RTMDet-Tiny means use all 1,200 scenarios. With detector-specific calibration, SAR-DVNet recorded 25 fewer missed locks (44 to 19) and 44 fewer approach timeouts (89 to 45) than RTMDet-Tiny.

Mission means and medians come from Table 6. The 44.3 s difference uses the two reported means. Paired time intervals and trajectory-level tests require aligned observations. The [paired bootstrap](../experiments/sea_trials/paired.py) is available for authorized inputs.
