<div align="center">

# 🛟 SAR-DVNet

**Quality-aware edge perception for cooperative maritime search and rescue**

🚁 Aerial search &nbsp; · &nbsp; 📡 Uncertainty propagation &nbsp; · &nbsp; 🚤 Vessel confirmation

[<kbd>🐍 Python 3.10+</kbd>](requirements.txt) &nbsp; [<kbd>🔥 PyTorch 2.5</kbd>](configs/training/protocol.json) &nbsp; [<kbd>⚡ TensorRT FP16</kbd>](configs/deployment/edge.json)

[Quick start](#quick-start) &nbsp; | &nbsp; [Reported results](#reported-results) &nbsp; | &nbsp; [Methods](docs/methods.md) &nbsp; | &nbsp; [Data access](#data-and-model-access)

</div>

SAR-DVNet predicts a probability distribution for each side of a bounding box. In one forward pass, it uses all four distributions to rank detections and estimate position uncertainty. The unmanned aerial vehicle (UAV) sends timestamped target positions and calibrated covariances to the unmanned surface vehicle (USV) at **17.60 kbps**. The USV uses the covariance to weight each accepted observation as it approaches the target.

Across **24 paired sea-trial blocks** with a rescue manikin, SAR-DVNet increased rendezvous success from **66.7% (16/24)** with baseline cooperation to **91.7% (22/24)**. Mean time to stable aerial lock fell by **44.3 s**, with missed locks scored at 600 s for both systems.

> [!NOTE]
> This release includes newly written reference implementations, numerical summaries from the manuscript and synthetic examples. It excludes the original training pipeline, trained checkpoints, field recordings and individual mission records.

<a name="quick-start"></a>

## 🚀 Quick start

Use a fresh environment with Python 3.10 or later. Run the following commands from the repository root.

~~~sh
python -m pip install -r requirements.txt
python verify.py
python -m unittest discover -s tests
~~~

For a quick check, install NumPy and run `python verify.py`. The script uses local CSV and JSON files to verify false-alarm rates, the reduction in approach timeouts and communication rates. It recomputes the paired gain in rendezvous success, its 95% confidence interval and the exact McNemar *p*-value. It also checks the curves in **Figs. 4 and 5** against the manuscript tables.

| Try it | Command | What to expect |
|---|---|---|
| 🧠 Model components | `python -m examples.model_demo` | CPU forward and backward passes on synthetic tensors |
| 📊 Evaluation metrics | `python -m examples.numerical_demo` | Detection, uncertainty, deadline scoring and a safety stop |
| 🗂️ Dataset split | `python -m datasets.split_dataset examples/synthetic_samples/clips.csv outputs/split.csv` | A CSV file with clips assigned to splits by group |
| 📈 Result plots | `python -m visualization.source.plots` | Recall and calibration curves for Figs. 4 and 5, plus summary charts |
| 📐 Concept diagrams | `python -m visualization.source.concepts` | Four schematics illustrating selected aspects of Figs. 1–3 and 6 |

The examples run without credentials, field recordings or pretrained weights. Generated files go to `outputs/`. The [plotting guide](visualization/README.md) maps each output to the manuscript and explains rounding, local inputs and the optional synthetic timeline.

<details>
<summary>🔬 Test environment and scope</summary>

We tested the reference code on CPU with Python 3.12.15, NumPy 2.3.5, PyTorch 2.10.0 and Matplotlib 3.11.2. The [training protocol](configs/training/protocol.json) records the PyTorch 2.5 environment used in the study. The [deployment configuration](configs/deployment/edge.json) describes TensorRT inference at FP16 precision.

The tests cover numerical precision, split integrity, tracking, timing and the reported aggregates. Device latency, model size and detector accuracy come from the original experiments.

</details>

<a name="reported-results"></a>

## 📊 Reported results

### 🎯 Detection across two views

| View | mAP50 | mAP50:95 | Person AP50 | Person recall | False alarms/h |
|---|---:|---:|---:|---:|---:|
| 🚁 Aerial | 82.1% | 48.0% | 79.4% | 75.2% | 3.60 |
| 🚤 Surface | 80.8% | 50.5% | 70.5% | 64.1% | 4.80 |

Table 2 reports three-seed means. We measured AP and Person recall on the primary test splits and counted false alarms over five hours of continuous video per view. For recall, we matched Person detections one-to-one at IoU ≥ 0.50 and weighted trajectories equally. Under a validation budget of 6.0 events/h, we selected SAR-DVNet score thresholds of 0.42 for aerial images and 0.45 for surface images.

[All 17 configurations](visualization/data/detection.csv) · [False alarms by seed](visualization/data/false_alarms.csv) · [Fig. 4 curves](visualization/data/figure4_means.csv)

### 🤝 Cooperative rendezvous

| Setting | Baseline | SAR-DVNet | Success gain | Mean time to stable aerial lock |
|---|---:|---:|---:|---:|
| Paired simulations | 866/1,200 | **1,136/1,200** | **+22.5 pp** | 85.4 → 52.1 s |
| Paired manikin sea trials | 16/24 | **22/24** | **+25.0 pp** | 112.6 → 68.3 s |

The baseline used an ablated detector with fixed covariance. Each sea-trial block included four configurations, yielding 96 sorties and 24 paired comparisons between SAR-DVNet and the baseline.

The paired gain at sea was **25.0 percentage points** (95% CI, 5.0–44.3 pp). All six discordant blocks favored SAR-DVNet (two-sided exact McNemar test, *p* = 0.03125).

[All four configurations](visualization/data/rescue.csv) · [Paired analysis](experiments/sea_trials/paired.py)

### Detector comparison in simulation

In the [Table 7 comparison](visualization/data/ablation.csv), RTMDet-Tiny ran frame by frame at the same [operating points](configs/inference/operating_points.json) as in Table 2 and Fig. 4 (0.36 aerial, 0.38 surface). With detector-specific calibration, SAR-DVNet completed **69 more rendezvous** across 1,200 paired scenarios (1,136 vs. 1,067, a gain of 5.75 percentage points). The difference comprised 25 fewer missed locks and 44 fewer post-lock approach timeouts.

## 📂 Explore the repository

| Area | Entry points |
|---|---|
| 🧠 Network components | [EGSA](models/egsa.py) · [LPRMAlignUp](models/lprm_align_up.py) · [LQE and decoding](models/lqe.py) · [Losses](models/losses.py) |
| ⚙️ Study design | [Dataset and split rules](datasets/README.md) · [Training](configs/training/protocol.json) · [Operating points](configs/inference/operating_points.json) · [Edge deployment](configs/deployment/edge.json) |
| 🎯 Detection and uncertainty | [AP and recall](evaluation/detection_metrics.py) · [False alarms](evaluation/false_alarm_rate.py) · [Calibration](evaluation/calibration.py) · [Projection](evaluation/localization_error.py) |
| 📡 Cooperative search | [Offline filtering](experiments/closed_loop/filtering.py) · [Mission scoring](experiments/closed_loop/scoring.py) · [Link metrics](experiments/communication/metrics.py) |
| ✅ Results and verification | [Tables and figures](docs/results.md) · [Methods](docs/methods.md) · [Plotting](visualization/README.md) · [Tests](tests/) |

<a name="data-and-model-access"></a>

## 🔐 Data and model access

Field recordings may identify participants and reveal vessel operations. This release includes numerical summaries, curve coordinates and synthetic examples. Access to recordings, annotations, original split identifiers, operational logs and trained checkpoints depends on privacy safeguards, confidentiality requirements and project approval.

To request access, contact Dailin Zhang, the corresponding author, using the details in the manuscript. Please specify the materials you need, your research purpose and the safeguards you can provide. Each request undergoes individual review. Any further release requires authorization. Please keep sensitive information out of public issues.

[Dataset scope](datasets/README.md) · [Checkpoint information](weights/README.md) · [Terms of use](LICENSE)

## 📖 Manuscript

Yuchen Xie, Hanyue Du, Dinghao Luo, Aodi Bie and Dailin Zhang.

*Quality-Aware Edge Perception and Uncertainty Propagation for Cooperative UAV–USV Maritime Search and Rescue.*
