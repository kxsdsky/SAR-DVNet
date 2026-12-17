# Model weights

SAR-DVNet uses a common architecture with separate parameters for aerial search and surface confirmation. Each seed trains the aerial model first. Its weights initialize the surface fine-tuning stage. The pooled-view control uses matched training budgets.

| Table 2 configuration | Aerial size (MB) | Surface size (MB) |
|---|---:|---:|
| Shared | 4.97 | 4.97 |
| View-specific | 4.97 | 4.95 |

These values describe the models evaluated in the study. The release contains no trained checkpoints, exported engines or checkpoint hashes. The [component example](../examples/model_demo.py) initializes temporary tensors in memory. The [calibration parameters](../configs/inference/calibration.json) operate on covariance estimates and do not encode model weights.

For inquiries about a particular checkpoint, contact the corresponding author with the view, seed, intended use and requested format. Availability depends on the applicable approvals.
