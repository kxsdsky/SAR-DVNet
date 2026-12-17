# From detection to rendezvous

The reference code implements individual steps of the detection and guidance pipeline. The configurations record the study settings. The examples use synthetic inputs, and the sections below identify the observations needed to recompute each result.

## Perception · Sections 3 and 5.2

The [training specification](../configs/training/protocol.json) records the view order, seeds, optimizer schedule, augmentation settings, widths, assignment exponents and loss weights. The paper describes 300 epochs per stage with PyTorch 2.5. The component tests run independently of that training schedule.

| Module | Input and output | Implementation convention |
|---|---|---|
| [EGSA](../models/egsa.py), Eq. 3 | BCHW feature map, unchanged shape | 3 × 3 local convolution, 4 × 4 stride-4 depthwise key/value projections and a ReLU feed-forward block |
| [LPRMAlignUp](../models/lprm_align_up.py), Eqs. 4–7 | Lower-resolution source and output-grid guidance | Shared relation predictor, reflected neighborhoods, row-major offsets, half-pixel alignment at ratios 2 and 1 |
| [LQE](../models/lqe.py), Eqs. 8–11 | Class logits and four sets of 16 edge logits | Separate instance per stride, left/top/right/bottom order, descending top four and their mean. The forward call returns logits. Apply sigmoid before score thresholding |
| [Losses](../models/losses.py), Eqs. 12–13 | Preassigned locations and reduced scalar losses | The matched IoU target is detached. The classification gradient remains connected to the selected probabilities. Supply the assignment, CIoU term and reduction |

With the default widths, this reference EGSA has 1,518,592 trainable parameters. The local kernel and feed-forward activation are reference choices. Tables 2 and 3 report sizes of the study models. A parameter count for one module cannot determine the storage difference between two deployed networks.

The decoder promotes FP16 and BF16 inputs to FP32 for the boundary moments, inverse scaling and covariance propagation. A uniform 16-bin distribution at stride 32 with a 1/3 content scale gives 97,920 px² per axis. QFL computes low-precision inputs in FP32 and detaches the matched IoU target.

The zero-initialized final LQE layer leaves scores unchanged at initialization. The gradient test also exercises a nonzero final layer. The tensor demo connects components for a shape check. It supplies synthetic head logits separately.

The complete backbone, assignment implementation, augmentation schedule, trained states and deployment engines would be needed for end-to-end retraining and latency measurements. The configuration files describe reported settings. They are independent of any particular training launcher.

## Detection · Sections 5.1–5.5

- **Inputs.** Give each frame a unique key across clips and each person a trajectory key that persists through temporary occlusions. Exclude ignore regions before computing metrics. Use a common coordinate system for detections and ground truth.
- **Frame-level AP.** Apply class-wise nonmaximum suppression (NMS) at IoU 0.60. Compute AP from the ranked detections before applying the deployment score threshold. AP50 and AP75 use box IoU thresholds of 0.50 and 0.75. AP50:95 averages AP at ten thresholds from 0.50 to 0.95 in steps of 0.05. The [evaluator](../evaluation/detection_metrics.py) uses a 101-point precision envelope and gives Person, Craft and Vessel equal weight in mAP.
- **Person recall.** Retain post-NMS Person detections outside ignore regions at or above the selected score threshold. Match detections one-to-one within each frame in descending score order. For each detection, select the unmatched Person ground-truth box with the highest IoU and accept the match if IoU ≥ 0.50. Divide the number of matched ground-truth boxes by the number of valid Person boxes in each trajectory, then average these fractions with equal weight.
- **False-alarm rate (FAR).** Exclude annotated targets and ignore regions. Pass one list of unmatched Person detections per frame, including empty lists, to the [event counter](../evaluation/false_alarm_rate.py). Reset it at each stream boundary. Link detections across frames if IoU ≥ 0.30 or if the center distance is at most half the larger box diagonal. The reference code resolves competing links by decreasing IoU. Three consecutive frames above threshold start an event. Five consecutive frames below threshold or without a detection end it. A score equal to the threshold breaks both counts and preserves the event state.
- **Operating points.** For each detector and view, select the [score threshold](../configs/inference/operating_points.json) on validation data under a budget of 6.0 events/h. The Table 2 results and Fig. 4 markers use these fixed thresholds on the test set. The separate comparison at a common test FAR of 6.0 events/h interpolates recall within each seed before averaging across seeds. See the [plotting guide](../visualization/README.md) for the distinction between the mean curves and the interpolated results.

## Uncertainty · Sections 3.4, 4.1 and 5.6

1. Decode the box and center in input pixels. Undo the letterbox offsets and scales for the center and apply the camera undistortion mapping. The decoder propagates variance through the supplied inverse scales and local undistortion Jacobian.
2. For one view at a time, center prediction-minus-reference residuals and estimate nonnegative stride scales and a shared residual matrix. The [reference fitter](../evaluation/calibration.py) alternates scale updates with eigenvalue projection at 0.25 px². For evaluation with the reported fit, use the [fixed parameters](../configs/inference/calibration.json) in original undistorted coordinates. Apply any bias correction to the center once.
3. Use the exposure-time pose and undistorted center to intersect the visible-center plane. The [projection routine](../evaluation/localization_error.py) returns a waterline point and a horizontal Jacobian. Supply the full joint covariance, including the camera pose cross terms. The grazing-angle cutoff uses 10 degrees.
4. Evaluate each coordinate space on its own common pre-gate matches. NLL uses the bivariate Gaussian density. The reference energy score draws 1,000 Gaussian predictions per observation. It uses all 1,000 for the distance to the observation and 500 disjoint pairs for the second term. Section 5.6 specifies the sample count. The pairing convention belongs to this implementation. Coverage error averages the absolute gaps at seven nominal levels. See the [CSV example](../visualization/README.md).
5. [Temporal inflation](../evaluation/temporal_correlation.py) uses the validation correlation of 0.41 at 40 ms. The measured 0.4074 at that lag belongs to held-out trajectories. The reference ACF averages normalized vector correlations over trajectories.

## Cooperation · Sections 4.2 and 6

In the 1,200 paired simulations, both RTMDet-Tiny configurations ran frame by frame with the same weights and validation-selected thresholds as in Table 2 and Fig. 4 (0.36 aerial, 0.38 surface). One used the same fixed empirical covariance as SAR-DVNet. For the other, we fitted a ridge regression for each view on validation data. It predicted the log variances of center residuals from box scale and score. The minimum covariance eigenvalue was constrained to be at least 0.25 px². The [Table 7 results](../visualization/data/ablation.csv) report both configurations.

Vessel-camera confirmation requires a score at or above the detector’s surface threshold and a covariance trace below 4 px². For USV-only search, SAR-DVNet must meet these criteria for 3.0 consecutive seconds at a minimum score of 0.45 to acquire the target. UAV-assisted acquisition requires 3.0 s of consecutive associated observations with both 95% position ellipses bounded by a 5.0 m radius (Eq. 19).

[Offline replay](../experiments/closed_loop/filtering.py) accepts preassociated observations of one track. The saved prior starts a window of at most two seconds. Sort by exposure, evaluate the innovation and Joseph-form candidate update, check observation age and both ellipse sizes, and propagate to the requested time. Pass each report as `(exposure_s, arrival_s, decision_s, EN, covariance_EN)`. Both the age gate and the covariance projection use the elapsed time from exposure to decision. A report arriving after 1.49 s and processed after 1.55 s fails the 1.5 s age gate. Use the four-field form without `decision_s` only for immediate processing. Temporal inflation uses the previous accepted exposure within the window. Platform software supplies track association, timestamps, initialization and poses.

[Scoring](../experiments/closed_loop/scoring.py) accepts reviewed event times measured from mission start. A successful mission requires acquisition, entry into the 3 m stand-off circle, at least 3 s of confirmation and at least 8 s of subsequent holding by the deadline. A successful rendezvous is timed at confirmation completion. Unsuccessful tasks score 600 s even after early termination. Evaluate failed-task position at actual termination. USV-only acquisition has its own clock and no aerial TTFF.

Use the unit approach axis frozen at entry into the 15 m circle for vector error. Report radial error separately. Paired endpoint comparisons require both systems to enter this circle. The original analysis used 1,053 simulation pairs and 20 manikin-trial pairs.

The [communication metrics](../experiments/communication/metrics.py) use all 40 HIL pairs for success and common-lock pairs for trajectory RMSE. The [communication protocol](../configs/simulation/communication.json) separates measurements on the natural link, controlled HIL conditions and simulated replays. These functions support offline analysis. The package contains no live vessel interface.
