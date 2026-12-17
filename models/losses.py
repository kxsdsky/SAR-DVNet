"""Loss primitives for preassigned locations, Eqs. (12) and (13)."""
import torch
from torch.nn import functional as F


def quality_focal(logits, labels, iou):
    """Use -1 for background. Supply one class index and matched IoU per location.

    The loss uses at least FP32 for its logits and targets. The detached IoU
    leaves the gradient through the LQE correction intact (Eq. 13).
    """
    if logits.shape[:-1] != labels.shape or iou.shape != labels.shape:
        raise ValueError("Expected one class index and one IoU per location")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    target = torch.zeros_like(logits)
    positive = labels >= 0
    if positive.any():
        classes = F.one_hot(labels[positive].long(), logits.shape[-1])
        target[positive] = classes * iou[positive].detach().to(logits).unsqueeze(-1)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce * (target - logits.sigmoid()).square()).sum(-1)


def distribution_focal(logits, distances):
    """Per-edge adjacent-bin loss in stride units for positive locations."""
    if logits.shape[-1] != 16 or logits.shape[:-1] != distances.shape:
        raise ValueError("Expected 16 logits per target distance")
    if not torch.all((distances >= 0) & (distances <= 15)):
        raise ValueError("Target distances must be in [0, 15]")
    left = distances.floor().long()
    right = (left + 1).clamp_max(15)
    fraction = distances - left
    nll = -logits.log_softmax(-1)
    return ((1 - fraction) * nll.gather(-1, left.unsqueeze(-1)).squeeze(-1)
            + fraction * nll.gather(-1, right.unsqueeze(-1)).squeeze(-1))


def objective(qfl, ciou_loss, dfl):
    """Combine already reduced scalar losses. Assignment and reduction are caller inputs."""
    return qfl + 2 * ciou_loss + 0.25 * dfl
