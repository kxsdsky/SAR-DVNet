"""One LQE per scale. Edge order is left, top, right, bottom."""
import torch
from torch import nn


def distribution(logits):
    if logits.shape[-2:] != (4, 16):
        raise ValueError("Use logits with trailing dimensions (4, 16)")
    return logits.softmax(-1)


class LQE(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(20, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, class_logits, edge_logits):
        """Return corrected logits for a stable classification loss. Apply sigmoid for scores."""
        if class_logits.shape[:-1] != edge_logits.shape[:-2]:
            raise ValueError("Each location needs one set of class and edge logits")
        top = distribution(edge_logits).topk(4, dim=-1, sorted=True).values
        summary = torch.cat((top, top.mean(-1, keepdim=True)), -1).flatten(-2)
        return class_logits + self.mlp(summary.to(dtype=self.mlp[0].weight.dtype))


def decode(edge_logits, anchors, stride, scale_xy=(1., 1.), jacobian=None):
    """Return input-pixel boxes, input centers and raw undistorted-pixel covariance.

    anchors[..., 2] are reference points in input pixels. scale_xy is the original
    to input content scale. Supply the local undistortion Jacobian if applicable.
    Half-precision predictions are decoded in FP32. The inverse scale in Eq. (11)
    can put a valid pixel variance above the FP16 maximum at stride 32.
    """
    if stride <= 0 or len(scale_xy) != 2 or min(scale_xy) <= 0:
        raise ValueError("Supply a positive stride and two positive content scales")
    # Keep both Jacobian products in the working precision even under autocast.
    with torch.autocast(device_type=edge_logits.device.type, enabled=False):
        if edge_logits.dtype in (torch.float16, torch.bfloat16):
            edge_logits = edge_logits.float()
        p = distribution(edge_logits)
        bins = torch.arange(16, device=p.device, dtype=p.dtype)
        mean = (p * bins).sum(-1)
        variance = (p * (bins - mean.unsqueeze(-1)).square()).sum(-1)
        lo = anchors - stride * mean[..., :2]
        hi = anchors + stride * mean[..., 2:]
        center_var = (stride / 2) ** 2 * (variance[..., :2] + variance[..., 2:])
        scale = torch.as_tensor(scale_xy, dtype=p.dtype, device=p.device)
        raw = torch.diag_embed(center_var / scale.square())
        if jacobian is not None:
            j = torch.as_tensor(jacobian, dtype=p.dtype, device=p.device)
            raw = j @ raw @ j.transpose(-2, -1)
    return torch.cat((lo, hi), -1), (lo + hi) / 2, raw
