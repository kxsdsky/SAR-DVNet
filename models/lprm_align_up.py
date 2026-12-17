"""Local reassembly with a direct guidance path, Eqs. (4)–(7)."""
import torch
from torch import nn
from torch.nn import functional as F


def reassemble(source, logits, ratio):
    """Apply nine softmax weights per output site to reflected source neighborhoods."""
    b, c, h, w = source.shape
    if ratio not in (1, 2) or logits.shape != (b, 9, h * ratio, w * ratio):
        raise ValueError("Expected nine logits per site at 1x or 2x resolution")
    # Integer ratios give floor((u + 0.5) / ratio) by repeating each source index.
    patches = F.unfold(F.pad(source, (1, 1, 1, 1), mode="reflect"), 3)
    patches = patches.reshape(b, c, 9, h, w)
    alpha = logits.softmax(1).reshape(b, 9, h, ratio, w, ratio)
    return torch.einsum("bcjhw,bjhuwv->bchuwv", patches, alpha).reshape(
        b, c, h * ratio, w * ratio
    )


class LPRMAlignUp(nn.Module):
    def __init__(self, source_channels=128, guide_channels=128, out_channels=128,
                 hidden=64, ratio=2):
        super().__init__()
        self.ratio = ratio
        self.pl = nn.Conv2d(source_channels, hidden, 1)
        self.pg = nn.Conv2d(guide_channels, hidden, 1)
        self.relation = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, padding_mode="reflect"),
            nn.Conv2d(hidden, 9, 1)
        )
        self.po = nn.Conv2d(source_channels, out_channels, 1)
        self.skip = nn.Conv2d(guide_channels, out_channels, 1)

    def forward(self, source, guide):
        if guide.shape[-2:] != tuple(d * self.ratio for d in source.shape[-2:]):
            raise ValueError("Guidance must be on the output grid")
        low = self.relation(self.pl(source))
        # grid_sample with reflection implements half-pixel bilinear alignment.
        if self.ratio != 1:
            identity = torch.eye(2, 3, device=low.device, dtype=low.dtype)
            grid = F.affine_grid(identity.expand(low.size(0), -1, -1),
                                 guide.shape, align_corners=False)
            low = F.grid_sample(low, grid, mode="bilinear", padding_mode="reflection",
                                align_corners=False)
        logits = low + self.relation(self.pg(guide))
        return self.po(reassemble(source, logits, self.ratio)) + self.skip(guide)
