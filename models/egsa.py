"""Compressed P5 self-attention, Eq. (3). Input and output use BCHW."""
import torch
from torch import nn


class EGSA(nn.Module):
    """Use the P5 dimensions and stride-4 key/value sampling in Sections 3.2 and 5.2.

    This reference implementation uses a 3 x 3 local convolution, 4 x 4
    depthwise key/value kernels and ReLU in the feed-forward branch. Table 3
    reports sizes of the complete experimental models.
    """

    def __init__(self, channels=512, width=256, heads=8, ffn=512):
        super().__init__()
        if width % heads:
            raise ValueError("Attention width must divide evenly across heads")
        self.heads = heads
        self.split = nn.Conv2d(channels, 2 * width, 1)
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.query = nn.Conv2d(width, width, 1)
        self.key = nn.Conv2d(width, width, 4, stride=4, groups=width)
        self.value = nn.Conv2d(width, width, 4, stride=4, groups=width)
        self.merge = nn.Conv2d(width, width, 1)
        self.ffn = nn.Sequential(nn.Conv2d(width, ffn, 1), nn.ReLU(),
                                 nn.Conv2d(ffn, width, 1))
        self.out = nn.Conv2d(2 * width, channels, 1)

    def _heads(self, x):
        b, c, h, w = x.shape
        return x.reshape(b, self.heads, c // self.heads, h * w).transpose(-2, -1)

    def forward(self, x):
        if x.shape[-1] % 4 or x.shape[-2] % 4:
            raise ValueError("Use a spatial grid divisible by four, e.g. 20 by 20")
        a, b = self.split(x).chunk(2, dim=1)
        q, k, v = (self._heads(layer(b)) for layer in (self.query, self.key, self.value))
        scores = (q @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
        context = (scores.softmax(-1) @ v).transpose(-2, -1).reshape_as(b)
        t = b + self.merge(context)
        return self.out(torch.cat((self.local(a), t + self.ffn(t)), dim=1))
