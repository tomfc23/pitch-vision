import torch
import torch.nn.functional as F
from torch import nn


def heatmap_target(height, width, centres):
    out_h, out_w = height // 4, width // 4
    if out_h < 1 or out_w < 1:
        raise ValueError("height and width must be at least 4")
    target = torch.zeros((1, out_h, out_w), dtype=torch.float32)
    if not centres:
        return target

    ys = torch.arange(out_h, dtype=torch.float32)[:, None]
    xs = torch.arange(out_w, dtype=torch.float32)[None, :]
    for x, y in centres:
        cx = float(x) * out_w / width
        cy = float(y) * out_h / height
        gaussian = torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / 2.0)
        target[0] = torch.maximum(target[0], gaussian)
    return target / target.max()


def heatmap_loss(logits, target):
    target = target.expand_as(logits).to(device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    alpha_t = 0.25 * target + 0.75 * (1 - target)
    return (alpha_t * (1 - p_t).pow(2) * bce).mean()


class BallHeatmap(nn.Module):
    def __init__(self, in_channels=9):
        if in_channels not in (3, 9):
            raise ValueError("in_channels must be 3 (single frame) or 9 (three frames)")
        super().__init__()
        self.in_channels = in_channels

        def block(in_ch, out_ch, stride=1):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.stem = block(in_channels, 16, 2)
        self.down1 = block(16, 32, 2)
        self.down2 = block(32, 48, 2)
        self.down3 = block(48, 64, 2)
        self.up3 = nn.Conv2d(64, 32, 3, padding=1)
        self.fuse3 = block(32 + 48, 32)
        self.up2 = nn.Conv2d(32, 24, 3, padding=1)
        self.fuse2 = block(24 + 32, 24)
        self.head = nn.Conv2d(24, 1, 1)
        # A ball covers only a few cells; start with low background confidence.
        nn.init.constant_(self.head.bias, -3)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected B,{self.in_channels},H,W input")
        height, width = x.shape[-2:]
        if height < 4 or width < 4:
            raise ValueError("height and width must be at least 4")

        high = self.stem(x)  # H/2
        mid = self.down1(high)  # H/4
        low = self.down2(mid)  # H/8
        bottleneck = self.down3(low)  # H/16

        u = F.interpolate(self.up3(bottleneck), size=low.shape[-2:], mode="bilinear", align_corners=False)
        u = self.fuse3(torch.cat([u, low], dim=1))
        u = F.interpolate(self.up2(u), size=mid.shape[-2:], mode="bilinear", align_corners=False)
        u = self.fuse2(torch.cat([u, mid], dim=1))
        return self.head(u)[:, :, :height // 4, :width // 4]
