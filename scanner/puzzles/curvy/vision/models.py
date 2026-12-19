"""The Curvy Copter Plus's two networks.

``MidpointLocator``  one picture in, the photographed face's four edge midpoints out. The square they make looks
                     the same every quarter turn, so there is nothing to tell them apart by: one heatmap shows all
                     four (a ResNet-18 with a small FPN, trained CenterNet-style with a focal loss on Gaussian
                     bumps), the four strongest peaks are the points, and they are put in picture order.

``PositionReader``   crops of a face photo's positions in, what each position shows out: one of the six colours,
                     empty (no sticker is in that plane there), or hidden (a sticker is there, but something stands
                     in front of it). One ResNet-18 trunk reads every crop; a small network looks at the whole face
                     and tells every crop what the light is like; a learned vector per face position tells the head
                     which position it is looking at (flat or tilted, which kind of sticker, its shape).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from scanner.vision.common import HeatmapNet, Normalise, resnet18

from .geometry import N_CLASSES


class MidpointLocator(HeatmapNet):
    """(B, 3, S, S) uint8 -> (B, 1, S/4, S/4) heatmap logits with a peak at each of the face's edge midpoints."""

    def __init__(self, pretrained: bool = True, width: int = 96) -> None:
        super().__init__(1, pretrained, width)
        nn.init.constant_(self.head[-1].bias, -4.0)        # start nearly empty (CenterNet's prior)

    @staticmethod
    def points(logits: torch.Tensor, k: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        """The k strongest peaks (B, k, 2) as fractions of the picture, refined to a fraction of a heatmap pixel by
        the centre of mass of the 5x5 around each, and their heights (B, k) in 0-1."""
        b, _, h, w = logits.shape
        heat = logits.float().sigmoid()[:, 0]
        peak = (heat == F.max_pool2d(heat[:, None], 3, 1, 1)[:, 0]) * heat
        # The k strongest peaks at least 3 heatmap pixels apart (two equal neighbouring pixels both pass the max-pool).
        cand_s, cand_i = peak.flatten(1).topk(min(4 * k, h * w), dim=1)
        cy, cx = (cand_i // w).float(), (cand_i % w).float()
        keep = torch.zeros_like(cand_s, dtype=torch.bool)
        for j in range(cand_s.shape[1]):
            near = ((cy[:, :j] - cy[:, j:j + 1]) ** 2 + (cx[:, :j] - cx[:, j:j + 1]) ** 2 < 9.0) & keep[:, :j]
            keep[:, j] = ~near.any(1) & (keep[:, :j].sum(1) < k)
        order = torch.argsort((~keep).float() * 2 - cand_s, dim=1, stable=True)[:, :k]
        score = cand_s.gather(1, order)
        idx = cand_i.gather(1, order)
        ys, xs = idx // w, idx % w
        r = 2
        pad = F.pad(heat, (r, r, r, r))
        dy = torch.arange(-r, r + 1, device=logits.device)
        win_y = (ys[..., None, None] + r + dy.view(1, 1, -1, 1)).clamp(0, h + 2 * r - 1)
        win_x = (xs[..., None, None] + r + dy.view(1, 1, 1, -1)).clamp(0, w + 2 * r - 1)
        bi = torch.arange(b, device=logits.device).view(b, 1, 1, 1)
        win = pad[bi, win_y, win_x]                                              # (B, k, 5, 5)
        win = win * (win >= 0.25 * win.amax((2, 3), keepdim=True))
        m = win.sum((2, 3)).clamp_min(1e-8)
        ox = (win * dy.view(1, 1, 1, -1)).sum((2, 3)) / m
        oy = (win * dy.view(1, 1, -1, 1)).sum((2, 3)) / m
        x = (xs.float() + 0.5 + ox) / w
        y = (ys.float() + 0.5 + oy) / h
        return torch.stack([x, y], -1), score


def heat_targets(points: torch.Tensor, h: int, w: int, sigma: float = 1.6) -> torch.Tensor:
    """(B, K, 2) points in 0-1 -> (B, h, w) the largest of their Gaussian bumps (peak 1)."""
    b, k = points.shape[:2]
    xs = torch.arange(w, device=points.device, dtype=torch.float32) + 0.5
    ys = torch.arange(h, device=points.device, dtype=torch.float32) + 0.5
    tx, ty = points[..., 0] * w, points[..., 1] * h
    g = torch.exp(-((xs.view(1, 1, 1, w) - tx.view(b, k, 1, 1)) ** 2 + (ys.view(1, 1, h, 1) - ty.view(b, k, 1, 1)) ** 2) / (2 * sigma ** 2))
    return g.amax(1)


def locator_loss(logits: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CenterNet's focal loss against the Gaussian bumps, per point. Returns (loss, mean point error in 0-1)."""
    b, _, h, w = logits.shape
    target = heat_targets(points, h, w)
    x = logits.float()[:, 0]
    p = x.sigmoid().clamp(1e-4, 1 - 1e-4)
    # The pixel each point falls in is its positive; the bump around it softens the negatives near it.
    xs = (points[..., 0] * w).long().clamp(0, w - 1)
    ys = (points[..., 1] * h).long().clamp(0, h - 1)
    pos = torch.zeros_like(target, dtype=torch.bool)
    pos[torch.arange(b, device=x.device)[:, None], ys, xs] = True
    pos_loss = -(torch.log(p) * (1 - p) ** 2)[pos].sum()
    neg_loss = -(torch.log(1 - p) * p ** 2 * (1 - target) ** 4)[~pos].sum()
    loss = (pos_loss + neg_loss) / max(1, int(pos.sum()))
    with torch.no_grad():
        pred, _ = MidpointLocator.points(logits)
        d = (pred[:, :, None, :] - points[:, None, :, :]).norm(dim=-1)        # (B, 4 pred, 4 true)
        err = d.min(1).values.mean()
    return loss, err


class _Context(nn.Module):
    def __init__(self, out: int) -> None:
        super().__init__()
        chans = (3, 24, 48, 96, 128)
        self.net = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(chans[i], chans[i + 1], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True))
            for i in range(4)
        ])
        self.fc = nn.Linear(128, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x).mean((2, 3)))


class PositionReader(nn.Module):
    def __init__(self, positions: int = 160, pretrained: bool = True, context: int = 64, embed: int = 32, hidden: int = 384,
                 dropout: float = 0.1, squeeze: int = 64) -> None:
        super().__init__()
        r = resnet18(pretrained)
        self.positions = positions
        self.norm = Normalise()
        # No max-pool: the crops are small, and the cut lines that tell one plane from another are thin.
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.layer1, r.layer2, r.layer3, r.layer4)   # 1/16
        self.squeeze = nn.Sequential(nn.Conv2d(512, squeeze, 1, bias=False), nn.BatchNorm2d(squeeze), nn.ReLU(inplace=True))
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.context = _Context(context)
        self.position = nn.Embedding(positions, embed)
        feat = squeeze * 16 + context + embed
        self.head = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(hidden, N_CLASSES))
        #: Divides the logits before the softmax; fitted on held-out data after training.
        self.register_buffer("temperature", torch.ones(1))

    def forward(self, crops: torch.Tensor, context: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
        """crops (B, k, 3, S, S) uint8, context (B, 3, C, C) uint8, which (B, k) face positions -> logits (B, k, 8)."""
        b, n = crops.shape[:2]
        x = self.norm(crops.flatten(0, 1))
        f = self.pool(self.squeeze(self.trunk(x))).flatten(1).view(b, n, -1)
        ctx = self.context(self.norm(context)).unsqueeze(1).expand(b, n, -1)
        return self.head(torch.cat([f, ctx, self.position(which)], -1))

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return (logits.float() / self.temperature).softmax(-1)


def reader_loss(logits: torch.Tensor, labels: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), label_smoothing=smoothing)


@torch.no_grad()
def reader_hits(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per kind of answer, (k,) booleans: was it read right? And per photo, every position right."""
    pred = logits.argmax(-1)
    ok = pred == labels
    return {
        "colour": ok[labels < 6],
        "empty": ok[labels == 6],
        "hidden": ok[labels == 7],
        "shape": ((pred == 6) == (labels == 6)).flatten(),       # sticker or not, whatever the colour
        "photo": ok.all(1),
    }
