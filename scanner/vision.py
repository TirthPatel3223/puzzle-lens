"""Vision shared by every puzzle: photo -> locator (the face's keypoints) -> crops cut on the face -> reader ->
probabilities -> the puzzle's decoder. The networks are trained on synthetic renders only (in Cube_Scanner's
history); here they are only loaded and run."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision
except Exception:          # torchvision's compiled part may be blocked or missing: the plain ResNet below has the same weights
    torchvision = None

from scanner.common import checkpoints_dir

LOCATOR_INPUT = 320
N_CLASSES = 8                    # what a position shows: colours 0-5, 6 empty, 7 hidden (something stands in front)
EMPTY, HIDDEN = 6, 7


# ------------------------------------------------------------------------------------------ networks

class _Block(nn.Module):
    """torchvision's BasicBlock, with the same parameter names."""

    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                           if stride != 1 or cin != cout else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idt = x if self.downsample is None else self.downsample(x)
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))) + idt)


class PlainResNet18(nn.Module):
    """ResNet-18 in plain PyTorch, parameter for parameter torchvision's: used where torchvision cannot be imported."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        layers, cin = [], 64
        for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers.append(nn.Sequential(_Block(cin, cout, stride), _Block(cout, cout, 1)))
            cin = cout
        self.layer1, self.layer2, self.layer3, self.layer4 = layers


def resnet18() -> nn.Module:
    return torchvision.models.resnet18(weights=None) if torchvision is not None else PlainResNet18()


class Normalise(nn.Module):
    """uint8 RGB in, ImageNet-normalised float out."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1) * 255.0, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mean) / self.std


class HeatmapNet(nn.Module):
    """(B, 3, S, S) uint8 -> (B, maps, S/4, S/4) heatmap logits: ResNet-18 with a top-down FPN."""

    def __init__(self, maps: int, width: int = 96) -> None:
        super().__init__()
        r = resnet18()
        self.norm = Normalise()
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
                                                   nn.ReLU(inplace=True)) for _ in range(3)])
        self.head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
                                  nn.Conv2d(width, maps, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.stem(self.norm(image))
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        y = self.lateral[3](feats[3])
        for i in (2, 1, 0):
            y = self.smooth[i](self.lateral[i](feats[i]) + F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False))
        return self.head(y)


def soft_argmax(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per map its centre of mass (B, K, 2) as fractions of the picture, and the mass within ~2 pixels of it (B, K)."""
    b, k, h, w = logits.shape
    p = logits.float().flatten(2).softmax(-1).view(b, k, h, w)
    xs = (torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5) / w
    ys = (torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5) / h
    x = (p.sum(2) * xs).sum(-1)
    y = (p.sum(3) * ys).sum(-1)
    d2 = (xs.view(1, 1, 1, w) - x.view(b, k, 1, 1)) ** 2 + (ys.view(1, 1, h, 1) - y.view(b, k, 1, 1)) ** 2
    return torch.stack([x, y], -1), (p * (d2 < (2.5 / w) ** 2)).sum((2, 3))


class Context(nn.Module):
    """A small network that looks at the whole face and tells every crop what the light is like."""

    def __init__(self, out: int) -> None:
        super().__init__()
        chans = (3, 24, 48, 96, 128)
        self.net = nn.Sequential(*[nn.Sequential(nn.Conv2d(chans[i], chans[i + 1], 3, stride=2, padding=1, bias=False),
                                                 nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True)) for i in range(4)])
        self.fc = nn.Linear(128, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x).mean((2, 3)))


class PositionReader(nn.Module):
    """Crops of a face's positions (B, n, 3, S, S) and the face (B, 3, C, C) -> (B, n, 8) logits. One ResNet-18 trunk
    reads every crop; a learned vector per face position tells the head which position it is looking at."""

    def __init__(self, positions: int, context: int = 64, embed: int = 32, hidden: int = 384, squeeze: int = 64, classes: int = N_CLASSES) -> None:
        super().__init__()
        r = resnet18()
        self.norm = Normalise()
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.layer1, r.layer2, r.layer3, r.layer4)
        self.squeeze = nn.Sequential(nn.Conv2d(512, squeeze, 1, bias=False), nn.BatchNorm2d(squeeze), nn.ReLU(inplace=True))
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.context = Context(context)
        self.position = nn.Embedding(positions, embed)
        self.head = nn.Sequential(nn.Linear(squeeze * 16 + context + embed, hidden), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                  nn.Linear(hidden, classes))
        self.register_buffer("temperature", torch.ones(1))

    def forward(self, crops: torch.Tensor, context: torch.Tensor, which: torch.Tensor | None = None) -> torch.Tensor:
        b, n = crops.shape[:2]
        f = self.pool(self.squeeze(self.trunk(self.norm(crops.flatten(0, 1))))).flatten(1).view(b, n, -1)
        ctx = self.context(self.norm(context)).unsqueeze(1).expand(b, n, -1)
        pos = self.position.weight[:n].unsqueeze(0).expand(b, n, -1) if which is None else self.position(which)
        return self.head(torch.cat([f, ctx, pos], -1))

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return (logits.float() / self.temperature).softmax(-1)


# ------------------------------------------------------------------------------------------ photos

def letterbox(image: np.ndarray, size: int = LOCATOR_INPUT) -> tuple[np.ndarray, float, float, float]:
    """Fit a picture into a black square: (square, scale, dx, dy) with a point at (x * scale + dx, y * scale + dy)."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size, size, 3), dtype=image.dtype)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    out[dy:dy + nh, dx:dx + nw] = small
    return out, scale, float(dx), float(dy)


def quad_side(quad: np.ndarray) -> float:
    q = np.asarray(quad, dtype=np.float64)
    return float(np.mean(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)))


def prepare_photo(image: np.ndarray, quad: np.ndarray, face_px: float = 640.0) -> tuple[np.ndarray, np.ndarray]:
    """Shrink a large photo so the face is about ``face_px`` across (crops then sample it without aliasing)."""
    side = quad_side(quad)
    if side <= face_px * 1.25:
        return image, np.asarray(quad, dtype=np.float64)
    f = face_px / side
    return cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), np.asarray(quad, dtype=np.float64) * f


def plane_map(size: int, half: float) -> np.ndarray:
    """3x3 map from the pixels of a ``size`` square to [-half, half]² of a plane (x right, y up)."""
    return np.array([[2 * half / size, 0.0, -half + half / size], [0.0, -2 * half / size, half - half / size], [0.0, 0.0, 1.0]])


def plane_homography(ref: np.ndarray, quad: np.ndarray, size: int, half: float) -> np.ndarray:
    """Pixels of a square showing [-half, half]² of the face plane -> the photo, from 4 reference points ``ref``."""
    src = np.ascontiguousarray(np.asarray(ref, dtype=np.float32)[:, :2])
    return cv2.getPerspectiveTransform(src, np.asarray(quad, dtype=np.float32)) @ plane_map(size, half)


def warp(image: np.ndarray, h: np.ndarray, size: int) -> np.ndarray:
    return cv2.warpPerspective(image, h, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def evidence(probs: np.ndarray) -> np.ndarray:
    """A reading (n, 8) as log-likelihoods over (colour 0-5, empty) (n, 7); hidden: a sticker of unknown colour."""
    p = np.asarray(probs, dtype=np.float64)
    out = np.empty((len(p), 7))
    out[:, :6] = p[:, :6] + p[:, HIDDEN:HIDDEN + 1] / 6
    out[:, EMPTY] = p[:, EMPTY]
    return np.log(np.clip(out, 1e-9, 1.0))


def assemble(evid: list[np.ndarray], rows: list[np.ndarray], n_positions: int) -> np.ndarray:
    """Per puzzle position, normalised log-probabilities over (colour 0-5, empty) from every photo that shows it;
    ``rows[i]`` is the puzzle position of each face position of photo i."""
    logp = np.zeros((n_positions, 7))
    for e, r in zip(evid, rows):
        np.add.at(logp, r, e)
    m = logp.max(1, keepdims=True)
    return logp - (m + np.log(np.exp(logp - m).sum(1, keepdims=True)))


# ------------------------------------------------------------------------------------------ the camera

@dataclass(frozen=True)
class Pose:
    """A camera looking at a face: project(points in the face frame) -> pixels."""
    K: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray

    def project(self, points: np.ndarray) -> np.ndarray:
        pts, _ = cv2.projectPoints(np.asarray(points, dtype=np.float64).reshape(-1, 3), self.rvec, self.tvec, self.K, None)
        return pts.reshape(-1, 2)


def face_pose(ref: np.ndarray, pts: np.ndarray, width: int, height: int, robust: bool = False, fov_deg: float = 60.0) -> Pose:
    """The camera's pose (IPPE, an assumed lens) from four points ``ref`` of the face plane seen at ``pts``. The
    solution with the face in front of the camera and facing it wins. ``robust``: if none does, an iterative solve,
    then a face-on guess, so a bad photo reads badly instead of stopping a scan."""
    f = (max(width, height) / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 1, 2)
    best = None
    try:
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(ref, pts, K, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        if not robust:
            raise
        ok, rvecs, tvecs, errs = False, (), (), None
    if not ok or not len(rvecs):
        if not robust:
            raise ValueError("no camera pose fits those points")
    for rv, tv, e in zip(rvecs, tvecs, np.ravel(errs) if errs is not None else [0.0] * len(rvecs)):
        R, _ = cv2.Rodrigues(rv)
        good = (R @ np.array([0.0, 0.0, 1.0])) @ (-(tv.ravel())) > 0 and tv.ravel()[2] > 0
        if robust and not good:
            continue
        score = float(e) + (0.0 if good else 1e6)
        if best is None or score < best[0]:
            best = (score, rv, tv)
    if best is None:
        try:
            ok, rv, tv = cv2.solvePnP(ref, pts, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok and tv.ravel()[2] > 0:
                best = (0.0, rv, tv)
        except cv2.error:
            pass
    if best is None:
        q = pts.reshape(4, 2)
        c = q.mean(0)
        z = K[0, 0] * np.sqrt(2.0) / max(1.0, quad_side(q))
        up = q[0] - c
        roll = np.arctan2(up[0], -up[1]) if np.linalg.norm(up) > 1e-6 else 0.0
        R = np.array([[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
        best = (0.0, cv2.Rodrigues(R)[0], np.array([(c[0] - K[0, 2]) * z / K[0, 0], (c[1] - K[1, 2]) * z / K[1, 1], z]))
    return Pose(K, np.asarray(best[1], dtype=np.float64).ravel(), np.asarray(best[2], dtype=np.float64).ravel())


@dataclass(frozen=True)
class FaceGeometry:
    """The positions a face photo shows, in the face's frame (x right, y up, z out; the face plane is z = 0)."""
    centre: np.ndarray        # (n, 3)
    normal: np.ndarray        # (n, 3)
    u: np.ndarray             # (n, 3) crop's right, in the sticker plane
    w: np.ndarray             # (n, 3) crop's up
    half: np.ndarray          # (n,) crop half-width
    flat: np.ndarray          # (n,) in the face plane
    position_of: np.ndarray   # per face (and turn): the puzzle position of each face position

    @property
    def n(self) -> int:
        return len(self.centre)

    @staticmethod
    def build(centre: np.ndarray, normal: np.ndarray, polygons: list, scale: float, pad: float, lo: float,
              position_of: np.ndarray) -> "FaceGeometry":
        """Crop frames: right is the face's right laid into the sticker plane; the half-width covers the sticker."""
        u, w, half = np.empty_like(centre), np.empty_like(centre), np.empty(len(centre))
        for j, nj in enumerate(normal):
            x = np.array([1.0, 0.0, 0.0]) - nj * nj[0]
            if np.linalg.norm(x) < 1e-6:
                x = np.array([0.0, 1.0, 0.0]) - nj * nj[1]
            u[j] = x / np.linalg.norm(x)
            w[j] = np.cross(nj, u[j])
            poly = polygons[j]
            half[j] = float(np.clip(scale * np.linalg.norm(poly - poly.mean(0), axis=1).max() + pad, lo, 0.42))
        return FaceGeometry(centre, normal, u, w, half, normal[:, 2] > 0.999, position_of)

    def crops(self, image: np.ndarray, pose: Pose, size: int, which: np.ndarray | None = None) -> np.ndarray:
        """Each position cut out as a square in its own sticker's plane: (k, size, size, 3)."""
        which = np.arange(self.n) if which is None else np.asarray(which)
        c, u, w, h = self.centre[which], self.u[which], self.w[which], self.half[which][:, None]
        corners = np.stack([c - h * u + h * w, c + h * u + h * w, c + h * u - h * w, c - h * u - h * w], 1)
        src = pose.project(corners.reshape(-1, 3)).reshape(len(which), 4, 2).astype(np.float32)
        a, b = -0.5, size - 0.5                     # OpenCV puts pixel i's centre at i
        dst = np.array([[a, a], [b, a], [b, b], [a, b]], dtype=np.float32)
        return np.stack([warp(image, cv2.getPerspectiveTransform(dst, s), size) for s in src])


# ------------------------------------------------------------------------------------------ a puzzle's networks

class Vision:
    """A puzzle's locator and reader: loading, locating (a first look at the whole photo, then a closer look round
    the face), and cutting crops for the reader (``looks`` times with the keypoints nudged, readings averaged)."""
    key = ""
    grow = 1.75          # the closer look's window, in face sizes

    def __init__(self, device: str | None = None) -> None:
        self.dir = checkpoints_dir(self.key)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.locator: nn.Module | None = None
        self.reader: nn.Module | None = None

    def make(self, name: str) -> nn.Module:
        raise NotImplementedError

    def peaks(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return soft_argmax(logits)

    def accept(self, refined: np.ndarray, quad: np.ndarray) -> bool:
        return bool(np.abs(refined - quad).max() < 0.35 * quad_side(quad))

    def available(self) -> dict[str, bool]:
        return {k: (self.dir / f"{k}.pt").exists() for k in ("locator", "reader")}

    def load(self) -> "Vision":
        for name in ("locator", "reader"):
            if getattr(self, name) is None and (self.dir / f"{name}.pt").exists():
                m = self.make(name)
                m.load_state_dict(torch.load(self.dir / f"{name}.pt", map_location="cpu", weights_only=False)["model"])
                setattr(self, name, m.to(self.device).eval())
        return self

    def need(self, name: str) -> nn.Module:
        model = self.load() and getattr(self, name)
        if model is None:
            raise RuntimeError(f"No trained {name} in {self.dir}")
        return model

    def run(self, model: nn.Module, *args):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            return model(*args)

    def _look(self, square: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(square).permute(2, 0, 1).unsqueeze(0).to(self.device)
        pts, conf = self.peaks(self.run(self.need("locator"), x))
        return pts[0].cpu().numpy().astype(np.float64) * square.shape[0], conf[0].cpu().numpy().astype(np.float64)

    def locate(self, image: np.ndarray, passes: int = 2) -> tuple[np.ndarray, float]:
        """The face's four keypoints (4, 2) in pixels and a confidence in 0-1."""
        s = LOCATOR_INPUT
        square, scale, dx, dy = letterbox(image, s)
        pts, conf = self._look(square)
        quad = (pts - np.array([dx, dy])) / scale
        confidence = float(conf.min())
        for _ in range(max(0, passes - 1)):
            lo, hi = quad.min(0), quad.max(0)
            side = self.grow * float(max(hi - lo))
            if side < 8:
                break
            k = s / side
            centre = (lo + hi) / 2
            m = np.array([[k, 0.0, s / 2 - k * centre[0]], [0.0, k, s / 2 - k * centre[1]]])
            window = cv2.warpAffine(image, m, (s, s), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pts, conf = self._look(window)
            refined = (pts - m[:, 2]) / k
            if float(conf.min()) >= 0.5 * confidence and self.accept(refined, quad):
                quad, confidence = refined, max(confidence, float(conf.min()))
        return quad, confidence

    def batch(self, image: np.ndarray, quad: np.ndarray, cut, looks: int, face_px: float, jitter: float = 0.006):
        """``cut(image, quad) -> (crops, context)`` for each look, as uint8 tensors on the device."""
        image, quad = prepare_photo(image, np.asarray(quad, dtype=np.float64), face_px)
        rng = np.random.default_rng(12345)
        side = quad_side(quad)
        crops, ctx = zip(*(cut(image, quad if i == 0 else quad + rng.normal(0.0, jitter * side, quad.shape)) for i in range(max(1, looks))))
        cr = torch.from_numpy(np.stack(crops)).permute(0, 1, 4, 2, 3).contiguous().to(self.device)
        return cr, torch.from_numpy(np.stack(ctx)).permute(0, 3, 1, 2).contiguous().to(self.device)
