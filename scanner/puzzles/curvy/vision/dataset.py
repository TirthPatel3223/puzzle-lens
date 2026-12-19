"""The synthetic photos written by ``tools/gen_dataset.py --puzzle curvy``, as training examples.

A dataset folder holds ``images/*.jpg``, ``meta.jsonl`` and ``states.bin`` (the pool its states came from).
Per picture the meta says the face photographed, its four edge midpoints in the picture (in the face's order:
top, right, bottom, left), the pose of every piece, the cube's colour layout, and which positions the camera
really sees. What every position shows follows from the poses (layout.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from scanner.vision import augment
from scanner.vision.common import LOCATOR_INPUT

from ..layout import EMPTY, load_layout
from .geometry import CROP, HIDDEN, FaceGeometry, cut_crops, face_geometry, quad_side

_FIELDS = ("files", "seeds", "faces", "keypoints", "poses", "visible", "sizes", "scan", "shot", "setting", "kind", "paint")
#: Face positions a training photo is read at: all those with a sticker, then empty ones up to this many.
TRAIN_POSITIONS = 56


class Photos:
    """The index of a dataset folder, as arrays (cheap to hand to worker processes)."""

    def __init__(self, root: str | Path, limit: int | None = None) -> None:
        self.root = Path(root)
        lay = load_layout()
        cache = self.root / "meta.npz"
        meta = self.root / "meta.jsonl"
        z = np.load(cache, allow_pickle=False) if cache.exists() and cache.stat().st_mtime >= meta.stat().st_mtime else None
        if z is not None and all(name in z for name in _FIELDS):
            for name in _FIELDS:
                setattr(self, name, z[name])
        else:
            rows = []
            with meta.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
            if rows and rows[0].get("puzzle") != "curvy-copter-plus":
                raise ValueError(f"{meta} is not a Curvy Copter Plus dataset")
            rows.sort(key=lambda m: m["seed"])
            self.files = np.array([m["file"] for m in rows])
            self.seeds = np.array([m["seed"] for m in rows], dtype=np.int64)
            self.faces = np.array([m["face"] for m in rows], dtype=np.int64)
            self.sizes = np.array([m["size"] for m in rows], dtype=np.int64)
            self.keypoints = np.array([m["keypoints"] for m in rows], dtype=np.float64).reshape(len(rows), 4, 2) * self.sizes[:, None, None]
            self.poses = np.array([m["poses"] for m in rows], dtype=np.int16).reshape(len(rows), lay.n_pieces)
            self.visible = np.zeros((len(rows), lay.n_positions), dtype=bool)
            for i, m in enumerate(rows):
                self.visible[i, m["visible"]] = True
            self.scan = np.array([m.get("scan", -1) for m in rows], dtype=np.int64)
            self.shot = np.array([m.get("shot", -1) for m in rows], dtype=np.int64)
            self.setting = np.array([m.get("setting", "") for m in rows])
            self.kind = np.array([m.get("stateKind", "") for m in rows])
            self.paint = np.array([m.get("paint", list(range(6))) for m in rows], dtype=np.int64).reshape(len(rows), 6)
            np.savez(cache, **{name: getattr(self, name) for name in _FIELDS})
        if limit is not None:
            for name in _FIELDS:
                setattr(self, name, getattr(self, name)[:limit])

    def __len__(self) -> int:
        return len(self.files)

    def image(self, i: int) -> np.ndarray:
        bgr = cv2.imread(str(self.root / str(self.files[i])), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.root / str(self.files[i]))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def content(self, i: int) -> np.ndarray:
        """What every position shows, as the cube shows it (its colour layout applied), EMPTY where nothing is."""
        obs = load_layout().observe(self.poses[i].astype(np.int64))
        paint = np.r_[self.paint[i], np.arange(6, 8)]
        return paint[obs]

    def face_labels(self, i: int, geom: FaceGeometry, turn: int = 0) -> np.ndarray:
        """What the reader should say for each face position (frame turned ``turn``): colour, EMPTY or HIDDEN."""
        pos = geom.position_of[int(self.faces[i]), turn]
        c = self.content(i)[pos]
        hidden = (c != EMPTY) & ~self.visible[i, pos]
        return np.where(hidden, HIDDEN, c)


class _Seeded(Dataset):
    """Training examples draw fresh randomness every time; evaluation examples are the same every time."""

    def __init__(self, photos: Photos, train: bool) -> None:
        self.photos = photos
        self.train = train
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.photos)

    def rng(self, i: int) -> np.random.Generator:
        if not self.train:
            return np.random.default_rng(int(self.photos.seeds[i]) + 77)
        if self._rng is None:
            self._rng = np.random.default_rng()
        return self._rng


class ReaderData(_Seeded):
    """One face photo: crops of its positions, the context picture, and what each position shows.

    Training reads TRAIN_POSITIONS positions per photo (every one with a sticker, then random empty ones),
    evaluation all 160. The keypoints are jittered, as the locator or a person dragging handles leaves them."""

    def __init__(self, photos: Photos, train: bool, jitter: float = 0.02, eval_jitter: float = 0.007, strength: float = 1.0,
                 positions: int | None = TRAIN_POSITIONS) -> None:
        super().__init__(photos, train)
        self.jitter = jitter
        self.eval_jitter = eval_jitter
        self.strength = strength
        self.positions = positions if train else None
        self.geom = face_geometry(load_layout())

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        rng = self.rng(i)
        img = self.photos.image(i)
        kp = self.photos.keypoints[i].copy()
        side = quad_side(kp)
        if self.train:
            img = augment.camera(img, rng, self.strength)
            sigma = side * (rng.uniform(0, self.jitter) if rng.random() < 0.85 else rng.uniform(self.jitter, 2 * self.jitter))
        else:
            sigma = side * self.eval_jitter
        kp = kp + rng.normal(0.0, sigma, kp.shape)
        labels = self.photos.face_labels(i, self.geom)
        if self.positions is None:
            which = np.arange(self.geom.n)
        else:
            full = np.nonzero(labels != EMPTY)[0]
            empty = np.nonzero(labels == EMPTY)[0]
            k = max(0, self.positions - len(full))
            which = np.r_[rng.permutation(full)[: self.positions], rng.choice(empty, size=min(k, len(empty)), replace=False)]
            if len(which) < self.positions:                       # (never in practice) pad with repeats
                which = np.r_[which, rng.choice(which, self.positions - len(which))]
            which = which.astype(np.int64)
        crops, ctx = cut_crops(img, kp, self.geom, which, CROP)
        return {
            "crops": torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous(),     # (k, 3, S, S) uint8
            "context": torch.from_numpy(ctx).permute(2, 0, 1).contiguous(),        # (3, C, C) uint8
            "which": torch.from_numpy(which),                                     # (k,) face positions
            "labels": torch.from_numpy(labels[which]),                            # (k,)
        }


ASPECTS = (1.0, 1.0, 4 / 3, 3 / 4, 16 / 9, 9 / 16)


class LocatorData(_Seeded):
    """One picture, framed as a phone or webcam might frame it, and where the face's four edge midpoints are."""

    def __init__(self, photos: Photos, train: bool, strength: float = 1.0) -> None:
        super().__init__(photos, train)
        self.strength = strength

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        rng = self.rng(i)
        img = self.photos.image(i)
        kp = self.photos.keypoints[i].copy()
        s = LOCATOR_INPUT
        aspect = ASPECTS[int(rng.integers(len(ASPECTS)))] if self.train else 1.0
        lo, hi = kp.min(0), kp.max(0)
        # The puzzle reaches well past its edge midpoints (corners, and whatever a jumble sticks out).
        lo, hi = lo - 0.35 * (hi - lo), hi + 0.35 * (hi - lo)
        bw, bh = hi - lo
        fill = rng.uniform(0.35, 0.98) if self.train else rng.uniform(0.45, 0.9)
        wh = max(bh / fill, bw / (fill * aspect))
        ww = aspect * wh
        centre = (lo + hi) / 2 + np.array([rng.uniform(-1, 1) * max(0.0, ww - bw) / 2 * 0.9, rng.uniform(-1, 1) * max(0.0, wh - bh) / 2 * 0.9])
        angle = np.deg2rad(rng.normal(0, 8.0)) if self.train else 0.0
        scale = s / max(ww, wh)
        c, sn = np.cos(angle) * scale, np.sin(angle) * scale
        m = np.array([[c, -sn, s / 2 - (c * centre[0] - sn * centre[1])],
                      [sn, c, s / 2 - (sn * centre[0] + c * centre[1])]])
        out = cv2.warpAffine(img, m, (s, s), flags=cv2.INTER_AREA if scale < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if self.train:
            out = augment.camera(out, rng, self.strength)
        barx, bary = round((s - ww * scale) / 2), round((s - wh * scale) / 2)
        if barx > 0:
            out[:, :barx] = 0
            out[:, s - barx:] = 0
        if bary > 0:
            out[:bary] = 0
            out[s - bary:] = 0
        q = kp @ m[:, :2].T + m[:, 2]
        return {
            "image": torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).contiguous(),   # (3, s, s) uint8
            "keypoints": torch.from_numpy((q / s).astype(np.float32)),                             # (4, 2) in 0-1, face order
        }
