"""Face-on photos of a Megaminx in, the decoded state out.

    vision = MegaminxVision()                    # loads data/checkpoints/megaminx/{locator,reader}.pt
    points, confidence = vision.locate(photo)    # the face's five corners, in picture order
    probs = vision.read(photo, points)           # (66, 13): per face position, colour 0-11 / hidden
    result = vision.scan(photos)                 # twelve photos, any order and any way up -> MegaminxScan

**Which face, which way up, which colours.** The centres never move, and each has its own colour, so they say
everything: a photo shows its face's centre and the five around it, in their order round the face. A photo is
some face turned some fifth ((face, turn): 60 ways, one for each rotation of the solid), and the puzzle's colour
scheme is the colour of each centre (``paint``: a permutation of the twelve colours). Turning the whole puzzle
changes neither, so the first photo is taken to show U upright; the other photos are given faces and turns one at
a time by a beam search on how well the centres they show agree, then the scheme and the photos' faces are
improved in turn until nothing changes. Last, the whole puzzle is turned to the way that puts the most centres
where the model has their colours (a usual Megaminx: all twelve).

The puzzle's colours can be any permutation of the model's twelve: everything is decoded in the model's colours
and shown in the puzzle's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from scanner.paths import checkpoints_dir
from scanner.vision.common import LOCATOR_INPUT, letterbox, prepare_photo

from ..decode import MegaminxDecode, decode_logp
from ..layout import N_COLOURS, MegaminxLayout, load_layout
from .geometry import HIDDEN, FaceGeometry, cut_crops, face_geometry, face_pose, frame_rows, picture_order, plane_homography, quad_side, rectify
from .models import CornerLocator, PositionReader

#: An answer less than this many nats more likely than the next different face assignment is reported as doubtful.
DOUBT_NATS = 10.0
BEAM = 48
#: The face is cut out about this many pixels across (corner to corner) before reading.
FACE_PX = 420.0


def evidence(probs: np.ndarray) -> np.ndarray:
    """A reading (66, 13) as log-likelihoods over the 12 colours (66, 12): a hidden sticker is there, colour unknown."""
    p = np.asarray(probs, dtype=np.float64)
    return np.log(np.clip(p[:, :N_COLOURS] + p[:, HIDDEN:HIDDEN + 1] / N_COLOURS, 1e-9, 1.0))


class Fitting:
    """The (face, turn) frames, how a turn of the whole puzzle acts on them, and which centres each shows."""

    def __init__(self, lay: MegaminxLayout, geom: FaceGeometry) -> None:
        self.lay, self.geom = lay, geom
        frames = np.array([frame_rows(lay, f, t) for f in range(12) for t in range(5)])        # (60, 3, 3)
        self.frames = frames
        # ACT[r, k]: the frame k of a puzzle turned by rotation r (R_r = F_r^T F_0) is the frame ACT[r, k].
        R = np.einsum("rji,jk->rik", frames, frames[0])                                          # F_r^T F_0
        self.rot = R
        self.act = np.zeros((60, 60), dtype=np.int64)
        for r in range(60):
            moved = frames @ R[r].T                                                               # F_k R^T
            d = np.abs(moved[:, None] - frames[None]).sum((2, 3))
            self.act[r] = d.argmin(1)
        # FACE_OF[r, g]: the face g's centre goes to under rotation r.
        self.face_of = np.array([[int(np.argmax(lay.face_normal @ (R[r] @ lay.face_normal[g]))) for g in range(12)] for r in range(60)])
        # Per frame k, the face positions showing centres and whose centre each is.
        inv = {}
        for k in range(60):
            f, t = divmod(k, 5)
            pos = geom.position_of[f, t]
            j = [int(np.nonzero(pos == lay.face_centre[g])[0][0]) for g in [f] + lay.face_neighbours[f]]
            inv[k] = (np.array(j), np.array([f] + lay.face_neighbours[f]))
        self.centres = inv

    def centre_score(self, e: np.ndarray, k: int, paint: np.ndarray) -> float:
        j, g = self.centres[k]
        known = paint[g] >= 0
        return float(e[j[known], paint[g[known]]].sum())

    def search(self, evid: list[np.ndarray], anchor: int = 0) -> list[tuple[float, list[int], np.ndarray]]:
        """Beam search: per photo a frame (face * 5 + turn), and the scheme, with photo ``anchor`` taken to show U
        upright (turning the whole puzzle changes nothing). Returns refined hypotheses, best first."""
        n = len(evid)
        order = [anchor] + [i for i in range(n) if i != anchor]
        score0, paint0 = self._extend(evid[anchor], 0, np.full(12, -1, dtype=np.int64))
        beams: list[tuple[float, dict[int, int], np.ndarray]] = [(score0, {anchor: 0}, paint0)]
        for i in order[1:]:
            nxt = []
            for score, frames, paint in beams:
                used = {k // 5 for k in frames.values()}
                for k in range(60):
                    if k // 5 in used:
                        continue
                    gain, p2 = self._extend(evid[i], k, paint)
                    nxt.append((score + gain, {**frames, i: k}, p2))
            nxt.sort(key=lambda x: -x[0])
            beams = nxt[:BEAM]
        out = [self._refine(evid, [b[1][i] for i in range(n)], anchor) for b in beams[:4]]
        return sorted(out, key=lambda h: -h[0])

    def _extend(self, e: np.ndarray, k: int, paint: np.ndarray) -> tuple[float, np.ndarray]:
        """Score of a photo in frame k against the scheme so far; its new centres take their best free colours."""
        j, g = self.centres[k]
        p = paint.copy()
        score = 0.0
        free = np.ones(12, dtype=bool)
        free[p[p >= 0]] = False
        for jj, gg in zip(j, g):
            if p[gg] < 0:
                c = int(np.argmax(np.where(free, e[jj], -np.inf)))
                p[gg] = c
                free[c] = False
            score += float(e[jj, p[gg]])
        return score, p

    def _refine(self, evid: list[np.ndarray], frames: list[int], anchor: int = 0) -> tuple[float, list[int], np.ndarray]:
        """The scheme and the photos' faces improved in turn (the anchor photo's frame stays) until nothing changes."""
        frames = list(frames)
        paint = None
        for _ in range(4):
            # the scheme, given the frames: every centre's evidence from every photo, then a matching
            cost = np.zeros((12, 12))
            for e, k in zip(evid, frames):
                j, g = self.centres[k]
                cost[g] += e[j]
            rows, cols = linear_sum_assignment(-cost)
            paint = np.empty(12, dtype=np.int64)
            paint[rows] = cols
            # the frames, given the scheme (the first photo stays: it fixes how the whole puzzle is held)
            s = np.array([[self.centre_score(e, k, paint) for k in range(60)] for e in evid])     # (photos, 60)
            by_face = s.reshape(len(evid), 12, 5)
            best_t = by_face.argmax(2)
            score_f = by_face.max(2)
            score_f[anchor] = -1e9
            score_f[anchor, frames[anchor] // 5] = 1e9
            r, c = linear_sum_assignment(-score_f)
            new = [0] * len(evid)
            for a, b in zip(r, c):
                new[a] = int(b * 5 + best_t[a, b])
            new[anchor] = frames[anchor]
            if new == frames:
                break
            frames = new
        total = sum(self.centre_score(e, k, paint) for e, k in zip(evid, frames))
        return total, frames, paint

    def held(self, frames: list[int], paint: np.ndarray) -> tuple[list[int], np.ndarray]:
        """The whole puzzle turned so that the most centres are where the model has their colours."""
        best = None
        for r in range(60):
            p2 = np.empty(12, dtype=np.int64)
            p2[self.face_of[r]] = paint
            # the most centres in place; among equals the smallest scheme, so that every way of holding the same
            # puzzle ends up held the same way
            key = (-int((p2 == np.arange(12)).sum()), tuple(p2.tolist()))
            if best is None or key < best[0]:
                best = (key, r, p2)
        _, r, p2 = best
        return [int(self.act[r, k]) for k in frames], p2


def assemble(evid: list[np.ndarray], frames: list[int], geom: FaceGeometry, n_positions: int) -> np.ndarray:
    """Per puzzle position, log-probabilities over the 12 colours from every photo that shows it (normalised)."""
    logp = np.zeros((n_positions, N_COLOURS))
    for e, k in zip(evid, frames):
        np.add.at(logp, geom.position_of[k // 5, k % 5], e)
    return logp - np.logaddexp.reduce(logp, axis=1, keepdims=True)


@dataclass
class MegaminxScan:
    decode: MegaminxDecode
    #: per photo the face it shows and its turn (in the model's frame)
    faces: tuple[int, ...]
    turns: tuple[int, ...]
    points: list[np.ndarray]
    locate_confidence: list[float]
    #: paint[c]: the colour the puzzle shows where the model shows colour c
    paint: np.ndarray
    readings: list[np.ndarray] = field(repr=False, default_factory=list)
    margin: float = float("inf")

    @property
    def doubtful(self) -> bool:
        return self.margin < DOUBT_NATS


class MegaminxVision:
    def __init__(self, checkpoints: Path | None = None, device: str | None = None) -> None:
        self.dir = Path(checkpoints or checkpoints_dir("megaminx"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.layout = load_layout()
        self.geom = face_geometry(self.layout)
        self.fit = Fitting(self.layout, self.geom)
        self.locator: CornerLocator | None = None
        self.reader: PositionReader | None = None
        self.info: dict[str, dict] = {}

    def load(self) -> "MegaminxVision":
        if self.locator is None and (self.dir / "locator.pt").exists():
            ck = torch.load(self.dir / "locator.pt", map_location="cpu", weights_only=False)
            m = CornerLocator(pretrained=False)
            m.load_state_dict(ck["model"])
            self.locator = m.to(self.device).eval()
            self.info["locator"] = {"epoch": ck.get("epoch"), "scores": ck.get("scores")}
        if self.reader is None and (self.dir / "reader.pt").exists():
            ck = torch.load(self.dir / "reader.pt", map_location="cpu", weights_only=False)
            m = PositionReader(self.geom.n, pretrained=False)
            m.load_state_dict(ck["model"])
            self.reader = m.to(self.device).eval()
            self.info["reader"] = {"epoch": ck.get("epoch"), "scores": ck.get("scores")}
        return self

    def _need(self, what: str):
        self.load()
        model = getattr(self, what)
        if model is None:
            raise RuntimeError(f"No trained {what} in {self.dir}. Train one: python -m scanner.vision.train {what} --puzzle megaminx --data <dataset>")
        return model

    @torch.no_grad()
    def _points(self, square: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        model = self._need("locator")
        x = torch.from_numpy(square).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            logits = model(x)
        pts, score = CornerLocator.points(logits)
        return pts[0].cpu().numpy().astype(np.float64) * square.shape[0], score[0].cpu().numpy().astype(np.float64)

    def locate(self, image: np.ndarray, passes: int = 2) -> tuple[np.ndarray, float]:
        """The face's five corners (5, 2) in pixels, in picture order, and a confidence in 0-1 (the weakest peak)."""
        s = LOCATOR_INPUT
        square, scale, dx, dy = letterbox(image, s)
        pts, score = self._points(square)
        points = (pts - np.array([dx, dy])) / scale
        confidence = float(score.min())
        for _ in range(max(0, passes - 1)):
            lo, hi = points.min(0), points.max(0)
            side = 2.4 * float(max(hi - lo))           # the face spans about half the puzzle seen face-on
            if side < 8:
                break
            centre = (lo + hi) / 2
            k = s / side
            m = np.array([[k, 0.0, s / 2 - k * centre[0]], [0.0, k, s / 2 - k * centre[1]]])
            window = cv2.warpAffine(image, m, (s, s), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pts, score = self._points(window)
            refined = (pts - m[:, 2]) / k
            d = np.linalg.norm(refined[:, None] - points[None], axis=2).min(1)
            if float(score.min()) >= 0.5 * confidence and d.max() < 0.3 * quad_side(points):
                points, confidence = refined, max(confidence, float(score.min()))
        return picture_order(points), confidence

    @torch.no_grad()
    def read(self, image: np.ndarray, points: np.ndarray, looks: int = 3, jitter: float = 0.006) -> np.ndarray:
        """(66, 13) probabilities for the face whose corners are ``points`` (picture order), averaged over ``looks``
        cuts with the corners nudged a little."""
        model = self._need("reader")
        image, points = prepare_photo(image, np.asarray(points, dtype=np.float64), FACE_PX)
        rng = np.random.default_rng(12345)
        side = quad_side(points)
        crops, ctx = [], []
        for i in range(max(1, looks)):
            q = points if i == 0 else points + rng.normal(0.0, jitter * side, points.shape)
            c, x = cut_crops(image, q, self.geom)
            crops.append(c)
            ctx.append(x)
        cr = torch.from_numpy(np.stack(crops)).permute(0, 1, 4, 2, 3).contiguous().to(self.device)
        cx = torch.from_numpy(np.stack(ctx)).permute(0, 3, 1, 2).contiguous().to(self.device)
        which = torch.arange(self.geom.n, device=self.device)[None].expand(len(crops), -1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            logits = model(cr, cx, which)
        return model.probabilities(logits).mean(0).cpu().numpy().astype(np.float64)

    def find(self, readings: list[np.ndarray], candidates: int = 4) -> tuple[list[int], np.ndarray, MegaminxDecode, float]:
        """Readings -> frames (face * 5 + turn, model frame), paint, the decoded state and the fit's margin (nats from
        the next different way of fitting the photos together)."""
        evid = [evidence(r) for r in readings]
        # Each photo in turn is the anchor, so a misread centre on one photo cannot steer the whole search.
        seen: dict[tuple, tuple[float, list[int], np.ndarray]] = {}
        for a in range(len(evid)):
            for score, frames, paint in self.fit.search(evid, a)[:2]:
                held, p2 = self.fit.held(frames, paint)
                key = tuple(held) + tuple(p2.tolist())
                if key not in seen or seen[key][0] < score:
                    seen[key] = (score, held, p2)
        ranked = sorted(seen.values(), key=lambda h: -h[0])[:candidates]
        tried = []
        for _, frames, paint in ranked:
            logp = assemble(evid, frames, self.geom, self.layout.n_positions)
            d = decode_logp(logp[:, paint], self.layout)            # model colour c is shown as paint[c]
            tried.append((d.loglik, frames, paint, d))
        tried.sort(key=lambda x: -x[0])
        # Two look-alike colours (white and cream, blue and light blue, ...) can be taken for each other throughout,
        # centres included: the best fit is decoded again with each pair of its colours swapped.
        _, frames, paint, _ = tried[0]
        logp = assemble(evid, frames, self.geom, self.layout.n_positions)
        for i in range(12):
            for j in range(i + 1, 12):
                p2 = paint.copy()
                p2[[i, j]] = p2[[j, i]]
                d2 = decode_logp(logp[:, p2], self.layout)
                tried.append((d2.loglik, frames, p2, d2))
        tried.sort(key=lambda x: -x[0])
        _, frames, paint, d = tried[0]
        others = [t[0] for t in tried[1:] if not np.array_equal(t[3].observation, d.observation) or not np.array_equal(t[2], paint)]
        margin = float(d.loglik - max(others)) if others else float("inf")
        return frames, paint, d, margin

    def scan(self, images: list[np.ndarray], points: list[np.ndarray] | None = None) -> MegaminxScan:
        """Photos of the faces (twelve, any order and any way up) -> the state they show."""
        confidence = [1.0] * len(images)
        if points is None:
            located = [self.locate(im) for im in images]
            points = [p for p, _ in located]
            confidence = [c for _, c in located]
        points = [picture_order(np.asarray(p, dtype=np.float64)) for p in points]
        readings = [self.read(im, p) for im, p in zip(images, points)]
        frames, paint, d, margin = self.find(readings)
        return MegaminxScan(d, tuple(k // 5 for k in frames), tuple(k % 5 for k in frames), points, confidence, paint, readings, margin)

    def flatten(self, image: np.ndarray, points: np.ndarray, size: int = 448, half: float = 1.25) -> np.ndarray:
        image, points = prepare_photo(image, np.asarray(points, dtype=np.float64), FACE_PX)
        return rectify(image, points, size, half)


_ = (face_pose, plane_homography)
