"""The Megaminx's networks at run time: twelve face-on photos -> the state (trained on branch full-version,
scanner/puzzles/megaminx/vision; the crops here are cut exactly as there).

**Locator.** One heatmap with the photographed face's five corners; the five strongest peaks, in picture order (the
one nearest straight up first, then clockwise).

**Reader.** The face's 66 positions (its own 11 stickers and its five neighbours' 55), each cut out as a square in its
own sticker's plane from the camera's pose (IPPE on the five corners): 12 colours or hidden.

**Fitting the photos together.** The centres never move and each has its own colour, so they say which face each
photo shows, which way up, and the puzzle's colour scheme (``paint``, any permutation of the twelve colours). A beam
search gives the photos faces and turns one at a time, each photo in turn taken to show U upright (turning the
whole puzzle changes nothing); the scheme and the faces are then improved in turn, the best few fits are decoded in
full (decode.py) and the most likely state wins. The puzzle is then held the way that puts the most centres where
the model has their colours.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from scanner.curvy.vision import midpoints
from scanner.vision import FaceGeometry, HeatmapNet, Pose, PositionReader, Vision, quad_side, warp

from .decode import MegaminxDecode, decode_logp
from .layout import N_COLOURS, MegaminxLayout, load_layout

CIRCUMRADIUS = 0.76393
FACE_KEYPOINTS = np.array([[CIRCUMRADIUS * np.cos(np.radians(90 - 72 * t)), CIRCUMRADIUS * np.sin(np.radians(90 - 72 * t)), 0.0] for t in range(5)])
CROP, CONTEXT, CONTEXT_HALF = 64, 128, 1.35
N_CLASSES, HIDDEN = 13, 12
DOUBT_NATS = 10.0
BEAM = 48
CANDIDATES = 4
FACE_PX = 420.0


def _key(c: np.ndarray, n: np.ndarray) -> tuple:
    return tuple(np.round(np.r_[c * 200, n * 1000]).astype(int).tolist())


def frame_rows(lay: MegaminxLayout, face: int, turn: int) -> np.ndarray:
    n = lay.face_normal[face]
    up = lay.face_vertices[face, turn] - n
    up = up / np.linalg.norm(up)
    return np.array([np.cross(up, n), up, n])


def face_geometry(lay: MegaminxLayout) -> FaceGeometry:
    """The 66 positions of a face photo in its frame, and per face and turn which puzzle position each is."""
    def frame(f: int, t: int):
        sel = np.nonzero(lay.normal @ lay.face_normal[f] >= lay.face_min_cos)[0]
        r = frame_rows(lay, f, t)
        return sel, (lay.centre[sel] - lay.face_normal[f]) @ r.T, lay.normal[sel] @ r.T

    sel0, c0, n0 = frame(0, 0)
    order = sorted(range(len(sel0)), key=lambda j: (n0[j, 2] < 0.999, -round(c0[j, 1], 3), round(c0[j, 0], 3)))
    sel0, centre, normal = sel0[order], c0[order], n0[order]
    keys = [_key(centre[j], normal[j]) for j in range(len(sel0))]
    position_of = np.zeros((12, 5, len(sel0)), dtype=np.int64)
    for f in range(12):
        for t in range(5):
            sel, c, nn_ = frame(f, t)
            where = {_key(c[j], nn_[j]): int(sel[j]) for j in range(len(sel))}
            position_of[f, t] = [where[k] for k in keys]
    u, w, half = np.empty_like(centre), np.empty_like(centre), np.empty(len(sel0))
    r0 = frame_rows(lay, 0, 0)
    for j, p in enumerate(sel0):
        nj = normal[j]
        y = np.array([0.0, 1.0, 0.0]) - nj * nj[1]
        if np.linalg.norm(y) < 1e-6:
            y = np.array([1.0, 0.0, 0.0]) - nj * nj[0]
        w[j] = y / np.linalg.norm(y)
        u[j] = np.cross(w[j], nj)
        poly = (lay.polygons[p] - lay.face_normal[0]) @ r0.T
        half[j] = float(np.clip(0.9 * np.linalg.norm(poly - poly.mean(0), axis=1).max() + 0.03, 0.08, 0.3))
    return FaceGeometry(centre, normal, u, w, half, normal[:, 2] > 0.999, position_of)


def picture_order(points: np.ndarray) -> np.ndarray:
    """Five keypoints: the one nearest straight up from their centre first, then clockwise."""
    p = np.asarray(points, dtype=np.float64)
    c = p.mean(0)
    return p[np.argsort(np.mod(np.arctan2(p[:, 0] - c[0], -(p[:, 1] - c[1])) + np.pi / 5, 2 * np.pi))]


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares homography (h33 = 1) taking n >= 4 points src to dst, as web/src/local/cv.ts computes it."""
    A, b = [], []
    for (x, y), (u, v) in zip(np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)):
        A += [[x, y, 1, 0, 0, 0, -x * u, -y * u], [0, 0, 0, x, y, 1, -x * v, -y * v]]
        b += [u, v]
    A, b = np.array(A), np.array(b)
    h = np.linalg.solve(A.T @ A, A.T @ b)
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


def face_pose(pts: np.ndarray, width: int, height: int, fov_deg: float = 60.0) -> Pose:
    """IPPE on the five corners (the solution in front of the camera and facing it), else a face-on guess."""
    f = (max(width, height) / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])
    p = np.asarray(pts, dtype=np.float64).reshape(5, 1, 2)
    best = None
    try:
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(FACE_KEYPOINTS, p, K, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        ok, rvecs, tvecs, errs = False, (), (), None
    if ok:
        for rv, tv, e in zip(rvecs, tvecs, np.ravel(errs) if errs is not None else [0.0] * len(rvecs)):
            R, _ = cv2.Rodrigues(rv)
            if (R @ np.array([0.0, 0.0, 1.0])) @ (-(tv.ravel())) > 0 and tv.ravel()[2] > 0 and (best is None or float(e) < best[0]):
                best = (float(e), rv, tv)
    if best is None:
        q = p.reshape(5, 2)
        c = q.mean(0)
        z = K[0, 0] * (2 * CIRCUMRADIUS * np.sin(np.pi / 5)) / max(1.0, quad_side(q))
        up = q[0] - c
        roll = np.arctan2(up[0], -up[1]) if np.linalg.norm(up) > 1e-6 else 0.0
        R = np.array([[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
        best = (0.0, cv2.Rodrigues(R)[0], np.array([(c[0] - K[0, 2]) * z / K[0, 0], (c[1] - K[1, 2]) * z / K[1, 1], z]))
    return Pose(K, np.asarray(best[1], dtype=np.float64).ravel(), np.asarray(best[2], dtype=np.float64).ravel())


def plane_homography(points: np.ndarray, size: int, half: float) -> np.ndarray:
    m = np.array([[2 * half / size, 0.0, -half + half / size], [0.0, -2 * half / size, half - half / size], [0.0, 0.0, 1.0]])
    return homography(FACE_KEYPOINTS[:, :2], points) @ m


def evidence(probs: np.ndarray) -> np.ndarray:
    """(66, 13) -> (66, 12) log-likelihoods over the colours; hidden: a sticker of unknown colour."""
    p = np.asarray(probs, dtype=np.float64)
    return np.log(np.clip(p[:, :N_COLOURS] + p[:, HIDDEN:HIDDEN + 1] / N_COLOURS, 1e-9, 1.0))


def assemble(evid: list[np.ndarray], frames: list[int], geom: FaceGeometry, n_positions: int) -> np.ndarray:
    logp = np.zeros((n_positions, N_COLOURS))
    for e, k in zip(evid, frames):
        np.add.at(logp, geom.position_of[k // 5, k % 5], e)
    return logp - np.logaddexp.reduce(logp, axis=1, keepdims=True)


class Fitting:
    """The 60 (face, turn) frames, how a turn of the whole puzzle acts on them, and which centres each shows."""

    def __init__(self, lay: MegaminxLayout, geom: FaceGeometry) -> None:
        frames = np.array([frame_rows(lay, f, t) for f in range(12) for t in range(5)])
        R = np.einsum("rji,jk->rik", frames, frames[0])
        self.rot = R
        self.act = np.zeros((60, 60), dtype=np.int64)
        for r in range(60):
            self.act[r] = np.abs((frames @ R[r].T)[:, None] - frames[None]).sum((2, 3)).argmin(1)
        self.face_of = np.array([[int(np.argmax(lay.face_normal @ (R[r] @ lay.face_normal[g]))) for g in range(12)] for r in range(60)])
        self.centres = {}
        for k in range(60):
            f, t = divmod(k, 5)
            g = np.array([f] + lay.face_neighbours[f])
            pos = geom.position_of[f, t]
            self.centres[k] = (np.array([int(np.nonzero(pos == lay.face_centre[x])[0][0]) for x in g]), g)

    def centre_score(self, e: np.ndarray, k: int, paint: np.ndarray) -> float:
        j, g = self.centres[k]
        return float(e[j, paint[g]].sum())

    def _extend(self, e: np.ndarray, k: int, paint: np.ndarray) -> tuple[float, np.ndarray]:
        j, g = self.centres[k]
        p = paint.copy()
        free = np.ones(12, dtype=bool)
        free[p[p >= 0]] = False
        score = 0.0
        for jj, gg in zip(j, g):
            if p[gg] < 0:
                c = int(np.argmax(np.where(free, e[jj], -np.inf)))
                p[gg], free[c] = c, False
            score += float(e[jj, p[gg]])
        return score, p

    def search(self, evid: list[np.ndarray], anchor: int) -> list[tuple[float, list[int], np.ndarray]]:
        n = len(evid)
        s0, p0 = self._extend(evid[anchor], 0, np.full(12, -1, dtype=np.int64))
        beams = [(s0, {anchor: 0}, p0)]
        for i in [i for i in range(n) if i != anchor]:
            nxt = []
            for score, frames, paint in beams:
                used = {k // 5 for k in frames.values()}
                for k in range(60):
                    if k // 5 not in used:
                        gain, p2 = self._extend(evid[i], k, paint)
                        nxt.append((score + gain, {**frames, i: k}, p2))
            nxt.sort(key=lambda x: -x[0])
            beams = nxt[:BEAM]
        return sorted((self._refine(evid, [b[1][i] for i in range(n)], anchor) for b in beams[:4]), key=lambda h: -h[0])

    def _refine(self, evid: list[np.ndarray], frames: list[int], anchor: int) -> tuple[float, list[int], np.ndarray]:
        paint = None
        for _ in range(4):
            cost = np.zeros((12, 12))
            for e, k in zip(evid, frames):
                j, g = self.centres[k]
                cost[g] += e[j]
            rows, cols = linear_sum_assignment(-cost)
            paint = np.empty(12, dtype=np.int64)
            paint[rows] = cols
            by_face = np.array([[self.centre_score(e, k, paint) for k in range(60)] for e in evid]).reshape(len(evid), 12, 5)
            best_t, score_f = by_face.argmax(2), by_face.max(2)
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
        return sum(self.centre_score(e, k, paint) for e, k in zip(evid, frames)), frames, paint

    def held(self, frames: list[int], paint: np.ndarray) -> tuple[list[int], np.ndarray]:
        best = None
        for r in range(60):
            p2 = np.empty(12, dtype=np.int64)
            p2[self.face_of[r]] = paint
            key = (-int((p2 == np.arange(12)).sum()), tuple(p2.tolist()))
            if best is None or key < best[0]:
                best = (key, r, p2)
        _, r, p2 = best
        return [int(self.act[r, k]) for k in frames], p2


@dataclass
class Answer:
    frames: list[int]                # per photo face * 5 + turn
    paint: np.ndarray
    decode: MegaminxDecode
    margin: float


class MegaminxVision(Vision):
    key = "megaminx"
    grow = 2.4

    def __init__(self, device: str | None = None) -> None:
        super().__init__(device)
        self.layout = load_layout()
        self.geom = face_geometry(self.layout)
        self.fit = Fitting(self.layout, self.geom)

    def make(self, name: str) -> nn.Module:
        return HeatmapNet(1) if name == "locator" else PositionReader(self.geom.n, classes=N_CLASSES)

    def peaks(self, logits):
        return midpoints(logits, 5)

    def accept(self, refined: np.ndarray, quad: np.ndarray) -> bool:
        return bool(np.linalg.norm(refined[:, None] - quad[None], axis=2).min(1).max() < 0.3 * quad_side(quad))

    def locate(self, image: np.ndarray, passes: int = 2) -> tuple[np.ndarray, float]:
        points, confidence = super().locate(image, passes)
        return picture_order(points), confidence

    def cut(self, image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        crops = self.geom.crops(image, face_pose(points, w, h), CROP)
        return crops, warp(image, plane_homography(points, CONTEXT, CONTEXT_HALF), CONTEXT)

    def read(self, image: np.ndarray, points: np.ndarray, looks: int = 3) -> np.ndarray:
        """(66, 13) probabilities for the face whose corners are ``points`` (picture order)."""
        model = self.need("reader")
        cr, cx = self.batch(image, points, self.cut, looks, FACE_PX)
        return model.probabilities(self.run(model, cr, cx)).mean(0).cpu().numpy().astype(np.float64)

    def find(self, readings: list[np.ndarray]) -> Answer:
        evid = [evidence(r) for r in readings]
        seen: dict[tuple, tuple[float, list[int], np.ndarray]] = {}
        for a in range(len(evid)):
            for score, frames, paint in self.fit.search(evid, a)[:2]:
                held, p2 = self.fit.held(frames, paint)
                key = tuple(held) + tuple(p2.tolist())
                if key not in seen or seen[key][0] < score:
                    seen[key] = (score, held, p2)
        tried = []
        for _, frames, paint in sorted(seen.values(), key=lambda h: -h[0])[:CANDIDATES]:
            d = decode_logp(assemble(evid, frames, self.geom, self.layout.n_positions)[:, paint], self.layout)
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
        return Answer(frames, paint, d, float(d.loglik - max(others)) if others else float("inf"))

    def flatten(self, image: np.ndarray, points: np.ndarray, size: int = 448, half: float = 1.25) -> tuple[np.ndarray, np.ndarray]:
        """The face flattened in the read frame, and where its 66 positions' centres appear in it."""
        from scanner.vision import prepare_photo

        image, points = prepare_photo(image, np.asarray(points, dtype=np.float64), FACE_PX)
        h, w = image.shape[:2]
        H = plane_homography(points, size, half)
        flat = warp(image, H, size)
        px = face_pose(points, w, h).project(self.geom.centre)
        q = np.c_[px, np.ones(len(px))] @ np.linalg.inv(H).T
        return flat, q[:, :2] / q[:, 2:3]


_ = torch
