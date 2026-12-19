"""Six face-on photos of a Curvy Copter Plus in, the decoded state out.

**What fixes the camera.** A jumble can carry most pieces anywhere, but the edge pieces only spin about their own
axes, so the four edge midpoints of a face never move: the locator finds them (one heatmap, the four strongest
peaks) and the camera's pose follows. They look the same every quarter turn, so they are put in picture order (the
highest first, then clockwise) and a photo is read in a frame turned by whole quarter turns: ``position_of[face,
turn]``. Every face, each way up, shows the same 160 positions (16 flat, 144 tilted out by a jumble).

**Which face, which way up** comes from the edges: each has its own two colours, so each (face, turn) a photo could
be gets a quick score, the six photos are given the six faces (720 ways), and the best few are decoded in full.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scanner.colours import PRIOR, ColourLayout
from scanner.vision import (EMPTY, FaceGeometry, HeatmapNet, PositionReader, Vision, assemble, evidence, face_pose, plane_homography,
                            prepare_photo, quad_side, warp)

from .decode import CurvyDecode, decode_logp, program
from .layout import CurvyLayout, load_layout

FACE_KEYPOINTS = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])    # top, right, bottom, left
CROP, CONTEXT, CONTEXT_HALF = 64, 128, 1.7
DOUBT_NATS = 10.0
CANDIDATES = 6
FACE_PX = 460.0
ALTERNATIVES = 3
PERMS = np.array(list(itertools.permutations(range(6))), dtype=np.int64)       # photo i shows face PERMS[k, i]


def _key(c: np.ndarray, n: np.ndarray) -> tuple:
    return tuple(np.round(np.r_[c * 50, n * 1000]).astype(int).tolist())


def frame_rows(layout: CurvyLayout, face: int, turn: int) -> np.ndarray:
    """Rows right, up, normal of a face's frame turned so that its keypoint ``turn`` is at the top."""
    n = layout.face_rows[face, 2]
    up = layout.face_keypoints[face, turn] - n
    up = up / np.linalg.norm(up)
    return np.array([np.cross(up, n), up, n])


def face_geometry(lay: CurvyLayout) -> FaceGeometry:
    sel0 = np.nonzero(lay.normal @ lay.face_rows[0, 2] >= lay.face_min_cos - 1e-9)[0]
    r0 = frame_rows(lay, 0, 0)
    c0, n0 = lay.centre[sel0] @ r0.T - np.array([0.0, 0.0, 1.0]), lay.normal[sel0] @ r0.T
    order = sorted(range(len(sel0)), key=lambda j: (n0[j, 2] < 0.999, -round(n0[j, 2], 3), -round(c0[j, 1], 3), round(c0[j, 0], 3)))
    sel0, centre, normal = sel0[order], c0[order], n0[order]
    keys = [_key(centre[j], normal[j]) for j in range(len(sel0))]
    position_of = np.zeros((6, 4, len(sel0)), dtype=np.int64)
    for f in range(6):
        sel = np.nonzero(lay.normal @ lay.face_rows[f, 2] >= lay.face_min_cos - 1e-9)[0]
        for t in range(4):
            r = frame_rows(lay, f, t)
            c, nn_ = lay.centre[sel] @ r.T - np.array([0.0, 0.0, 1.0]), lay.normal[sel] @ r.T
            where = {_key(c[j], nn_[j]): int(sel[j]) for j in range(len(sel))}
            position_of[f, t] = [where[k] for k in keys]
    return FaceGeometry.build(centre, normal, [lay.polygons[p] for p in sel0], 0.85, 0.06, 0.16, position_of)


def picture_order(points: np.ndarray) -> np.ndarray:
    """Four keypoints in picture order: the highest in the picture first, then clockwise."""
    p = np.asarray(points, dtype=np.float64)
    c = p.mean(0)
    return p[np.argsort(np.mod(np.arctan2(p[:, 0] - c[0], -(p[:, 1] - c[1])) + np.pi / 4, 2 * np.pi))]


def midpoints(logits: torch.Tensor, k: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """The k strongest heatmap peaks at least 3 pixels apart (B, k, 2), refined by the centre of mass of the 5x5
    round each, and their heights (B, k)."""
    b, _, h, w = logits.shape
    heat = logits.float().sigmoid()[:, 0]
    peak = (heat == F.max_pool2d(heat[:, None], 3, 1, 1)[:, 0]) * heat
    cand_s, cand_i = peak.flatten(1).topk(min(4 * k, h * w), dim=1)
    cy, cx = (cand_i // w).float(), (cand_i % w).float()
    keep = torch.zeros_like(cand_s, dtype=torch.bool)
    for j in range(cand_s.shape[1]):
        near = ((cy[:, :j] - cy[:, j:j + 1]) ** 2 + (cx[:, :j] - cx[:, j:j + 1]) ** 2 < 9.0) & keep[:, :j]
        keep[:, j] = ~near.any(1) & (keep[:, :j].sum(1) < k)
    order = torch.argsort((~keep).float() * 2 - cand_s, dim=1, stable=True)[:, :k]
    score, idx = cand_s.gather(1, order), cand_i.gather(1, order)
    ys, xs = idx // w, idx % w
    r = 2
    pad = F.pad(heat, (r, r, r, r))
    dy = torch.arange(-r, r + 1, device=logits.device)
    win_y = (ys[..., None, None] + r + dy.view(1, 1, -1, 1)).clamp(0, h + 2 * r - 1)
    win_x = (xs[..., None, None] + r + dy.view(1, 1, 1, -1)).clamp(0, w + 2 * r - 1)
    win = pad[torch.arange(b, device=logits.device).view(b, 1, 1, 1), win_y, win_x]
    win = win * (win >= 0.25 * win.amax((2, 3), keepdim=True))
    m = win.sum((2, 3)).clamp_min(1e-8)
    x = (xs.float() + 0.5 + (win * dy.view(1, 1, 1, -1)).sum((2, 3)) / m) / w
    y = (ys.float() + 0.5 + (win * dy.view(1, 1, -1, 1)).sum((2, 3)) / m) / h
    return torch.stack([x, y], -1), score


@dataclass
class Answer:
    faces: tuple[int, ...]           # per photo the face (U D F B R L)
    turns: tuple[int, ...]           # ... and its quarter turn
    decode: CurvyDecode
    margin: float
    colours: ColourLayout
    alternatives: list[tuple[ColourLayout, float]] = field(default_factory=list)


class CurvyVision(Vision):
    key = "curvy"
    grow = 2.6                       # the midpoints span half the puzzle; jumbled pieces reach further

    def __init__(self, device: str | None = None) -> None:
        super().__init__(device)
        self.layout = load_layout()
        self.geom = face_geometry(self.layout)
        prog = program(self.layout)
        edge = prog.var_group < len(prog.edges)
        self._edge = (prog.var_group[edge], prog.var_pos[edge], prog.var_col[edge], prog.mask[edge])
        self._inverse = np.full((6, 4, self.layout.n_positions + 1), -1, dtype=np.int64)
        for f in range(6):
            for t in range(4):
                self._inverse[f, t, self.geom.position_of[f, t]] = np.arange(self.geom.n)

    def make(self, name: str) -> nn.Module:
        return HeatmapNet(1) if name == "locator" else PositionReader(self.geom.n)

    def peaks(self, logits):
        return midpoints(logits)

    def accept(self, refined: np.ndarray, quad: np.ndarray) -> bool:
        return bool(np.linalg.norm(refined[:, None] - quad[None], axis=2).min(1).max() < 0.3 * quad_side(quad))

    def locate(self, image: np.ndarray, passes: int = 2) -> tuple[np.ndarray, float]:
        points, confidence = super().locate(image, passes)
        return picture_order(points), confidence

    def cut(self, image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        crops = self.geom.crops(image, face_pose(FACE_KEYPOINTS, points, w, h, robust=True), CROP)
        return crops, warp(image, plane_homography(FACE_KEYPOINTS, points, CONTEXT, CONTEXT_HALF), CONTEXT)

    def read(self, image: np.ndarray, points: np.ndarray, looks: int = 3) -> np.ndarray:
        """(160, 8) probabilities for the face whose midpoints are ``points`` (in the frame's order)."""
        model = self.need("reader")
        cr, cx = self.batch(image, points, self.cut, looks, FACE_PX / np.sqrt(2))
        which = torch.arange(self.geom.n, device=self.device)[None].expand(cr.shape[0], -1)
        return model.probabilities(self.run(model, cr, cx, which)).mean(0).cpu().numpy().astype(np.float64)

    def assemble(self, evid, faces, turns) -> np.ndarray:
        return assemble(evid, [self.geom.position_of[f, t] for f, t in zip(faces, turns)], self.layout.n_positions)

    def face_scores(self, evid: list[np.ndarray]) -> np.ndarray:
        """(photo, face, turn): how well each photo fits each face's edges, each way up (nats)."""
        group, pos, col, mask = self._edge
        n_edges = int(group.max()) + 1
        e = np.stack(evid)
        out = np.zeros((len(evid), 6, 4))
        for f in range(6):
            for t in range(4):
                j = self._inverse[f, t][pos]
                ok = mask & (j >= 0)
                jj = np.where(ok, j, 0)
                gain = np.where(ok[None], e[:, jj, col] - e[:, jj, EMPTY], 0.0).sum(2)
                out[:, f, t] = np.stack([gain[:, group == g].max(1) for g in range(n_edges)], 1).sum(1)
        return out

    def _ranked(self, scores: np.ndarray, top: int):
        best_t, best = scores.argmax(2), scores.max(2)
        total = best[np.arange(6)[None], PERMS].sum(1)
        return [(float(total[k]), tuple(int(f) for f in PERMS[k]), tuple(int(best_t[i, PERMS[k, i]]) for i in range(6)))
                for k in np.argsort(-total)[:top]]

    def relaxed(self, evid, faces, turns) -> float:
        """An upper bound on a face assignment's log-likelihood: every piece in its best poses, overlaps ignored."""
        prog = program(self.layout)
        logp = self.assemble(evid, faces, turns)
        score = prog.scores(logp)
        total = float(logp[:, EMPTY].sum())
        for g, d in enumerate(prog.demand):
            total += float(np.sort(score[prog.var_group == g])[-int(d):].sum())
        return total

    def _turn_options(self, evid, scores, faces, turns, keep: int, slack: float = 4.0, limit: int = 256):
        """The best ways up for one face assignment: a photo whose edges show its turn keeps it; others try what their
        edges allow."""
        choices = []
        for i, f in enumerate(faces):
            row = scores[i, f]
            choices.append([int(t) for t in np.argsort(-row) if row[t] >= row.max() - slack])
        combos = list(itertools.product(*choices))
        if len(combos) > limit:
            cur = list(turns)
            for _ in range(2):
                for i in range(6):
                    cur[i] = max(choices[i], key=lambda t: self.relaxed(evid, faces, tuple(cur[:i] + [t] + cur[i + 1:])))
            combos = [tuple(cur)]
        return sorted(((self.relaxed(evid, faces, c), c) for c in combos), key=lambda x: -x[0])[:keep]

    def _decode_layout(self, readings, cl: ColourLayout, candidates: int) -> tuple[Answer, float]:
        evid = [cl.model_columns(evidence(r)) for r in readings]
        scores = self.face_scores(evid)
        ranked = self._ranked(scores, candidates)
        options = [(bound, faces, t) for _, faces, turns in ranked for bound, t in self._turn_options(evid, scores, faces, turns, keep=3)]
        options.sort(key=lambda x: -x[0])
        tried = []
        for bound, faces, turns in options[:candidates]:
            if tried and tried[0][2].legal and bound < tried[0][2].loglik:
                break                                # an upper bound below the best found
            tried.append((faces, turns, decode_logp(self.assemble(evid, faces, turns), self.layout)))
            tried.sort(key=lambda x: (not x[2].legal, -x[2].loglik))
        faces, turns, d = tried[0]
        others = [x[2].loglik for x in tried[1:] if x[2].observation is not None and d.observation is not None
                  and not np.array_equal(x[2].observation, d.observation)]
        if others:
            margin = float(d.loglik - max(others))
        else:
            mine = next(b for b, f, t in options if (f, t) == (faces, turns))
            rest = [b for b, f, t in options if (f, t) != (faces, turns)]
            margin = float(mine - max(rest)) if rest else float("inf")
        return Answer(faces, turns, d, margin, cl), ranked[0][0]

    def find(self, readings, colours: ColourLayout | None = None, candidates: int = CANDIDATES) -> Answer:
        layouts = self.layout.colour_layouts
        if colours is not None:
            return self._decode_layout(readings, colours, candidates)[0]
        usual, usual_quick = self._decode_layout(readings, layouts[0], candidates)
        quick = sorted(((self._ranked(self.face_scores([cl.model_columns(evidence(r)) for r in readings]), 1)[0][0] - PRIOR[cl.kind], cl)
                        for cl in layouts[1:]), key=lambda q: -q[0])
        alternatives = []
        for q, cl in quick[:ALTERNATIVES]:
            if q > usual_quick:
                other, _ = self._decode_layout(readings, cl, max(2, candidates // 2))
                gap = other.decode.loglik - PRIOR[cl.kind] - usual.decode.loglik
                if other.decode.legal and other.margin >= DOUBT_NATS and gap >= DOUBT_NATS:
                    other.margin = float(min(other.margin, gap))
                    other.alternatives = [(layouts[0], float(gap))]
                    return other
                alternatives.append((cl, float(-gap)))
            else:
                alternatives.append((cl, float(usual_quick - q)))
        usual.alternatives = alternatives[:ALTERNATIVES]
        return usual

    def flatten(self, image: np.ndarray, points: np.ndarray, turn: int = 0, size: int = 448, half: float = 1.6):
        """The face flattened upright (its frame turned back by ``turn``), and where its 160 positions appear in it."""
        image, points = prepare_photo(image, np.asarray(points, dtype=np.float64), FACE_PX / np.sqrt(2))
        upright = np.roll(points, turn, axis=0)
        h, w = image.shape[:2]
        hom = plane_homography(FACE_KEYPOINTS, upright, size, half)
        q = np.c_[face_pose(FACE_KEYPOINTS, points, w, h, robust=True).project(self.geom.centre), np.ones(self.geom.n)] @ np.linalg.inv(hom).T
        return warp(image, hom, size), q[:, :2] / q[:, 2:3]
