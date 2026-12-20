"""Six face-on photos of a Tangram Cube Extreme in, a decoded legal state out.

**Face-on**, because straight down the diagonal a sticker a 60° turn has tilted out looks just like the flat one in
its place; face-on the tilted one is seen at 48°, elsewhere. A face is the middle layer's (it never changes shape),
in a frame turned so the face's turning corner (which only twists in place) is at the bottom-right: the locator finds
the corners in that order, so it also says which way up the photo is. Every face shows the same 29 positions (11
flat, 18 turned out); from the four corners and an assumed lens the camera's pose is solved, and each position is cut
out as a square in its own sticker's plane.

**Which face and which colour layout** are found together: every (layout, way of giving the photos the faces) is
scored by a batched assignment of pieces to cells with an upper bound (``FaceSearch``), and the best few are checked
for reachability. Six assignments always fit equally well (the cuts' symmetries); only one is reachable with the core
fixed. If the result is unclear, photos are retried turned, in case the locator took the wrong turning corner.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from scanner.colours import PRIOR, ColourLayout
from scanner.vision import (EMPTY, FaceGeometry, HeatmapNet, PositionReader, Vision, assemble, evidence, face_pose, plane_homography,
                            prepare_photo, warp)

from .decode import TangramDecode, assign_logp, decode_logp, reachable, tables
from .layout import N_COLOURS, TangramLayout, load_layout

FACE_CORNERS = np.array([[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]])
CROP, CONTEXT, CONTEXT_HALF = 72, 128, 1.5
DOUBT_NATS = 10.0
CANDIDATES = 36
FACE_PX = 520.0
ALTERNATIVES = 3
PERMS = np.array(list(itertools.permutations(range(6))), dtype=np.int64)   # PERMS[k, f]: the photo shown as face f
_NONE = -1e6


def _key(v: np.ndarray) -> tuple:
    return tuple(np.round(v, 4) + 0.0)


def face_geometry(lay: TangramLayout) -> FaceGeometry:
    rows = lay.face_rows
    per_face = []
    for f in range(6):
        r = rows[f]
        sel = np.nonzero(lay.normal @ r[2] >= lay.face_min_cos - 1e-9)[0]
        per_face.append((sel, lay.centre[sel] @ r.T - np.array([0.0, 0.0, 1.0]), lay.normal[sel] @ r.T,
                         [lay.polygons[p] @ r.T - np.array([0.0, 0.0, 1.0]) for p in sel]))
    sel0, c0, n0, polys0 = per_face[0]
    # Face 0's positions in a fixed order: flat ones first, then top to bottom, left to right.
    order = sorted(range(len(sel0)), key=lambda j: (n0[j, 2] < 0.999, -round(c0[j, 1], 3), round(c0[j, 0], 3), round(c0[j, 2], 3)))
    centre, normal = c0[order], n0[order]
    key0 = [(_key(centre[j]), _key(normal[j])) for j in range(len(order))]
    position_of = np.zeros((6, len(order)), dtype=np.int64)
    for f, (sel, c, n, _) in enumerate(per_face):
        where = {(_key(c[j]), _key(n[j])): int(sel[j]) for j in range(len(sel))}
        position_of[f] = [where[k] for k in key0]
    return FaceGeometry.build(centre, normal, [polys0[k] for k in order], 0.8, 0.05, 0.2, position_of)


@dataclass
class Candidate:
    score: float          # log-likelihood of the best arrangement minus the layout's prior
    loglik: float
    layout: int           # index into the layouts searched
    faces: tuple[int, ...]


def _runs(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.unique(keys, return_index=True)


def _sorted_runs(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(keys, kind="stable")
    uniq, start = np.unique(keys[order], return_index=True)
    return order, start, uniq


class FaceSearch:
    """Scores every (colour layout, face assignment) pair at once: the readings are assembled for all 720 assignments,
    a layout only relabels colours, and one-colour pieces' best fits are computed once per colour. Exact assignments
    are done in order of an upper bound until no remaining candidate can enter the top ones."""

    def __init__(self, layout: TangramLayout, geom: FaceGeometry) -> None:
        self.layout, self.geom = layout, geom
        t = tables(layout)
        n = self.n = len(t.movable)
        ap, rc = t.assign_placements, t.assign_rc
        piece_row = {p: i for i, p in enumerate(t.movable)}
        single_piece = np.array([len(layout.piece_colours[p]) == 1 for p in t.movable])
        sp = sorted((j for j in ap if single_piece[piece_row[int(t.piece[j])]]), key=lambda j: int(rc[np.searchsorted(ap, j)]))
        sp = np.array(sp, dtype=np.int64)
        self.s_groups, self.s_start = np.unique(rc[np.searchsorted(ap, sp)], return_index=True)
        self.s_pos = t.pos[sp, 0]
        self.s_colour = np.array([layout.piece_colours[t.movable[g // n]][0] for g in self.s_groups])
        self.s_row, self.s_col = self.s_groups // n, self.s_groups % n
        mp = sorted((j for j in ap if not single_piece[piece_row[int(t.piece[j])]]), key=lambda j: int(rc[np.searchsorted(ap, j)]))
        mp = np.array(mp, dtype=np.int64)
        self.m_groups, self.m_start = np.unique(rc[np.searchsorted(ap, mp)], return_index=True)
        self.m_pos = np.where(t.mask[mp], t.pos[mp], layout.n_positions)
        self.m_col = t.col[mp]
        self.m_row, self.m_col_of_group = self.m_groups // n, self.m_groups % n
        self.s_by_row = _runs(self.s_row)
        self.s_row_colour = np.array([layout.piece_colours[t.movable[r]][0] for r in self.s_by_row[0]])
        self.m_by_row = _runs(self.m_row)
        self.s_by_col = _sorted_runs(self.s_col)
        self.m_by_col = _sorted_runs(self.m_col_of_group)

    def _assembled(self, evid: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Per face assignment: B (720, positions, 6) = log P(colour) - log P(empty) in the cube's colours, base (720,)."""
        npos = self.layout.n_positions
        es = np.stack(evid)
        s = np.zeros((6, 6, npos, N_COLOURS + 1))
        for f in range(6):
            s[f][:, self.geom.position_of[f], :] = es
        a = s[0, PERMS[:, 0]]
        for f in range(1, 6):
            a = a + s[f, PERMS[:, f]]
        m = a.max(2, keepdims=True)
        a = a - (m + np.log(np.exp(a - m).sum(2, keepdims=True)))
        return a[:, :, :N_COLOURS] - a[:, :, EMPTY:EMPTY + 1], a[:, :, EMPTY].sum(1)

    def rank(self, evid: list[np.ndarray], layouts: list[ColourLayout], prior: list[float], top: int = 36) -> tuple[list[Candidate], float]:
        """The ``top`` best candidates, best first, and an upper bound on every other one's score."""
        n = self.n
        b, base = self._assembled(evid)
        P = len(PERMS)
        bt = np.zeros((self.layout.n_positions + 1, N_COLOURS, P))
        bt[:-1] = b.transpose(1, 2, 0)
        g_all = np.maximum.reduceat(bt[self.s_pos], self.s_start, axis=0)
        ns = len(self.s_groups)
        order_s, starts_s, cells_s = self.s_by_col
        order_m, starts_m, cells_m = self.m_by_col
        row_best = np.maximum.reduceat(g_all, self.s_by_row[1], axis=0)
        row_by = np.zeros((N_COLOURS, N_COLOURS, P))
        for c in range(N_COLOURS):
            row_by[c] = row_best[self.s_row_colour == c].sum(0)
        bounds, per_layout = [], []
        for li, lay in enumerate(layouts):
            paint = np.array(lay.paint)
            gs = g_all[np.arange(ns), paint[self.s_colour]]
            gm = np.maximum.reduceat(bt[self.m_pos, paint[self.m_col]].sum(1), self.m_start, axis=0)
            row_sum = row_by[np.arange(N_COLOURS), paint].sum(0) + np.maximum.reduceat(gm, self.m_by_row[1], axis=0).sum(0)
            col_max = np.full((n, P), _NONE)
            col_max[cells_s] = np.maximum.reduceat(gs[order_s], starts_s, axis=0)
            col_max[cells_m] = np.maximum(col_max[cells_m], np.maximum.reduceat(gm[order_m], starts_m, axis=0))
            bounds.append(base + np.minimum(row_sum, col_max.sum(0)) - prior[li])
            per_layout.append((gs, gm))
        ub = np.concatenate(bounds)
        found: list[tuple[float, int, int]] = []
        kth, rest = -np.inf, -np.inf
        for i in np.argsort(-ub, kind="stable"):
            if len(found) >= top and ub[i] <= kth:
                rest = float(ub[i])
                break
            li, pi = divmod(int(i), P)
            gs, gm = per_layout[li]
            dense = np.full(n * n, _NONE)
            dense[self.s_groups] = gs[:, pi]
            dense[self.m_groups] = gm[:, pi]
            mat = dense.reshape(n, n)
            r, c = linear_sum_assignment(-mat)
            found.append((float(base[pi] + mat[r, c].sum()) - prior[li], li, pi))
            if len(found) >= top:
                found.sort(key=lambda x: -x[0])
                del found[top:]
                kth = found[-1][0]
        found.sort(key=lambda x: -x[0])
        return [Candidate(s, s + prior[li], li, tuple(int(f) for f in np.argsort(PERMS[pi]))) for s, li, pi in found[:top]], rest

    def arrangement(self, evid: list[np.ndarray], layout: ColourLayout, faces: tuple[int, ...]):
        """One candidate's arrangement (orientation per piece), its log-likelihood, and its assembled log-probabilities."""
        logp = assemble([layout.model_columns(e) for e in evid], [self.geom.position_of[f] for f in faces], self.layout.n_positions)
        orient, ll = assign_logp(logp, self.layout)
        return orient, ll, logp


@dataclass
class FaceAnswer:
    faces: tuple[int, ...]
    decode: TangramDecode
    margin: float
    colours: ColourLayout = field(default_factory=ColourLayout.default)
    alternatives: list[tuple[ColourLayout, float]] = field(default_factory=list)


@dataclass
class TangramScan:
    decode: TangramDecode
    faces: tuple[int, ...]           # index into the layout's faces (+x -x +y -y +z -z) per photo
    quads: list[np.ndarray]
    readings: list[np.ndarray]       # per photo (29, 8) probabilities, in its face's frame
    margin: float
    returned: dict[int, int]         # photos whose corners were turned from what the locator said
    colours: ColourLayout
    alternatives: list[tuple[ColourLayout, float]]

    def evidence(self) -> list[np.ndarray]:
        return [self.colours.model_columns(evidence(r)) for r in self.readings]

    @property
    def doubtful(self) -> bool:
        return self.margin < DOUBT_NATS


class TangramVision(Vision):
    key = "tangram"
    grow = 1.9                      # room for pieces standing out of the face

    def __init__(self, device: str | None = None) -> None:
        super().__init__(device)
        self.layout = load_layout()
        self.geom = face_geometry(self.layout)
        self.search = FaceSearch(self.layout, self.geom)

    def make(self, name: str) -> nn.Module:
        return HeatmapNet(4) if name == "locator" else PositionReader(self.geom.n)

    def cut(self, image: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        crops = self.geom.crops(image, face_pose(FACE_CORNERS, quad, w, h), CROP)
        return crops, warp(image, plane_homography(FACE_CORNERS, quad, CONTEXT, CONTEXT_HALF), CONTEXT)

    def read(self, image: np.ndarray, quad: np.ndarray, looks: int = 3) -> np.ndarray:
        """(29, 8) probabilities for the face inside ``quad`` (face order)."""
        model = self.need("reader")
        cr, cx = self.batch(image, quad, self.cut, looks, FACE_PX)
        return model.probabilities(self.run(model, cr, cx)).mean(0).cpu().numpy().astype(np.float64)

    def other_colours(self, readings: list[np.ndarray], usual: FaceAnswer) -> FaceAnswer:
        """``usual`` (the model's own layout), or another layout's answer when it is legal, clear, and better by its
        prior plus DOUBT_NATS; otherwise the closest ones are only offered."""
        layouts = self.layout.colour_layouts
        anyway = self._find(readings, layouts)
        if (not anyway.colours.is_default and anyway.decode.legal and anyway.margin >= DOUBT_NATS
                and anyway.decode.loglik - PRIOR[anyway.colours.kind] >= usual.decode.loglik + DOUBT_NATS):
            gap = anyway.decode.loglik - PRIOR[anyway.colours.kind] - usual.decode.loglik
            anyway.margin = float(min(anyway.margin, gap))
            if all(not c.is_default for c, _ in anyway.alternatives):
                anyway.alternatives = [(layouts[0], float(gap))] + anyway.alternatives[:ALTERNATIVES - 1]
            return anyway
        others = [(c, d) for c, d in anyway.alternatives if not c.is_default]
        if not anyway.colours.is_default:
            others.insert(0, (anyway.colours, float(usual.decode.loglik - anyway.decode.loglik + PRIOR[anyway.colours.kind])))
        usual.alternatives = others[:ALTERNATIVES]
        return usual

    def _find(self, readings: list[np.ndarray], layouts: list[ColourLayout], candidates: int = CANDIDATES) -> FaceAnswer:
        lay = self.layout
        prior = [0.0 if len(layouts) == 1 else PRIOR[c.kind] for c in layouts]
        evid = [evidence(r) for r in readings]
        top, rest = self.search.rank(evid, layouts, prior, candidates)

        def key(li: int, orient: np.ndarray) -> tuple:
            """The same answer: same layout, same arrangement up to a whole-puzzle turn."""
            return (li, min(tuple(lay.turned(orient, g).tolist()) for g in lay.symmetries))

        looked = []
        for c in top:
            orient, _, _ = self.search.arrangement(evid, layouts[c.layout], c.faces)
            looked.append((c, orient, reachable(orient, lay)))
        best = next((x for x in looked if x[2]), None)

        def full(c) -> TangramDecode:
            return decode_logp(self.search.arrangement(evid, layouts[c.layout], c.faces)[2], lay)

        if best is not None:
            chosen = best[0]
            d = full(chosen)
            score = chosen.score
        else:      # nothing reachable as read: decode the best few in full (with repairs)
            tried, seen = [], set()
            for c, orient, _ in looked:
                k = key(c.layout, orient)
                if k in seen:
                    continue
                seen.add(k)
                tried.append((c, full(c)))
                if len(tried) >= 6:
                    break
            tried.sort(key=lambda t: (not t[1].legal, -(t[1].loglik - (t[0].loglik - t[0].score))))
            chosen, d = tried[0]
            score = d.loglik - (chosen.loglik - chosen.score)
        k0 = key(chosen.layout, d.orient)
        runner = next((c.score for c, o, ok in looked if ok and key(c.layout, o) != k0), None)
        if runner is None:
            runner = max(rest, next((c.score for c, o, _ in looked if key(c.layout, o) != k0), -np.inf))
        alternatives: list[tuple[ColourLayout, float]] = []
        for c, _, _ in looked:
            other = layouts[c.layout]
            if c.layout != chosen.layout and all(other != a for a, _ in alternatives):
                alternatives.append((other, float(score - c.score)))
        return FaceAnswer(tuple(chosen.faces), d, float(score - runner), layouts[chosen.layout], alternatives[:ALTERNATIVES])

    def scan(self, images: list[np.ndarray], quads: list[np.ndarray], colours: ColourLayout | None = None) -> TangramScan:
        quads = [np.asarray(q, dtype=np.float64) for q in quads]
        first_quads = [q.copy() for q in quads]
        readings = [self.read(im, q) for im, q in zip(images, quads)]
        first = list(readings)
        ans = self._find(readings, [colours or self.layout.colour_layouts[0]])
        returned: dict[int, int] = {}
        if colours is None and (not ans.decode.legal or ans.margin < DOUBT_NATS):
            # A cube with other colours than the model's (a DaYan's) reads as unclear here, not because a photo is
            # turned: when another layout clearly explains the photos, take it without trying turned photos (18 reads).
            other = self.other_colours(first, ans)
            if not other.colours.is_default:
                return TangramScan(other.decode, other.faces, quads, readings, other.margin, returned, other.colours, other.alternatives)
        if not ans.decode.legal or ans.margin < DOUBT_NATS:
            # Maybe the locator took the wrong corner for the turning corner: try each photo turned, keep what helps.
            keep = [ans.colours]
            for i in range(6):
                for k in (1, 3, 2):
                    q = np.roll(quads[i], -k, axis=0)
                    trial = readings[:i] + [self.read(images[i], q)] + readings[i + 1:]
                    a2 = self._find(trial, keep)
                    d, d2 = ans.decode, a2.decode
                    if (d2.legal and not d.legal) or (d2.legal == d.legal and d2.loglik > d.loglik + 5.0):
                        quads[i], readings, ans = q, trial, a2
                        returned[int(i)] = k
                        break
                if ans.decode.legal and ans.margin >= DOUBT_NATS:
                    break
        if colours is None:
            # Any other colour layout, on the photos as first read.
            other = self.other_colours(first, ans)
            if not other.colours.is_default:
                ans, readings, quads, returned = other, first, first_quads, {}
            else:
                ans = other
        else:
            anyway = self._find(first, self.layout.colour_layouts)        # still offer the others that fit
            offered = [(anyway.colours, 0.0)] + list(anyway.alternatives)
            ans.alternatives = [(c, float(ans.decode.loglik - (anyway.decode.loglik - d))) for c, d in offered if c != colours][:ALTERNATIVES]
            if all(not c.is_default for c, _ in ans.alternatives) and not colours.is_default:
                ans.alternatives = [(self.layout.colour_layouts[0], 0.0)] + ans.alternatives[:ALTERNATIVES - 1]
        return TangramScan(ans.decode, ans.faces, quads, readings, ans.margin, returned, ans.colours, ans.alternatives)

    def flatten(self, image: np.ndarray, quad: np.ndarray, size: int = 448, half: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
        """The face flattened (turning corner at the bottom-right) and where its 29 positions appear in it."""
        image, quad = prepare_photo(image, np.asarray(quad, dtype=np.float64), face_px=size)
        h, w = image.shape[:2]
        hom = plane_homography(FACE_CORNERS, quad, size, half)
        q = np.c_[face_pose(FACE_CORNERS, quad, w, h).project(self.geom.centre), np.ones(self.geom.n)] @ np.linalg.inv(hom).T
        return warp(image, hom, size), q[:, :2] / q[:, 2:3]
