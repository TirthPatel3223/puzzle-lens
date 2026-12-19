"""Six face-on photos of a Curvy Copter Plus in, the decoded state out.

    vision = CurvyVision()                       # loads data/checkpoints/curvy/{locator,reader}.pt
    points, confidence = vision.locate(photo)    # the face's four edge midpoints, in picture order
    probs = vision.read(photo, points)           # (160, 8): per face position, colour 0-5 / empty / hidden
    result = vision.scan(photos)                 # six photos, any order and any way up -> CurvyScan

**Which face, which way up.** A photo's midpoints say nothing about which face it is or which way up it was
held (the square looks the same every quarter turn). The edges say both: an edge piece never leaves its slot,
and each has its own two colours, so each (face, quarter turn) a photo could be gets a quick score from how
well that face's four edges match what the photo shows there. The six photos are given the six faces
(720 ways, each photo turned its best way), the best few are decoded in full (decode.py), and the most likely
state wins.

**Colour layouts** (scanner.core.colours) are worked out the same way as for the other puzzles: the model's
own first; another layout only when it explains the photos clearly better than the usual one, by its prior.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from scanner.core.colours import DEFAULT_PRIOR, ColourLayout
from scanner.paths import checkpoints_dir
from scanner.vision.common import LOCATOR_INPUT, letterbox, prepare_photo

from ..decode import CurvyDecode, decode_logp, program
from ..layout import EMPTY, N_COLOURS, CurvyLayout, load_layout
from .geometry import (HIDDEN, N_CLASSES, FaceGeometry, cut_crops, face_geometry, face_pose, picture_order, plane_homography, quad_side,
                       rectify)
from .models import MidpointLocator, PositionReader

#: An answer less than this many nats more likely than the next different one is reported as doubtful.
DOUBT_NATS = 10.0
#: Face assignments decoded in full after the quick look at the edges.
CANDIDATES = 6
#: The face is cut out about this many pixels across (between opposite edge midpoints) before reading.
FACE_PX = 460.0
COLOUR_PRIOR = DEFAULT_PRIOR
ALTERNATIVES = 3
PERMS = np.array(list(itertools.permutations(range(6))), dtype=np.int64)       # (720, 6): photo i shows face PERMS[k, i]


@dataclass
class CurvyScan:
    decode: CurvyDecode
    #: Per photo the face it shows (index into layout faces: U D F B R L) and its quarter turn.
    faces: tuple[int, ...]
    turns: tuple[int, ...]
    #: Per photo the four midpoints in the order the photo was read (its face keypoint ``turn`` first).
    points: list[np.ndarray]
    locate_confidence: list[float]
    #: Per photo (160, 8) probabilities, in its frame.
    readings: list[np.ndarray] = field(repr=False, default_factory=list)
    margin: float = float("inf")
    colours: ColourLayout = field(default_factory=ColourLayout.default)
    alternatives: list[tuple[ColourLayout, float]] = field(default_factory=list)

    def evidence(self) -> list[np.ndarray]:
        return [self.colours.model_columns(evidence(r)) for r in self.readings]

    @property
    def doubtful(self) -> bool:
        return self.margin < DOUBT_NATS


def evidence(probs: np.ndarray) -> np.ndarray:
    """A reading (160, 8) as log-likelihoods over (colour 0-5, empty) per face position (160, 7). A hidden
    sticker is there, colour unknown."""
    p = np.asarray(probs, dtype=np.float64)
    out = np.empty((len(p), N_COLOURS + 1))
    out[:, :N_COLOURS] = p[:, :N_COLOURS] + p[:, HIDDEN:HIDDEN + 1] / N_COLOURS
    out[:, EMPTY] = p[:, EMPTY]
    return np.log(np.clip(out, 1e-9, 1.0))


def assemble(evid: list[np.ndarray], faces: tuple[int, ...], turns: tuple[int, ...], geom: FaceGeometry, n_positions: int) -> np.ndarray:
    """Per puzzle position, log-probabilities over (colour 0-5, empty) from every photo that shows it."""
    logp = np.zeros((n_positions, N_COLOURS + 1))
    for e, f, t in zip(evid, faces, turns):
        np.add.at(logp, geom.position_of[f, t], e)
    m = logp.max(1, keepdims=True)
    return logp - (m + np.log(np.exp(logp - m).sum(1, keepdims=True)))


@dataclass
class _Answer:
    faces: tuple[int, ...]
    turns: tuple[int, ...]
    decode: CurvyDecode
    margin: float
    colours: ColourLayout
    alternatives: list[tuple[ColourLayout, float]] = field(default_factory=list)


class CurvyVision:
    def __init__(self, checkpoints: Path | None = None, device: str | None = None) -> None:
        self.dir = Path(checkpoints or checkpoints_dir("curvy"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.layout: CurvyLayout = load_layout()
        self.geom = face_geometry(self.layout)
        self.locator: MidpointLocator | None = None
        self.reader: PositionReader | None = None
        self.info: dict[str, dict] = {}
        prog = program(self.layout)
        edge = prog.var_group < len(prog.edges)
        #: The edge variables of the decoder: (group, sticker positions, colours, mask), for the quick face scores.
        self._edge = (prog.var_group[edge], prog.var_pos[edge], prog.var_col[edge], prog.mask[edge])
        #: (6, 4, n_positions): the face position showing each puzzle position in a face's photo turned t, or -1.
        self._inverse = np.full((6, 4, self.layout.n_positions + 1), -1, dtype=np.int64)
        for f in range(6):
            for t in range(4):
                self._inverse[f, t, self.geom.position_of[f, t]] = np.arange(self.geom.n)

    # -- loading --------------------------------------------------------------------------------
    def available(self) -> dict[str, bool]:
        return {"locator": (self.dir / "locator.pt").exists(), "reader": (self.dir / "reader.pt").exists()}

    def load(self) -> "CurvyVision":
        if self.locator is None and (self.dir / "locator.pt").exists():
            ck = torch.load(self.dir / "locator.pt", map_location="cpu", weights_only=False)
            m = MidpointLocator(pretrained=False)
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
            raise RuntimeError(f"No trained {what} in {self.dir}. Train one: python -m scanner.vision.train {what} --puzzle curvy --data <dataset>")
        return model

    # -- the face's edge midpoints ----------------------------------------------------------------
    @torch.no_grad()
    def _points(self, square: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        model = self._need("locator")
        x = torch.from_numpy(square).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            logits = model(x)
        pts, score = MidpointLocator.points(logits)
        return pts[0].cpu().numpy().astype(np.float64) * square.shape[0], score[0].cpu().numpy().astype(np.float64)

    def locate(self, image: np.ndarray, passes: int = 2) -> tuple[np.ndarray, float]:
        """The face's four edge midpoints (4, 2) in pixels, in picture order, and a confidence in 0-1 (the weakest
        peak). The first look is at the whole photo; each further pass looks again, closer, round the face."""
        s = LOCATOR_INPUT
        square, scale, dx, dy = letterbox(image, s)
        pts, score = self._points(square)
        points = (pts - np.array([dx, dy])) / scale
        confidence = float(score.min())
        for _ in range(max(0, passes - 1)):
            lo, hi = points.min(0), points.max(0)
            side = 2.6 * float(max(hi - lo))           # the midpoints span half the puzzle; jumbled pieces reach further
            if side < 8:
                break
            centre = (lo + hi) / 2
            k = s / side
            m = np.array([[k, 0.0, s / 2 - k * centre[0]], [0.0, k, s / 2 - k * centre[1]]])
            window = cv2.warpAffine(image, m, (s, s), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pts, score = self._points(window)
            refined = (pts - m[:, 2]) / k
            # Keep the closer look only if it found the same four points, roughly.
            d = np.linalg.norm(refined[:, None] - points[None], axis=2).min(1)
            if float(score.min()) >= 0.5 * confidence and d.max() < 0.3 * quad_side(points):
                points, confidence = refined, max(confidence, float(score.min()))
        return picture_order(points), confidence

    # -- what a face shows -----------------------------------------------------------------------
    @torch.no_grad()
    def read(self, image: np.ndarray, points: np.ndarray, looks: int = 3, jitter: float = 0.006) -> np.ndarray:
        """(160, 8) probabilities for the face whose midpoints are ``points`` (in the frame's order). The face is cut
        out ``looks`` times with its midpoints nudged a little differently, and the readings are averaged."""
        model = self._need("reader")
        image, points = prepare_photo(image, np.asarray(points, dtype=np.float64), FACE_PX / np.sqrt(2))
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

    # -- six faces -> a state ----------------------------------------------------------------------
    def face_scores(self, evid: list[np.ndarray]) -> np.ndarray:
        """(6 photos, 6 faces, 4 turns): how well each photo's reading fits each face's edges, each way up (nats)."""
        group, pos, col, mask = self._edge
        n_edges = int(group.max()) + 1
        e = np.stack(evid)                                              # (photos, 160, 7)
        out = np.zeros((len(evid), 6, 4))
        for f in range(6):
            for t in range(4):
                j = self._inverse[f, t][pos]                            # (vars, 3) face position of each sticker, -1 unseen
                ok = mask & (j >= 0)
                jj = np.where(ok, j, 0)
                gain = np.where(ok[None], e[:, jj, col] - e[:, jj, EMPTY], 0.0).sum(2)      # (photos, vars)
                best = np.full((len(evid), n_edges), -np.inf)
                for g in range(n_edges):
                    best[:, g] = gain[:, group == g].max(1)
                out[:, f, t] = best.sum(1)
        return out

    def _ranked(self, scores: np.ndarray, top: int) -> list[tuple[float, tuple[int, ...], tuple[int, ...]]]:
        best_t = scores.argmax(2)                                       # (6 photos, 6 faces)
        best = scores.max(2)
        total = best[np.arange(6)[None], PERMS].sum(1)                  # (720,)
        order = np.argsort(-total)[:top]
        return [(float(total[k]), tuple(int(f) for f in PERMS[k]), tuple(int(best_t[i, PERMS[k, i]]) for i in range(6))) for k in order]

    def relaxed(self, evid: list[np.ndarray], faces: tuple[int, ...], turns: tuple[int, ...]) -> float:
        """A quick upper bound on a face assignment's best log-likelihood: every piece in its best poses, all photos
        together, overlaps ignored. It ranks the ways photos could fit together before the full decode."""
        prog = program(self.layout)
        logp = assemble(evid, faces, turns, self.geom, self.layout.n_positions)
        score = prog.scores(logp)
        total = float(logp[:, EMPTY].sum())
        for g, d in enumerate(prog.demand):
            s = score[prog.var_group == g]
            total += float(np.sort(s)[-int(d):].sum())
        return total

    def _turn_options(self, evid: list[np.ndarray], scores: np.ndarray, faces: tuple[int, ...], turns: tuple[int, ...],
                      keep: int, slack: float = 4.0, limit: int = 256) -> list[tuple[float, tuple[int, ...]]]:
        """The best ways up for the photos of one face assignment. A photo whose edges show which way up it is keeps
        that turn; the others (their edges are jumbled out of view) try every turn their edges allow, ranked together."""
        choices = []
        for i, f in enumerate(faces):
            row = scores[i, f]
            choices.append([int(t) for t in np.argsort(-row) if row[t] >= row.max() - slack])
        combos = list(itertools.product(*choices))
        if len(combos) > limit:                       # too many: improve one photo at a time from the edges' choice
            cur = list(turns)
            for _ in range(2):
                for i in range(6):
                    best = max(choices[i], key=lambda t: self.relaxed(evid, faces, tuple(cur[:i] + [t] + cur[i + 1:])))
                    cur[i] = best
            combos = [tuple(cur)]
        ranked = sorted(((self.relaxed(evid, faces, c), c) for c in combos), key=lambda x: -x[0])
        return ranked[:keep]

    def _decode_layout(self, readings: list[np.ndarray], cl: ColourLayout, candidates: int) -> tuple[_Answer, float]:
        """The best state for one colour layout, its margin, and the quick score of its best face assignment."""
        evid = [cl.model_columns(evidence(r)) for r in readings]
        scores = self.face_scores(evid)
        ranked = self._ranked(scores, candidates)
        options = []
        for _, faces, turns in ranked:
            for bound, t in self._turn_options(evid, scores, faces, turns, keep=3):
                options.append((bound, faces, t))
        options.sort(key=lambda x: -x[0])
        tried = []
        for bound, faces, turns in options[:candidates]:
            if tried and tried[0][2].legal and bound < tried[0][2].loglik:
                break                                # an upper bound below the best found: it cannot win
            logp = assemble(evid, faces, turns, self.geom, self.layout.n_positions)
            tried.append((faces, turns, decode_logp(logp, self.layout), logp))
            tried.sort(key=lambda x: (not x[2].legal, -x[2].loglik))
        faces, turns, d, logp = tried[0]
        # The margin says how sure the photos' fit is: against the next different state another face assignment
        # decodes to, or (when no other was decoded) the next assignment's relaxed bound against this one's. Doubt
        # about single stickers is shown per sticker (the decoder's confidence), not here.
        others = [x[2].loglik for x in tried[1:] if x[2].observation is not None and d.observation is not None
                  and not np.array_equal(x[2].observation, d.observation)]
        if others:
            margin = float(d.loglik - max(others))
        else:
            mine = next(b for b, f, t in options if (f, t) == (faces, turns))
            rest = [b for b, f, t in options if (f, t) != (faces, turns)]
            margin = float(mine - max(rest)) if rest else float("inf")
        return _Answer(faces, turns, d, margin, cl), ranked[0][0]

    def find(self, readings: list[np.ndarray], colours: ColourLayout | None = None, candidates: int = CANDIDATES) -> _Answer:
        layouts = self.layout.colour_layouts
        if colours is not None:
            ans, _ = self._decode_layout(readings, colours, candidates)
            return ans
        usual, usual_quick = self._decode_layout(readings, layouts[0], candidates)
        # Other layouts: the quick edge score first; only those that beat the usual one's by their prior are decoded.
        quick = []
        for cl in layouts[1:]:
            evid = [cl.model_columns(evidence(r)) for r in readings]
            quick.append((self._ranked(self.face_scores(evid), 1)[0][0] - COLOUR_PRIOR[cl.kind], cl))
        quick.sort(key=lambda q: -q[0])
        alternatives = []
        for q, cl in quick[:ALTERNATIVES]:
            if q > usual_quick:
                other, _ = self._decode_layout(readings, cl, max(2, candidates // 2))
                gap = other.decode.loglik - COLOUR_PRIOR[cl.kind] - usual.decode.loglik
                if other.decode.legal and other.margin >= DOUBT_NATS and gap >= DOUBT_NATS:
                    other.margin = float(min(other.margin, gap))
                    other.alternatives = [(layouts[0], float(gap))]
                    return other
                alternatives.append((cl, float(-gap)))
            else:
                alternatives.append((cl, float(usual_quick - q)))
        usual.alternatives = alternatives[:ALTERNATIVES]
        return usual

    def scan(self, images: list[np.ndarray], points: list[np.ndarray] | None = None, colours: ColourLayout | None = None) -> CurvyScan:
        """Six photos, one of each face in any order and any way up -> the state they show."""
        if len(images) != 6:
            raise ValueError("a scan is six photos, one of each face")
        confidence = [1.0] * 6
        if points is None:
            located = [self.locate(im) for im in images]
            points = [p for p, _ in located]
            confidence = [c for _, c in located]
        points = [picture_order(np.asarray(p, dtype=np.float64)) for p in points]
        readings = [self.read(im, p) for im, p in zip(images, points)]
        ans = self.find(readings, colours)
        return CurvyScan(ans.decode, ans.faces, ans.turns, points, confidence, readings, ans.margin, ans.colours, ans.alternatives)

    # -- for showing -------------------------------------------------------------------------------
    def flatten(self, image: np.ndarray, points: np.ndarray, turn: int = 0, size: int = 448, half: float = 1.6) -> tuple[np.ndarray, np.ndarray]:
        """The face flattened, upright (its frame turned back by ``turn``), and where its 160 positions appear in it."""
        image, points = prepare_photo(image, np.asarray(points, dtype=np.float64), FACE_PX / np.sqrt(2))
        upright = np.roll(points, turn, axis=0)          # the face's own top midpoint first
        h, w = image.shape[:2]
        pose = face_pose(points, w, h)
        flat = rectify(image, upright, size, half)
        # Points in the read frame, drawn in the upright flattening.
        px = pose.project(self.geom.centre)
        back = np.linalg.inv(plane_homography(upright, size, half))
        q = np.c_[px, np.ones(len(px))] @ back.T
        return flat, q[:, :2] / q[:, 2:3]


assert N_CLASSES == HIDDEN + 1
