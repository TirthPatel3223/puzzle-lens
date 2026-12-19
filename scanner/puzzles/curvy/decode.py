"""From what the Curvy Copter Plus shows to the most likely physical state of its 68 pieces.

Two entry points share one decoder, as for the other puzzles:

``decode_exact``  for a hand-edited observation: nothing is changed; what is impossible is reported in words,
                  with the positions involved.
``decode_logp``   for the vision model's per-position log-probabilities: the most likely state.

**Packing the pieces (an integer program).** A jumble moves pieces into places of other shapes, so unlike the
Tangram's cells there is no fixed set of slots to assign pieces to: every piece goes into one of its kind's
poses, no two pieces into one placement, and no two into placements that overlap (``layout.conflicts``). The
evidence for a pose is the sum over its stickers of log P(that colour there) - log P(empty there), so the
log-likelihood of a whole state is a constant plus the sum over pieces, and the best state is a 0/1 linear
program, solved exactly by HiGHS (scipy.optimize.milp), typically in well under a second:

- the 12 edges, each in one of the 6 poses of its own slot (an edge piece never leaves its slot);
- the 8 corners, each in one of the 240 corner poses (a jumble can take one into a small triangle's slot);
- the petals and the small triangles by colour: 4 of each colour (pieces of one colour and kind are alike).

**Legality.** A packed state is physical; whether moves can reach it is another matter.

- *Cube-shaped* states, and *near-cube* ones (cube-shaped but for small triangles twisted in their own slots):
  the only condition is the twist rule. The corners' twists plus the twisted triangles' turns (a small triangle
  is an "inner corner") add up to the solved puzzle's, mod 3; edge flips and every arrangement of corners,
  petals and triangles occur. Measured: the oracle's cube-shape states all keep the sum, and the solver's shape
  walk accepts a twisted triangle exactly when a corner is turned the other way. If it fails, the cheapest
  single piece turned in its place that fixes it (a corner, or a triangle twisted or untwisted) is taken (a
  repair), or the scan is flagged when even that would overrule a confident reading.
- *Jumbled* states: there is no such rule to read off; the solver's shape walk (solver.py ``check``) takes the
  state to the cube shape, which proves the shape reachable, and the twist rule is checked there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .layout import CORNER, EDGE, EMPTY, N_COLOURS, PETAL, TRIANGLE, CurvyLayout, load_layout  # noqa: F401

#: Probability given to the value of a hand-edited position.
_SURE = 1.0 - 1e-9
#: A repair that costs more than this (nats) is not made silently; the scan is flagged instead.
MAX_REPAIR_NATS = 8.0
#: The integer program's time limit, seconds.
TIME_LIMIT = 20.0
#: The UF edge's axis in the edge kind's own frame.
_EDGE_AXIS = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)


@dataclass
class Problem:
    code: str
    message: str
    positions: list[int] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"code": self.code, "message": self.message, "positions": self.positions}


@dataclass
class Correction:
    """A position where the decoded value is not the reader's most likely one."""

    position: int
    read: int
    decoded: int
    probability: float

    def to_json(self) -> dict:
        return {"position": self.position, "read": self.read, "decoded": self.decoded, "probability": round(float(self.probability), 6)}


@dataclass
class CurvyDecode:
    #: The pose of every piece, or None when no packing fits.
    poses: np.ndarray | None
    #: What that state shows (696 values), or None.
    observation: np.ndarray | None
    #: As far as this module can tell: cube-shaped with the right twists, or jumbled (the solver checks those).
    legal: bool
    problems: list[Problem]
    corrections: list[Correction]
    #: Probability the reader gave the decoded value at each position (1 for hand-edited input).
    confidence: np.ndarray
    #: Log-likelihood of the decoded state under the evidence (nats).
    loglik: float
    #: Changes the repair made, in words (empty when none were needed).
    repairs: list[str] = field(default_factory=list)
    cube_shape: bool = False
    #: How legality was established: "twists" (cube shape), "shape walk" (the solver), or "" (not yet).
    checked: str = ""

    def to_json(self) -> dict:
        return {
            "poses": self.poses.tolist() if self.poses is not None else None,
            "observation": self.observation.tolist() if self.observation is not None else None,
            "legal": self.legal,
            "problems": [p.to_json() for p in self.problems],
            "corrections": [c.to_json() for c in self.corrections],
            "confidence": [round(float(x), 4) for x in self.confidence],
            "loglik": round(float(self.loglik), 3),
            "repairs": self.repairs,
            "cubeShape": self.cube_shape,
            "checked": self.checked,
        }


class _Program:
    """The integer program's variables and constraints (they do not depend on the evidence)."""

    def __init__(self, lay: CurvyLayout) -> None:
        self.lay = lay
        kinds = lay.piece_kind
        self.edges = np.nonzero(kinds == EDGE)[0]
        self.corners = np.nonzero(kinds == CORNER)[0]
        # Groups: one per edge and corner piece, then one per colour of petals and of triangles.
        group_pieces: list[list[int]] = [[int(i)] for i in self.edges] + [[int(i)] for i in self.corners]
        group_kind = [EDGE] * len(self.edges) + [CORNER] * len(self.corners)
        group_colour: list[int] = [-1] * len(group_pieces)
        for k in (PETAL, TRIANGLE):
            for c in range(N_COLOURS):
                group_pieces.append([int(i) for i in np.nonzero((kinds == k) & (np.array([p[0] for p in lay.piece_colours]) == c))[0]])
                group_kind.append(k)
                group_colour.append(c)
        self.group_pieces = group_pieces
        self.demand = np.array([len(g) for g in group_pieces], dtype=np.float64)
        slot_axis = {int(i): lay.pose_rotation[lay.home_poses[i]] @ _EDGE_AXIS for i in self.edges}
        var_group, var_pose = [], []
        for g, (pieces, k) in enumerate(zip(group_pieces, group_kind)):
            poses = np.nonzero(lay.pose_kind == k)[0]
            if k == EDGE:
                a = slot_axis[pieces[0]]
                poses = [x for x in poses if (lay.pose_rotation[x] @ _EDGE_AXIS) @ a > 0.999]
            var_group += [g] * len(poses)
            var_pose += list(map(int, poses))
        self.var_group = np.array(var_group, dtype=np.int64)
        self.var_pose = np.array(var_pose, dtype=np.int64)
        nv = len(var_pose)
        # Sticker positions and colours of every variable.
        self.var_pos = lay.pose_positions[self.var_pose]                                       # (nv, 3), -1 padded
        col = np.full(self.var_pos.shape, 0, dtype=np.int64)
        for v in range(nv):
            g = var_group[v]
            colours = lay.piece_colours[group_pieces[g][0]] if group_colour[g] < 0 else (group_colour[g],)
            col[v, : len(colours)] = colours
        self.var_col = col
        self.mask = self.var_pos >= 0
        # Constraints: each group's demand exactly; each placement at most once; conflicting placements not both.
        pl = lay.pose_placement[self.var_pose]
        self.var_placement = pl
        a_eq = sp.csr_matrix((np.ones(nv), (self.var_group, np.arange(nv))), shape=(len(group_pieces), nv))
        rows, cols = [pl], [np.arange(nv)]
        r = lay.n_placements
        by_pl: dict[int, np.ndarray] = {p: np.nonzero(pl == p)[0] for p in np.unique(pl)}
        for p in range(lay.n_placements):
            for q in lay.conflicts[p]:
                if q <= p or p not in by_pl or q not in by_pl:
                    continue
                vs = np.r_[by_pl[p], by_pl[q]]
                rows.append(np.full(len(vs), r))
                cols.append(vs)
                r += 1
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        a_ub = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(r, nv))
        self.constraints = [LinearConstraint(a_eq, self.demand, self.demand), LinearConstraint(a_ub, -np.inf, np.ones(r))]
        self.n_vars = nv
        self.triangles = np.nonzero(kinds == TRIANGLE)[0]

    def scores(self, logp: np.ndarray) -> np.ndarray:
        pos = np.where(self.mask, self.var_pos, 0)
        gain = logp[pos, self.var_col] - logp[pos, EMPTY]
        return np.where(self.mask, gain, 0.0).sum(1)

    def solve(self, score: np.ndarray, forbid: list[np.ndarray] | None = None) -> np.ndarray | None:
        """The best packing as chosen variables, or None. ``forbid``: earlier answers (chosen variable sets) to exclude."""
        cons = list(self.constraints)
        for chosen in forbid or []:
            row = np.zeros(self.n_vars)
            row[chosen] = 1.0
            cons.append(LinearConstraint(row[None], -np.inf, len(chosen) - 1))
        res = milp(-score, integrality=np.ones(self.n_vars), bounds=Bounds(0, 1), constraints=cons,
                   options={"time_limit": TIME_LIMIT, "disp": False})
        if res.x is None:
            return None
        return np.nonzero(res.x > 0.5)[0]

    def poses_of(self, chosen: np.ndarray) -> np.ndarray:
        poses = np.full(self.lay.n_pieces, -1, dtype=np.int64)
        for g, pieces in enumerate(self.group_pieces):
            vs = sorted(int(self.var_pose[v]) for v in chosen if self.var_group[v] == g)
            if len(vs) != len(pieces):
                raise AssertionError("the packing does not fill a group")
            poses[pieces] = vs
        return poses

    def twist_ok(self, poses: np.ndarray) -> bool:
        return self.lay.twists_add_up(poses)


@lru_cache(maxsize=2)
def _program(layout_id: int) -> _Program:
    return _Program(_LAYOUTS[layout_id])


_LAYOUTS: dict[int, CurvyLayout] = {}


def program(layout: CurvyLayout | None = None) -> _Program:
    layout = layout or load_layout()
    _LAYOUTS[id(layout)] = layout
    return _program(id(layout))


def _logp(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0))


def pose_score(lay: CurvyLayout, logp: np.ndarray, piece: int, pose: int) -> float:
    pos = lay.pose_positions[pose]
    return float(sum(logp[p, c] - logp[p, EMPTY] for p, c in zip(pos[pos >= 0], lay.piece_colours[piece])))


def state_loglik(lay: CurvyLayout, logp: np.ndarray, poses: np.ndarray) -> float:
    return float(logp[:, EMPTY].sum()) + sum(pose_score(lay, logp, i, int(x)) for i, x in enumerate(poses))


def _turned_in_place(lay: CurvyLayout, piece: int, pose: int) -> list[int]:
    """The other poses a piece can take without leaving its place: a corner's twists; a small triangle in its home
    slot twisted either way, or a twisted one flat again or twisted the other way."""
    if lay.piece_kind[piece] == CORNER:
        return [y for y in lay.placement_poses[int(lay.pose_placement[pose])] if y != pose]
    if lay.piece_kind[piece] == TRIANGLE:
        tw = lay.twisted_triangles
        slot = tw.get(int(pose), int(lay.pose_placement[pose]))
        if slot not in lay.home_placements:
            return []
        flat = [x for x in lay.placement_poses[slot]]
        return [y for y in flat + [x for x, pl in tw.items() if pl == slot] if y != pose]
    return []


def _twist_repair(prog: _Program, lay: CurvyLayout, logp: np.ndarray, poses: np.ndarray) -> tuple[np.ndarray, float, str] | None:
    """The cheapest single piece turned in its place (a corner twisted, a small triangle twisted or untwisted) that
    makes the twists add up and leaves nothing overlapping."""
    best = None
    for i in np.r_[prog.corners, prog.triangles]:
        x = int(poses[i])
        for y in _turned_in_place(lay, int(i), x):
            p2 = poses.copy()
            p2[i] = y
            if not prog.twist_ok(p2) or lay.check_state(p2):
                continue
            cost = pose_score(lay, logp, int(i), x) - pose_score(lay, logp, int(i), y)
            if best is None or cost < best[1]:
                kind = "turned in its place" if lay.piece_kind[i] == CORNER else ("twisted in its place" if y in lay.twisted_triangles else "flat in its place")
                best = (p2, cost, f"{lay.piece_name(int(i))} {kind}")
    return best


def decode_logp(logp: np.ndarray, layout: CurvyLayout | None = None, max_repair: float = MAX_REPAIR_NATS) -> CurvyDecode:
    """The most likely state under per-position log-probabilities ``logp`` (696, 7): colours 0-5, empty."""
    lay = layout or load_layout()
    prog = program(lay)
    logp = np.asarray(logp, dtype=np.float64)
    if logp.shape != (lay.n_positions, N_COLOURS + 1):
        raise ValueError(f"need ({lay.n_positions}, {N_COLOURS + 1}) log-probabilities, got {logp.shape}")
    chosen = prog.solve(prog.scores(logp))
    if chosen is None:
        return CurvyDecode(None, None, False, [Problem("no-packing", "No arrangement of the pieces fits what the photos show.")], [],
                           np.zeros(lay.n_positions), -np.inf)
    poses = prog.poses_of(chosen)
    problems: list[Problem] = []
    repairs: list[str] = []
    cube = lay.is_cube_shape(poses)
    legal, checked = True, ""
    if lay.is_near_cube(poses):
        checked = "twists"
        if not prog.twist_ok(poses):
            fix = _twist_repair(prog, lay, logp, poses)
            if fix is not None and fix[1] <= max_repair:
                poses, repairs = fix[0], [fix[2]]
            else:
                legal = False
                where = _positions_changed(lay, poses, fix[0]) if fix is not None else []
                problems.append(Problem("twist", "The twists do not add up: one corner, or one small triangle, is turned in its place. "
                                        + (f"The likeliest fix is {fix[2]}; check the marked stickers." if fix else ""), where))
    obs = lay.observe(poses)
    probs = np.exp(logp)
    conf = probs[np.arange(lay.n_positions), obs]
    read = probs.argmax(1)
    corrections = [Correction(int(p), int(read[p]), int(obs[p]), float(conf[p])) for p in np.nonzero(read != obs)[0]]
    return CurvyDecode(poses, obs, legal, problems, corrections, conf, state_loglik(lay, logp, poses), repairs, cube, checked)


def decode_probs(probs: np.ndarray, layout: CurvyLayout | None = None) -> CurvyDecode:
    """``probs`` (696, 7): per position the probability of each colour and of empty."""
    return decode_logp(_logp(probs), layout)


def runner_up(logp: np.ndarray, poses: np.ndarray, layout: CurvyLayout | None = None) -> tuple[np.ndarray, float] | None:
    """The best state that differs from ``poses`` in what it shows, and its log-likelihood (for a margin)."""
    lay = layout or load_layout()
    prog = program(lay)
    score = prog.scores(np.asarray(logp, dtype=np.float64))
    chosen = np.array([v for v in range(prog.n_vars) if _var_matches(prog, lay, v, poses)], dtype=np.int64)
    alt = prog.solve(score, forbid=[chosen])
    if alt is None:
        return None
    p2 = prog.poses_of(alt)
    return p2, state_loglik(lay, logp, p2)


def _var_matches(prog: _Program, lay: CurvyLayout, v: int, poses: np.ndarray) -> bool:
    """Is variable v (a group in a pose) part of the state ``poses``?"""
    return any(int(poses[i]) == int(prog.var_pose[v]) for i in prog.group_pieces[int(prog.var_group[v])])


def _positions_changed(lay: CurvyLayout, a: np.ndarray, b: np.ndarray) -> list[int]:
    return [int(p) for p in np.nonzero(lay.observe(a) != lay.observe(b))[0]]


def exact_logp(observation: np.ndarray, layout: CurvyLayout) -> np.ndarray:
    obs = np.asarray(observation, dtype=np.int64)
    logp = np.full((layout.n_positions, N_COLOURS + 1), np.log((1 - _SURE) / N_COLOURS))
    logp[np.arange(layout.n_positions), obs] = np.log(_SURE)
    return logp


def decode_exact(observation: np.ndarray, layout: CurvyLayout | None = None) -> CurvyDecode:
    """A hand-edited observation (696 values): legal exactly when it is a physical state as given (cube-shaped
    ones also with the corner twists adding up; jumbled ones are checked by the solver's shape walk)."""
    lay = layout or load_layout()
    obs = np.asarray(observation, dtype=np.int64)
    if obs.shape != (lay.n_positions,) or obs.min() < 0 or obs.max() > EMPTY:
        raise ValueError(f"an observation is {lay.n_positions} values, colours 0-5 or {EMPTY} for empty")
    d = decode_logp(exact_logp(obs, lay), lay, max_repair=0.0)
    problems: list[Problem] = []
    names = lay.colour_names
    for c in range(N_COLOURS):
        n = int((obs == c).sum())
        if n != 16:
            problems.append(Problem("colour-count", f"There are {n} {names[c]} stickers; a Curvy Copter Plus has 16 of each colour.",
                                    [int(p) for p in np.nonzero(obs == c)[0]] if n > 16 else []))
    if d.observation is not None and not np.array_equal(d.observation, obs):
        wrong = [int(p) for p in np.nonzero(d.observation != obs)[0]]
        problems.append(Problem("no-piece", f"{len(wrong)} position{'s' if len(wrong) != 1 else ''} cannot be what is marked: no arrangement "
                                "of the real pieces shows that (a sticker where nothing can be, a gap where a sticker must be, or colours "
                                "no piece has together).", wrong))
    elif not d.legal:
        problems.extend(d.problems)
    legal = not problems and d.legal
    return CurvyDecode(d.poses, d.observation, legal, problems, [], np.ones(lay.n_positions), d.loglik, [], d.cube_shape, d.checked)
