"""What the photos show -> the most likely state moves can reach.

``decode_logp(logp)``: per position, log-probabilities over the 12 colours (in the model's colours, all photos
together). The centres are fixed. The edges and the corners are each placed by a linear assignment (every piece
in its best way in every slot), then the cheapest change that makes the state reachable is made if needed: one
piece flipped or twisted (or two corners twisted), or two pieces swapped (any way turned) for an odd permutation,
with whatever turning that leaves to fix. The colours a state shows have exactly 11 of each, so no count needs
balancing.

``decode_exact(obs)``: an observation as given (the person's edits): the state, or what is wrong with it.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .layout import CORNER, EDGE, MegaminxLayout, State, load_layout, parity


@dataclass
class MegaminxDecode:
    observation: np.ndarray | None
    state: State | None
    legal: bool
    loglik: float = float("-inf")
    problems: list[dict] = field(default_factory=list)
    #: positions whose colour differs from the most likely colour there
    corrections: list[dict] = field(default_factory=list)
    #: per position, the probability of the colour decided there (1 for an exact decode)
    confidence: np.ndarray | None = None


def _placements(lay: MegaminxLayout, kind: int, logp: np.ndarray):
    """For pieces and slots of one kind: score[i, s, o] of piece i in slot s turned o."""
    slots = np.nonzero(lay.piece_kind == kind)[0]
    n = 2 if kind == EDGE else 3
    pos = np.stack([lay.slot_positions[s] for s in slots])               # (S, n)
    col = np.stack([lay.piece_colours[s] for s in slots])                 # (P, n) (pieces = slots, home order)
    score = np.zeros((len(slots), len(slots), n))
    for o in range(n):
        for k in range(n):
            # piece sticker k at slot position (k + o) % n
            score[:, :, o] += logp[pos[:, (k + o) % n]][:, col[:, k]].T      # (P, S)
    return slots, n, score


def _best(slots, n, score):
    """The assignment that ignores the rules, and its piece/ori per slot (indices within the kind)."""
    best_o = score.argmax(2)
    best = score.max(2)
    rows, cols = linear_sum_assignment(-best)
    piece_at = np.empty(len(slots), dtype=np.int64)
    piece_at[cols] = rows
    ori_at = best_o[piece_at, np.arange(len(slots))]
    return piece_at, ori_at


def _fix(score: np.ndarray, n: int, piece_at: np.ndarray, ori_at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cheapest change of (piece_at, ori_at) that makes the permutation even and the turns add up to 0 mod n."""
    S = len(piece_at)
    slots = np.arange(S)
    cur = score[piece_at, slots, ori_at]
    base = cur.sum()

    def turn_fix(p_at, o_at, need, skip=()):
        """Cheapest way to add ``need`` (mod n) to the turns by turning one or two pieces in place (not those in ``skip``)."""
        if need % n == 0:
            return 0.0, []
        here = score[p_at, slots]                                       # (S, n)
        now = here[slots, o_at]
        delta = np.full((S, n), -np.inf)
        for d in range(1, n):
            delta[:, d] = here[slots, (o_at + d) % n] - now
        for s in skip:
            delta[s] = -np.inf
        options = []
        d1 = need % n
        s1 = int(np.argmax(delta[:, d1]))
        options.append((delta[s1, d1], [(s1, d1)]))
        if n == 3:                                                      # two corners turned by 2 * need each
            d2 = (2 * need) % n
            order = np.argsort(-delta[:, d2])[:2]
            if len(order) == 2:
                options.append((delta[order[0], d2] + delta[order[1], d2], [(int(order[0]), d2), (int(order[1]), d2)]))
        return max(options, key=lambda x: x[0])

    def apply_turns(o_at, turns):
        o = o_at.copy()
        for s, d in turns:
            o[s] = (o[s] + d) % n
        return o

    odd = parity(piece_at)
    need = (-int(ori_at.sum())) % n
    if not odd:
        gain, turns = turn_fix(piece_at, ori_at, need)
        return piece_at, apply_turns(ori_at, turns)
    # An odd permutation: swap two pieces (each turned its best way for the turns left), and fix the turns after.
    best = (-np.inf, None)
    for a, b in itertools.combinations(range(S), 2):
        pa, pb = piece_at[a], piece_at[b]
        for oa in range(n):
            for ob in range(n):
                g = score[pb, a, oa] + score[pa, b, ob] - cur[a] - cur[b]
                if g <= best[0] - 0:                   # cannot beat the best even with a free turn fix
                    continue
                left = (need - (oa - ori_at[a]) - (ob - ori_at[b])) % n
                p2 = piece_at.copy()
                p2[a], p2[b] = pb, pa
                o2 = ori_at.copy()
                o2[a], o2[b] = oa, ob
                if left:
                    tg, turns = turn_fix(p2, o2, left, skip=(a, b))
                    g += tg
                else:
                    turns = []
                if g > best[0]:
                    best = (g, (p2, apply_turns(o2, turns)))
    _ = base
    return best[1]


def decode_logp(logp: np.ndarray, lay: MegaminxLayout | None = None) -> MegaminxDecode:
    """(132, 12) log-probabilities over the model's colours -> the most likely reachable state."""
    lay = lay or load_layout()
    logp = np.asarray(logp, dtype=np.float64)
    piece = np.arange(lay.n_pieces)
    ori = np.zeros(lay.n_pieces, dtype=np.int64)
    for kind in (EDGE, CORNER):
        slots, n, score = _placements(lay, kind, logp)
        p_at, o_at = _best(slots, n, score)
        p_at, o_at = _fix(score, n, p_at, o_at)
        piece[slots] = slots[p_at]
        ori[slots] = o_at
    state = State(piece, ori)
    obs = lay.observe(state)
    problems = lay.reachable_problems(state)
    assert not problems, problems
    norm = logp - np.logaddexp.reduce(logp, axis=1, keepdims=True)
    conf = np.exp(norm[np.arange(lay.n_positions), obs])
    read = norm.argmax(1)
    corrections = [{"position": int(p), "read": int(read[p]), "decided": int(obs[p])} for p in np.nonzero(read != obs)[0]]
    return MegaminxDecode(obs, state, True, float(logp[np.arange(lay.n_positions), obs].sum()), [], corrections, conf)


def decode_exact(obs, lay: MegaminxLayout | None = None) -> MegaminxDecode:
    """An observation as given: its state and whether moves reach it, or what is wrong with it."""
    lay = lay or load_layout()
    obs = np.asarray(obs, dtype=np.int64)
    state, problems = lay.state_of(obs)
    if state is None:
        return MegaminxDecode(obs, None, False, problems=problems, confidence=np.ones(lay.n_positions))
    problems = lay.reachable_problems(state)
    return MegaminxDecode(obs, state, not problems, 0.0, problems, [], np.ones(lay.n_positions))


def decode_json(d: MegaminxDecode) -> dict:
    return {
        "observation": None if d.observation is None else d.observation.tolist(),
        "slots": None if d.state is None else {"piece": d.state.piece.tolist(), "ori": d.state.ori.tolist()},
        "legal": d.legal,
        "loglik": None if not np.isfinite(d.loglik) else round(d.loglik, 3),
        "problems": d.problems,
        "corrections": d.corrections,
        "confidence": None if d.confidence is None else np.round(d.confidence, 4).tolist(),
    }
