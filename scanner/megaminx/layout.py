"""The Megaminx as the Python side knows it, read from ``shared/megaminx/layout.json`` (generated from the 3D engine
by ``web/src/megaminx/layout.ts``; see there for positions, slots, faces and moves).

An **observation** is one colour per position (132): the face index 0-11 whose colour the sticker there has, in
the model's scheme (U F R BR BL L D DR DBR B DBL DL: white, green, red, blue, yellow, purple, gray, cream, pink,
lime, orange, light blue). The 12 centres never move, so a legal observation has colour f at face f's centre.

A **state** is where every piece is: per slot, the piece standing in it and how it is turned (``ori``: its sticker
k is at the slot's position (k + ori) mod n, both listed counter-clockwise as seen from outside). Face turns move
the edges and the corners by 5-cycles, which are even, and keep the sum of the edges' flips (mod 2) and of the
corners' twists (mod 3), whatever reference each slot uses (a turn adds the same to every state). So a state can
be reached exactly when both permutations are even, the flips add up to 0 mod 2 and the twists to 0 mod 3:
30!/2 * 20!/2 * 2^29 * 3^19, about 1.0e68 states.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from scanner.common import SHARED

N_COLOURS = 12
CENTRE, EDGE, CORNER = 0, 1, 2


@dataclass(frozen=True)
class State:
    """Per slot (62, the pieces' home order): the piece standing there and how it is turned."""

    piece: np.ndarray        # (62,)
    ori: np.ndarray          # (62,)


def parity(perm: Sequence[int]) -> int:
    """0 for an even permutation of 0..n-1, 1 for an odd one."""
    p = list(perm)
    seen = [False] * len(p)
    odd = 0
    for i in range(len(p)):
        if seen[i]:
            continue
        j, n = i, 0
        while not seen[j]:
            seen[j] = True
            j = p[j]
            n += 1
        odd ^= (n - 1) & 1
    return odd


class MegaminxLayout:
    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.colour_names: list[str] = [c["name"] for c in raw["colours"]]
        self.colour_hex: list[str] = [c["hex"] for c in raw["colours"]]
        pos = raw["positions"]
        self.n_positions = len(pos)
        self.centre = np.array([p["centre"] for p in pos], dtype=np.float64)
        self.normal = np.array([p["normal"] for p in pos], dtype=np.float64)
        self.polygons = [np.array(p["polygon"], dtype=np.float64) for p in pos]
        self.position_face = np.array([p["face"] for p in pos], dtype=np.int64)
        self.position_kind = np.array([p["kind"] for p in pos], dtype=np.int64)
        self.position_piece = np.array([p["piece"] for p in pos], dtype=np.int64)
        pieces = raw["pieces"]
        self.n_pieces = len(pieces)
        self.piece_kind = np.array([p["kind"] for p in pieces], dtype=np.int64)
        #: per slot (= its home piece), its positions counter-clockwise from outside
        self.slot_positions: list[np.ndarray] = [np.array(p["positions"], dtype=np.int64) for p in pieces]
        #: per piece, its colours in the same order (the solved observation at its home positions)
        self.piece_colours: list[np.ndarray] = [self.position_face[s] for s in self.slot_positions]
        self.faces = raw["faces"]
        self.face_names: list[str] = [f["name"] for f in raw["faces"]]
        self.face_normal = np.array([f["normal"] for f in raw["faces"]], dtype=np.float64)          # (12, 3)
        self.face_vertices = np.array([f["vertices"] for f in raw["faces"]], dtype=np.float64)      # (12, 5, 3)
        self.face_neighbours: list[list[int]] = [list(f["neighbours"]) for f in raw["faces"]]
        self.face_min_cos = float(raw["faceMinCos"])
        self.move_names: list[str] = [m["name"] for m in raw["moves"]]
        #: (24, 132): the sticker at position p moves to perm[m, p]
        self.move_perm = np.array([m["perm"] for m in raw["moves"]], dtype=np.int64)
        #: the centre position of each face
        self.face_centre = np.array([int(np.nonzero((self.position_kind == CENTRE) & (self.position_face == f))[0][0]) for f in range(12)])
        self.edges = np.nonzero(self.piece_kind == EDGE)[0]
        self.corners = np.nonzero(self.piece_kind == CORNER)[0]
        self.solved = self.position_face.copy()

    # -- states and observations ------------------------------------------------------------------
    def solved_state(self) -> State:
        return State(np.arange(self.n_pieces), np.zeros(self.n_pieces, dtype=np.int64))

    def observe(self, state: State) -> np.ndarray:
        out = np.empty(self.n_positions, dtype=np.int64)
        for slot in range(self.n_pieces):
            pos = self.slot_positions[slot]
            col = self.piece_colours[int(state.piece[slot])]
            n = len(pos)
            o = int(state.ori[slot])
            for k in range(n):
                out[pos[(k + o) % n]] = col[k]
        return out

    def apply_move(self, obs: np.ndarray, m: int) -> np.ndarray:
        out = np.empty_like(obs)
        out[self.move_perm[m]] = obs
        return out

    def apply(self, obs: np.ndarray, word: Sequence[int]) -> np.ndarray:
        for m in word:
            obs = self.apply_move(obs, m)
        return obs

    @cached_property
    def piece_key(self) -> dict[tuple[int, ...], tuple[int, int]]:
        """Colours read counter-clockwise from a slot's first position -> (piece, ori) that shows them."""
        out: dict[tuple[int, ...], tuple[int, int]] = {}
        for i, col in enumerate(self.piece_colours):
            n = len(col)
            for o in range(n):
                shown = [0] * n
                for k in range(n):
                    shown[(k + o) % n] = int(col[k])
                out[(int(self.piece_kind[i]),) + tuple(shown)] = (i, o)
        return out

    def state_of(self, obs: Sequence[int]) -> tuple[State | None, list[dict]]:
        """The state an observation shows, or None and what is wrong with it (each problem names its positions)."""
        obs = np.asarray(obs, dtype=np.int64)
        piece = np.full(self.n_pieces, -1, dtype=np.int64)
        ori = np.zeros(self.n_pieces, dtype=np.int64)
        problems: list[dict] = []
        for slot in range(self.n_pieces):
            pos = self.slot_positions[slot]
            key = (int(self.piece_kind[slot]),) + tuple(int(obs[p]) for p in pos)
            hit = self.piece_key.get(key)
            if hit is None:
                kind = ("centre", "edge", "corner")[self.piece_kind[slot]]
                if self.piece_kind[slot] == CENTRE:
                    msg = f"The {self.face_names[self.position_face[pos[0]]]} centre shows {self.colour_names[obs[pos[0]]]}: a centre never moves."
                else:
                    msg = f"No {kind} has the colours {'-'.join(self.colour_names[c] for c in obs[pos])}."
                problems.append({"code": "piece", "message": msg, "positions": pos.tolist()})
                continue
            piece[slot], ori[slot] = hit
        if problems:
            return None, problems
        for kind, name in ((EDGE, "edge"), (CORNER, "corner")):
            slots = np.nonzero(self.piece_kind == kind)[0]
            seen: dict[int, list[int]] = {}
            for s in slots:
                seen.setdefault(int(piece[s]), []).append(int(s))
            for p, where in seen.items():
                if len(where) > 1:
                    names = "-".join(self.colour_names[c] for c in self.piece_colours[p])
                    problems.append({"code": "twice", "message": f"The {names} {name} is there {len(where)} times.",
                                     "positions": np.concatenate([self.slot_positions[s] for s in where]).tolist()})
            for p in slots:
                if int(p) not in seen:
                    names = "-".join(self.colour_names[c] for c in self.piece_colours[p])
                    problems.append({"code": "missing", "message": f"The {names} {name} is missing.", "positions": []})
        if problems:
            return None, problems
        return State(piece, ori), []

    def reachable_problems(self, state: State) -> list[dict]:
        """Why moves cannot reach a state (empty when they can)."""
        out = []
        for kind, name, n in ((EDGE, "edge", 2), (CORNER, "corner", 3)):
            slots = np.nonzero(self.piece_kind == kind)[0]
            index = {int(s): k for k, s in enumerate(slots)}
            perm = [index[int(state.piece[s])] for s in slots]
            if parity(perm):
                out.append({"code": f"{name}-parity", "message": f"Two {name}s are swapped: no turns of the faces swap just two {name}s.",
                            "positions": []})
            twist = int(state.ori[slots].sum()) % n
            if twist:
                what = "One edge is flipped" if n == 2 else "One corner is twisted"
                out.append({"code": f"{name}-twist", "message": f"{what} in its place: the {name}s' {'flips' if n == 2 else 'twists'} do not add up.",
                            "positions": []})
        return out


@lru_cache(maxsize=1)
def load_layout(path: str | None = None) -> MegaminxLayout:
    p = Path(path) if path else SHARED / "megaminx" / "layout.json"
    return MegaminxLayout(json.loads(p.read_text(encoding="utf-8")))
