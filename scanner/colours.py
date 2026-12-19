"""Colour layouts: which colour a particular cube shows where the model has each of its six colours.

``paint[c]`` is the colour this cube shows where the model shows colour c. The networks read the cube's colours;
the decoders and solvers work in the model's, and the 3D model is painted in the cube's. Layouts that differ by a
symmetry of the puzzle look the same to a scan, so one layout per class is kept. Kinds, relative to the model's
scheme: ``default``, ``rearranged`` (turned against the cuts), ``mirrored``, ``other`` (other opposite colours).
A layout other than the default must explain the photos better by its prior, so a usual cube never reads as another.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np

N = 6
IDENTITY = tuple(range(N))
KINDS = ("default", "rearranged", "mirrored", "other")
#: Nats a layout of each kind must explain the photos better by than the default.
PRIOR = {"default": 0.0, "rearranged": 12.0, "mirrored": 16.0, "other": 16.0}


@dataclass(frozen=True)
class ColourLayout:
    paint: tuple[int, ...]
    kind: str

    @property
    def is_default(self) -> bool:
        return self.kind == "default"

    def to_model(self, values: np.ndarray) -> np.ndarray:
        """The cube's colour indices -> the model's (values >= 6 are kept)."""
        v = np.asarray(values, dtype=np.int64)
        inv = [0] * N
        for c, p in enumerate(self.paint):
            inv[p] = c
        return np.array(inv + list(range(N, max(N, int(v.max(initial=0)) + 1))))[v]

    def model_columns(self, x: np.ndarray) -> np.ndarray:
        """Per-colour scores in the cube's colours -> the model's (column c is column paint[c]); further columns kept."""
        return x[..., list(self.paint) + list(range(N, x.shape[-1]))]

    @staticmethod
    def default() -> "ColourLayout":
        return ColourLayout(IDENTITY, "default")


def colour_action(matrix: np.ndarray, normals: np.ndarray) -> tuple[int, ...]:
    """How a whole-puzzle turn moves the colours: colour c goes where colour a[c]'s face was."""
    n = np.asarray(normals, dtype=np.float64)
    return tuple(int(np.argmax(n @ (np.asarray(matrix, dtype=np.float64) @ n[c]))) for c in range(N))


def cube_rotations() -> list[np.ndarray]:
    out = []
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for i, a in enumerate(axes):
                m[a, i] = signs[i]
            if round(np.linalg.det(m)) == 1:
                out.append(m)
    return out


def _kind(paint: tuple[int, ...], normals: np.ndarray, default_class: set) -> str:
    if paint in default_class:
        return "default"
    n = np.asarray(normals, dtype=np.float64)
    opposite = [int(np.argmin(n @ n[c])) for c in range(N)]
    if any(paint[opposite[c]] != opposite[paint[c]] for c in range(N)):
        return "other"
    m = sum(np.outer(n[paint[c]], n[c]) for c in range(N)) / 2.0
    return "rearranged" if np.linalg.det(m) > 0 else "mirrored"


def _simplicity(p: tuple[int, ...]) -> tuple:
    """Fewest colours changed, then swaps rather than longer cycles."""
    seen, long_cycles = set(), 0
    for c in range(N):
        k, j = 0, c
        while j not in seen:
            seen.add(j)
            j = p[j]
            k += 1
        long_cycles += k > 2
    return (sum(p[c] != c for c in range(N)), long_cycles, p)


def layout_classes(actions: Sequence[Sequence[int]], normals: np.ndarray) -> list[ColourLayout]:
    """One layout per class a scan cannot tell apart (``paint ~ paint o a``), the default first, then by kind."""
    acts = [tuple(int(x) for x in a) for a in actions]
    if IDENTITY not in acts:
        acts.append(IDENTITY)
    default_class = set(acts)
    seen: set = set()
    reps = []
    for p in itertools.permutations(range(N)):
        if p in seen:
            continue
        orbit = {tuple(p[a[c]] for c in range(N)) for a in acts}
        seen |= orbit
        rep = IDENTITY if IDENTITY in orbit else min(orbit, key=_simplicity)
        reps.append(ColourLayout(rep, _kind(rep, normals, default_class)))
    reps.sort(key=lambda lay: (KINDS.index(lay.kind), _simplicity(lay.paint)))
    return reps


def representative(layouts: Sequence[ColourLayout], paint: Sequence[int] | None, actions: Sequence[Sequence[int]]) -> ColourLayout:
    """The class representative of the layout a page asked for (None: the model's own)."""
    if paint is None:
        return layouts[0]
    p = tuple(int(x) for x in paint)
    if sorted(p) != list(range(N)):
        raise ValueError("colours must list each of the six colours 0-5 once")
    orbit = {tuple(p[a[c]] for c in range(N)) for a in [tuple(a) for a in actions] + [IDENTITY]}
    return next(lay for lay in layouts if lay.paint in orbit)


def page_json(layout: ColourLayout, names: Sequence[str], nats: float | None = None) -> dict:
    out = {"paint": list(layout.paint), "kind": layout.kind, "usual": layout.is_default,
           "changed": [{"model": names[i], "cube": names[p]} for i, p in enumerate(layout.paint) if p != i]}
    if nats is not None:
        out["nats"] = round(float(nats), 1)
    return out
