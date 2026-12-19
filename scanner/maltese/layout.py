"""The Maltese Gear Cube, read from ``shared/maltese/layout.json`` and ``solver_map.json`` (exported from the 3D
engine). An observation is, per face, a 4x4 grid of colour cells and 4 gears (colour and quarter turn).
Colours 0-5: white, yellow, green, blue, red, purple (the engine's faces U D F B L R)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Sequence

import numpy as np

from scanner.colours import colour_action, cube_rotations, layout_classes
from scanner.common import SHARED

N_CELLS, N_GEARS, N_COLOURS, STATE_DIM = 96, 24, 6, 144
FACE_NAMES = ("U", "D", "F", "B", "L", "R")


@dataclass(frozen=True)
class Observation:
    """What the cube shows: 96 cell colours, 24 gear colours, 24 gear quarter turns."""
    cells: np.ndarray
    gear_colour: np.ndarray
    gear_quarter: np.ndarray

    def __post_init__(self) -> None:
        for name, n in (("cells", N_CELLS), ("gear_colour", N_GEARS), ("gear_quarter", N_GEARS)):
            a = np.asarray(getattr(self, name), dtype=np.int64)
            if a.shape != (n,):
                raise ValueError(f"{name} needs {n} entries, got shape {a.shape}")
            object.__setattr__(self, name, a)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Observation) and all(np.array_equal(getattr(self, k), getattr(other, k))
                                                      for k in ("cells", "gear_colour", "gear_quarter"))

    def to_json(self) -> dict:
        return {"cells": self.cells.tolist(), "gearColour": self.gear_colour.tolist(), "gearQuarter": self.gear_quarter.tolist()}


@dataclass(frozen=True)
class Rearrangement:
    """A move or whole-cube rotation: ``new.cells[i] = old.cells[cells[i]]``; a gear comes from ``gears[i]``, quarter + ``dk[i]``."""
    cells: np.ndarray
    gears: np.ndarray
    dk: np.ndarray

    def apply(self, obs: Observation) -> Observation:
        return Observation(obs.cells[self.cells], obs.gear_colour[self.gears], (obs.gear_quarter[self.gears] + self.dk) % 4)


@dataclass(frozen=True)
class SlotOption:
    piece: int
    turn: int
    colours: tuple[int, ...]


@dataclass(frozen=True)
class Slot:
    index: int
    name: str
    kind: str                       # corner, centre or edge
    cells: tuple[int, ...]
    options: tuple[SlotOption, ...]


class Layout:
    def __init__(self, layout: dict, solver_map: dict) -> None:
        self.colour_names = [c["name"] for c in layout["colours"]]
        self.pieces: list[dict] = layout["pieces"]

        def slots(items: list, turn: str, kind=None) -> list[Slot]:
            return [Slot(s["slot"], s["name"], kind or s["kind"], tuple(s["cells"]),
                         tuple(SlotOption(o["piece"], o[turn], tuple(o["colours"])) for o in s["options"])) for s in items]

        self.corners = slots(layout["corners"], "ori", "corner")
        self.radial = slots(layout["radial"], "k")
        self.gear_slot = np.array([g["slot"] for g in layout["gears"]])
        rearr = lambda m: Rearrangement(np.array(m["cells"]), np.array(m["gears"]), np.array(m["dk"]))  # noqa: E731
        self.moves = {name: rearr(m) for name, m in layout["moves"].items()}
        self.rotations = [rearr(m) for m in layout["rotations"]]
        self.group_mul = np.array(layout["cubeGroup"]["mul"])
        self.group_inv = np.array(layout["cubeGroup"]["inv"])
        self.pegged = layout["pegged"]
        s = layout["solved"]
        self.solved = Observation(np.array(s["cells"]), np.array(s["gearColour"]), np.array(s["gearQuarter"]))
        self.grid = layout["grid"]
        self.geometry = layout["geometry"]
        sm = solver_map
        self.colour_code = np.array(sm["colourCode"])
        self.solver_moves = {k: (v["face"], int(v["amount"])) for k, v in sm["moves"].items()}
        self.solver_cell, self.solver_gear = np.array(sm["cell"]), np.array(sm["gear"])
        self.gear_sign, self.gear_offset = int(sm["gearSign"]), np.array(sm["gearOffset"])

    @cached_property
    def colour_normals(self) -> np.ndarray:
        face_dir = {"U": (0, 1, 0), "D": (0, -1, 0), "F": (0, 0, 1), "B": (0, 0, -1), "L": (-1, 0, 0), "R": (1, 0, 0)}
        out = np.zeros((N_COLOURS, 3))
        for f, name in enumerate(FACE_NAMES):
            out[int(np.bincount(self.solved.cells[16 * f:16 * f + 16], minlength=N_COLOURS).argmax())] = face_dir[name]
        return out

    @cached_property
    def colour_actions(self) -> list[tuple[int, ...]]:
        """All 24 whole-cube turns: a scan's frame is free (the decoder turns the cube to the solver's frame)."""
        return [colour_action(m, self.colour_normals) for m in cube_rotations()]

    @cached_property
    def colour_layouts(self) -> list:
        return layout_classes(self.colour_actions, self.colour_normals)

    def random_state(self, rng: np.random.Generator, length: int = 40) -> Observation:
        names = list(self.moves)
        obs = self.solved
        for i in rng.integers(0, len(names), size=length):
            obs = self.moves[names[int(i)]].apply(obs)
        return obs

    def to_solver(self, obs: Observation) -> np.ndarray:
        """The solver's 144-entry array (the observation in the solver's frame)."""
        out = np.zeros(STATE_DIM, dtype=np.uint8)
        out[self.solver_cell] = self.colour_code[obs.cells]
        out[96 + self.solver_gear] = self.colour_code[obs.gear_colour]
        out[120 + self.solver_gear] = (self.gear_sign * obs.gear_quarter + self.gear_offset) % 4
        return out

    def from_solver(self, state: Sequence[int]) -> Observation:
        state = np.asarray(state, dtype=np.int64)
        if state.shape != (STATE_DIM,) or state[:120].max() > 5 or state.min() < 0 or state[120:].max() > 3:
            raise ValueError("the solver array is 144 entries: colour codes 0-5, then gear rotations 0-3")
        back = np.argsort(self.colour_code)
        return Observation(back[state[self.solver_cell]], back[state[96 + self.solver_gear]],
                           (self.gear_sign * (state[120 + self.solver_gear] - self.gear_offset)) % 4)

    def solver_word_to_engine(self, word: str) -> list[tuple[str, int]]:
        """A solver word ("U L'3 F2") as engine moves [(face, signed quarter turns)]."""
        out = []
        for token in word.split():
            m = re.fullmatch(r"([A-Za-z])(\d*)('?)(\d*)", token)
            face, amount = self.solver_moves[m.group(1).upper() + m.group(3)]
            out.append((face, amount * int(m.group(2) or m.group(4) or 1)))
        return out


@lru_cache(maxsize=1)
def load_layout() -> Layout:
    d = SHARED / "maltese"
    return Layout(json.loads((d / "layout.json").read_text(encoding="utf-8")), json.loads((d / "solver_map.json").read_text(encoding="utf-8")))
