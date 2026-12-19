"""The Maltese Gear Cube: endpoints and solver.

Frames: a scan's answer is in the frame the cube was photographed in (photo 1 is its F face, top edge up);
``decode`` turns the cube to the solver's frame (white-green-red corner home), which the solver and its 144-entry
array use. The solver holds the cube blue up, yellow in front, purple on the left and answers in U, L, F.
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np
from fastapi import HTTPException

from scanner.colours import page_json
from scanner.common import DATA, SHARED, NotSolvable, SolverNotReady, SolverStatus, fractions, ints, jpeg_data_url, rounded
from scanner.server import Puzzle

from .decode import decode_exact
from .layout import FACE_NAMES, N_CELLS, N_GEARS, STATE_DIM, Observation, load_layout

#: Where each face of the solver's frame is while following a solution, by engine face (named by solved colour).
HOLD_POSITION = {"B": "top", "D": "front", "R": "left", "L": "right", "U": "back", "F": "bottom"}
CHECK_SURE = 0.9
SPECS = [("corners", [(0, "full")], "table"), ("gear_parity", [(3, "sub0")], "table"), ("gear_rot", [(3, "full")], "table"),
         ("gear_col", [(2, "full")], "learned"), ("ring", [(1, "full")], "learned")]


class MalteseSolver:
    def __init__(self, beam: int = 4096) -> None:
        self.dir = DATA / "ladders" / os.environ.get("CUBE_SCANNER_LADDER", "learned_r7")
        self.beam = beam
        self.status = SolverStatus()
        self._lock = threading.Lock()

    def load(self) -> SolverStatus:
        from scanner.ladder import GatherPuzzle, Ladder

        with self._lock:
            if self.status.state in ("ready", "missing"):
                return self.status
            if not any(self.dir.glob("rung*.json")):
                self.status = SolverStatus("missing", f"No solver ladder in {self.dir}: download it (see the README).")
                return self.status
            t0 = time.time()
            try:
                t = json.loads((SHARED / "maltese" / "solver_tables.json").read_text())
                self.puzzle = GatherPuzzle.from_json({**t, "inverse": [1, 0, 3, 2, 5, 4], "modulus": [256] * 120 + [4] * 24})
                self.ladder = Ladder(self.puzzle, SPECS, self.dir)
                self.status = SolverStatus("ready", f"Loaded in {time.time() - t0:.1f} s from {self.dir}")
            except Exception as err:  # shown in the app
                self.status = SolverStatus("error", f"{type(err).__name__}: {err}")
            return self.status

    def solve(self, state144, beam: int | None = None) -> dict:
        if self.load().state != "ready":
            raise SolverNotReady(self.status.detail)
        state = np.asarray(state144, dtype=np.uint8)
        t0 = time.time()
        with self._lock:
            try:
                word, per_rung = self.ladder.solve(state, beam=beam or self.beam)
            except (LookupError, ValueError) as err:
                raise NotSolvable(str(err)) from err
        if not np.array_equal(self.puzzle.apply_word(state, word), self.puzzle.goal):
            raise AssertionError("the solution does not solve the state on the solver's tables")
        names, inv = self.puzzle.move_names, self.puzzle.inverse
        runs = self.ladder.alg.runs(word)
        text = " ".join((names[b] if e > 0 else names[inv[b]]) + (str(abs(e)) if abs(e) > 1 else "") for b, e in runs)
        return {"word": text, "moves": [{"name": names[b], "amount": int(e)} for b, e in runs], "quarterTurns": len(word),
                "faceTurns": sum(1 if abs(e) <= 2 else 2 for _, e in runs),
                "perRung": {r.name: int(c) for r, c in zip(self.ladder.rungs, per_rung)}, "seconds": round(time.time() - t0, 2),
                "verified": True}


def _make_vision():
    from .vision import MalteseVision

    return MalteseVision()


class MaltesePuzzle(Puzzle):
    id, key, title = "maltese-gear-cube", "maltese", "Maltese Gear Cube"

    def __init__(self, solver: MalteseSolver | None = None) -> None:
        super().__init__(load_layout(), solver or MalteseSolver(), _make_vision)
        self.extra = {"/from-array": self.from_array}

    def live(self, v, image, quad) -> dict:
        """A quick reading; the cells in all four turns, so the page can tell a face it already has however it is held."""
        from .vision import turn_face

        r = v.read(image, quad, looks=1)
        cell_p, gear_p = r.cells.max(1), np.minimum(r.gear_colour.max(1), r.gear_quarter.max(1))
        labels, gc, gq = r.cells.argmax(1), r.gear_colour.argmax(1), r.gear_quarter.argmax(1)
        return {"unsure": int((cell_p < CHECK_SURE).sum() + (gear_p < CHECK_SURE).sum()), "minProb": round(float(min(cell_p.min(), gear_p.min())), 4),
                "cellTurns": [turn_face(labels, gc, gq, k)[0].tolist() for k in range(4)]}

    def scan(self, v, images, names, quads, confidence, colours) -> dict:
        lay = self.layout
        res = v.scan(images, quads, colours)
        flats = [v.flatten(im, np.roll(q, k, axis=0)) for im, q, k in zip(images, quads, res.turns)]
        cell_p, gc_p, gq_p = v.assemble([r.coloured(res.colours) for r in res.readings], res.turns, res.faces)
        d, a = res.decode, res.arrangement
        held = lay.rotations[int(lay.group_inv[d.rotation])].apply(d.observation) if d.observation is not None else None
        rot = lay.rotations[d.rotation]
        held_of = [int(rot.cells[16 * g + 5]) // 16 for g in range(6)]       # solver face g shows held face held_of[g]
        solver_face = [held_of.index(f) for f in range(6)]
        return {
            "observation": held.to_json() if held is not None else None, "decode": d.to_json(), "turns": res.turns,
            "colours": page_json(res.colours, lay.colour_names),
            "alternatives": [page_json(c, lay.colour_names, nats) for c, nats in res.alternatives],
            "arrangement": {"margin": round(a.margin, 2), "doubtful": bool(a.margin < 10.0)},
            "reading": {"cells": cell_p.argmax(1).tolist(), "cellProb": rounded(cell_p.max(1)), "gearColour": gc_p.argmax(1).tolist(),
                        "gearColourProb": rounded(gc_p.max(1)), "gearQuarter": gq_p.argmax(1).tolist(), "gearQuarterProb": rounded(gq_p.max(1))},
            "faces": [{"shot": i, "name": names[i], "face": FACE_NAMES[f], "solvedColour": lay.colour_names[solver_face[f]],
                       "holdPosition": HOLD_POSITION[FACE_NAMES[solver_face[f]]], "quad": fractions(quads[i], images[i]),
                       "locateConfidence": round(float(confidence[i]), 4), "turn": res.turns[i], "flat": jpeg_data_url(flats[i])}
                      for i, f in enumerate(res.faces)],
        }

    def decode(self, body: dict) -> dict:
        obs = Observation(ints(body, "cells", N_CELLS, 0, 5), ints(body, "gearColour", N_GEARS, 0, 5), ints(body, "gearQuarter", N_GEARS, 0, 3))
        return decode_exact(obs, self.layout).to_json()

    def from_array(self, body: dict) -> dict:
        try:
            obs = self.layout.from_solver(ints(body, "state144", STATE_DIM, 0, 255))
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        return decode_exact(obs, self.layout).to_json()

    def solve(self, body: dict) -> dict:
        s = self.solver.solve(ints(body, "state144", STATE_DIM, 0, 255), beam=body.get("beam"))
        # The same moves on the 3D model (faces named by solved colour: the solver's U, L, F are the model's B, R, D).
        s["engineMoves"] = [{"face": f, "amount": int(a)} for f, a in self.layout.solver_word_to_engine(s["word"])]
        return s
