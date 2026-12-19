"""The Tangram Cube Extreme: endpoints and solver.

States are in the core's frame: one orientation per piece (45). Observations are one value per position (120):
colour 0-5 or 6 for no sticker. The solver works on the same 120 positions in its own order
(``shared/tangram/solver_tables.json``: its move tables and, per position here, its index there); every solution is
replayed on the solver's tables and on this repository's model.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import HTTPException

from scanner.colours import page_json
from scanner.common import DATA, SHARED, NotSolvable, SolverNotReady, SolverStatus, fractions, ints, jpeg_data_url
from scanner.server import Puzzle

from .decode import decode_exact
from .layout import EMPTY, format_move, load_layout, parse_word

CHECK_SURE = 0.85
(SA, LA, PE, CO, _, _, SB, TOP, LB, EF, ER, MID, EL, BOT) = range(14)        # the solver's orbits
SPECS = [("frame", [(TOP, "full"), (BOT, "full"), (MID, "full"), (EF, "full"), (ER, "full"), (EL, "full")], "table"),
         ("large", [(LA, "full"), (LB, "full"), (PE, "full"), (CO, "full")], "learned"),
         ("small", [(SA, "full"), (SB, "full")], "learned")]


class TangramSolver:
    def __init__(self, beam: int = 4096) -> None:
        self.layout = load_layout()
        self.dir = Path(os.environ.get("CUBE_SCANNER_TANGRAM_LADDER", DATA / "ladders" / "tangram_extreme" / "learned_r7"))
        self.beam = beam
        self.status = SolverStatus()
        self._lock = threading.Lock()

    def load(self) -> SolverStatus:
        from scanner.ladder import GatherPuzzle, Ladder

        with self._lock:
            if self.status.state in ("ready", "missing"):
                return self.status
            if not any(self.dir.glob("rung*.json")):
                self.status = SolverStatus("missing", f"No Tangram solver ladder in {self.dir}: download it (see the README).")
                return self.status
            t0 = time.time()
            try:
                t = json.loads((SHARED / "tangram" / "solver_tables.json").read_text())
                self.puzzle, self.to_theirs = GatherPuzzle.from_json(t), np.asarray(t["positions"])
                self.ladder = Ladder(self.puzzle, SPECS, self.dir)
                self.status = SolverStatus("ready", f"Loaded in {time.time() - t0:.1f} s from {self.dir}")
            except Exception as err:  # shown in the app
                self.status = SolverStatus("error", f"{type(err).__name__}: {err}")
            return self.status

    def solve(self, orient: np.ndarray, beam: int | None = None) -> dict:
        if self.load().state != "ready":
            raise SolverNotReady(self.status.detail)
        lay, beam = self.layout, beam or self.beam
        theirs = np.empty(lay.n_positions, dtype=np.uint8)
        theirs[self.to_theirs] = lay.observe(orient)
        t0 = time.time()
        with self._lock:
            try:
                word, per_rung = self.ladder.solve(theirs, beam=beam)
            except (LookupError, ValueError) as err:
                raise NotSolvable(str(err)) from err
        if not np.array_equal(self.puzzle.apply_word(theirs, word), self.puzzle.goal):
            raise AssertionError("the solution does not solve the state on the solver's own tables")
        names = self.puzzle.move_names
        text = " ".join(names[b] + (str(abs(e)) if abs(e) > 1 else "") + ("'" if e < 0 else "") for b, e in self.ladder.alg.runs(word))
        moves = parse_word(text)
        if not np.array_equal(lay.apply(orient, moves), lay.solved_orient):
            raise AssertionError("the solution does not solve the state on the scanner's model of the puzzle")
        return {"word": " ".join(format_move(a, n) for a, n in moves),
                "moves": [{"axis": a, "amount": int(n), "token": format_move(a, n)} for a, n in moves],
                "turns": len(moves), "steps": sum(abs(n) for _, n in moves), "seconds": round(time.time() - t0, 2), "verified": True,
                "source": "solver", "detail": {"perRung": {r.name: int(c) for r, c in zip(self.ladder.rungs, per_rung)}, "beam": int(beam),
                                               "ladder": self.dir.name}}


def _make_vision():
    from .vision import TangramVision

    return TangramVision()


class TangramPuzzle(Puzzle):
    id, key, title = "tangram-cube-extreme", "tangram", "Tangram Cube Extreme"

    def __init__(self, solver: TangramSolver | None = None) -> None:
        super().__init__(load_layout(), solver or TangramSolver(), _make_vision)
        self.extra = {"/from-moves": self.from_moves}

    def live(self, v, image, quad) -> dict:
        probs = v.read(image, quad, looks=1)
        p = probs.max(1)
        return {"unsure": int((p < CHECK_SURE).sum()), "minProb": round(float(p.min()), 4), "labels": probs.argmax(1).tolist()}

    def scan(self, v, images, names, quads, confidence, colours) -> dict:
        from scanner.vision import assemble

        lay, geom = self.layout, v.geom
        res = v.scan(images, quads, colours)
        flats = [v.flatten(im, q) for im, q in zip(images, res.quads)]
        cl, d = res.colours, res.decode
        logp = assemble(res.evidence(), [geom.position_of[f] for f in res.faces], lay.n_positions)
        photos = []
        for i, f in enumerate(res.faces):
            flat, pts = flats[i]
            probs = res.readings[i]
            shown = cl.to_model(probs.argmax(1))
            photos.append({
                "shot": i, "name": names[i], "face": lay.face_ids[f], "faceIndex": int(f), "end": lay.face_end[f], "colour": lay.colour_names[f],
                "quad": fractions(res.quads[i], images[i]), "locateConfidence": round(float(confidence[i]), 4),
                "turned": int(res.returned.get(i, 0)), "flat": jpeg_data_url(flat),
                "positions": [{"position": int(geom.position_of[f][j]), "x": round(float(pts[j][0] / 448), 4), "y": round(float(pts[j][1] / 448), 4),
                               "flat": bool(geom.flat[j]), "read": int(shown[j]), "prob": round(float(probs[j].max()), 4)} for j in range(geom.n)],
            })
        return {"decode": d.to_json(), "margin": round(res.margin, 2) if np.isfinite(res.margin) else None, "doubtful": res.doubtful,
                "read": logp.argmax(1).tolist(), "readProb": [round(float(x), 4) for x in np.exp(logp.max(1))],
                "colours": page_json(cl, lay.colour_names), "alternatives": [page_json(c, lay.colour_names, n) for c, n in res.alternatives],
                "photos": photos}

    def decode(self, body: dict) -> dict:
        return decode_exact(ints(body, "observation", self.layout.n_positions, 0, EMPTY), self.layout).to_json()

    def from_moves(self, body: dict) -> dict:
        try:
            orient = self.layout.apply(self.layout.solved_orient, str(body.get("moves", ""))[:4000])
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        return {"orient": orient.tolist(), "observation": self.layout.observe(orient).tolist(), "moves": len(parse_word(str(body["moves"])))}

    def solve(self, body: dict) -> dict:
        lay = self.layout
        orient = ints(body, "orient", lay.n_pieces, 0, 1000)
        if any(int(o) not in lay.placements[i] for i, o in enumerate(orient)):
            raise ValueError("Some piece is at an orientation it can never have.")
        return self.solver.solve(orient, beam=body.get("beam"))
