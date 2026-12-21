"""The Megaminx: endpoints and solver. A state is one colour (face index 0-11) per sticker position (132, the 3D engine's
sticker order, which is also the solver's: tools/export_solver.py checks every move). Twelve photos, one per face; the
colour scheme comes from the centres, so a scan says it and the page paints with it.

The solver is the browser's (web/public/solver/megaminx: solver.json, solver.bin and the learned rungs' Q-networks),
run here by scanner/qladder.py with onnxruntime.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import HTTPException

from scanner.common import NotSolvable, SolverNotReady, SolverStatus, fractions, ints, jpeg_data_url
from scanner.server import Puzzle

from .decode import decode_exact, decode_json
from .layout import load_layout

CHECK_SURE = 0.85
FILES = Path(__file__).resolve().parents[2] / "web" / "public" / "solver" / "megaminx"


class MegaminxSolver:
    def __init__(self, folder: Path = FILES) -> None:
        self.dir = folder
        self.status = SolverStatus()
        self._lock = threading.Lock()

    def load(self) -> SolverStatus:
        from scanner.qladder import QLadder

        with self._lock:
            if self.status.state in ("ready", "missing"):
                return self.status
            if not (self.dir / "solver.json").exists():
                self.status = SolverStatus("missing", f"No Megaminx solver in {self.dir}: run tools/export_solver.py --puzzle megaminx, or download it (see the README).")
                return self.status
            t0 = time.time()
            try:
                self.ladder = QLadder(self.dir)
                self.status = SolverStatus("ready", f"Loaded in {time.time() - t0:.1f} s from {self.dir}")
            except Exception as err:  # shown in the app
                self.status = SolverStatus("error", f"{type(err).__name__}: {err}")
            return self.status

    def solve(self, observation) -> dict:
        if self.load().state != "ready":
            raise SolverNotReady(self.status.detail)
        state = np.asarray(observation, dtype=np.int64)
        t0 = time.time()
        with self._lock:
            word, per_rung = self.ladder.solve(state)
        if not np.array_equal(self.ladder.apply(state, word), self.ladder.goal):
            raise AssertionError("the solution does not solve the state on the solver's tables")
        names, inv = self.ladder.names, self.ladder.inverse
        moves = []
        for b, e in self.ladder.alg.runs(word):
            name = names[b] if e > 0 else names[inv[b]]
            moves.append({"face": name.rstrip("'"), "amount": -abs(e) if name.endswith("'") else abs(e)})
        text = " ".join(m["face"] + ("2" if abs(m["amount"]) == 2 else "") + ("'" if m["amount"] < 0 else "") for m in moves)
        return {"word": text, "moves": moves, "turns": len(moves), "fifths": len(word), "seconds": round(time.time() - t0, 2),
                "verified": True, "source": "solver", "detail": {"perRung": {r.name: c for r, c in zip(self.ladder.rungs, per_rung)}}}


def _make_vision():
    from .vision import MegaminxVision

    return MegaminxVision()


class MegaminxPuzzle(Puzzle):
    id, key, title = "megaminx", "megaminx", "Megaminx"
    photos = 12
    keypoints = 5

    def __init__(self, solver: MegaminxSolver | None = None) -> None:
        super().__init__(load_layout(), solver or MegaminxSolver(), _make_vision)
        self.extra = {"/from-moves": self.from_moves}

    def colours(self, paint):
        return None                                             # the scheme is read from the centres

    def live(self, v, image, quad) -> dict:
        probs = v.read(image, quad, looks=1)
        p = probs.max(1)
        return {"unsure": int((p < CHECK_SURE).sum()), "minProb": round(float(p.min()), 4), "labels": probs.argmax(1).tolist()}

    def scan(self, v, images, names, quads, confidence, colours) -> dict:
        from .vision import DOUBT_NATS, assemble, evidence, picture_order

        lay, geom = self.layout, v.geom
        points = [picture_order(q) for q in quads]
        readings = [v.read(im, p, looks=1) for im, p in zip(images, points)]
        ans = v.find(readings)
        if not (ans.decode.legal and ans.margin >= DOUBT_NATS):
            readings = [v.read(im, p) for im, p in zip(images, points)]
            ans = v.find(readings)
        logp = assemble([evidence(r) for r in readings], ans.frames, geom, lay.n_positions)
        to_model = np.argsort(ans.paint)                        # actual colour -> model colour
        photos = []
        for i, k in enumerate(ans.frames):
            f, t = divmod(int(k), 5)
            flat, pts = v.flatten(images[i], points[i])
            cls = readings[i].argmax(1)
            shown = np.where(cls < 12, to_model[np.minimum(cls, 11)], cls)
            photos.append({
                "shot": i, "name": names[i], "face": lay.face_names[f], "faceIndex": f, "turn": t,
                "quad": fractions(points[i], images[i]), "locateConfidence": round(float(confidence[i]), 4), "flat": jpeg_data_url(flat),
                "positions": [{"position": int(geom.position_of[f, t][j]), "x": round(float(pts[j][0] / 448), 4), "y": round(float(pts[j][1] / 448), 4),
                               "flat": bool(geom.flat[j]), "read": int(shown[j]), "prob": round(float(readings[i][j].max()), 4)} for j in range(geom.n)],
            })
        paint = [int(c) for c in ans.paint]
        changed = [{"model": lay.colour_names[m], "cube": lay.colour_names[c]} for m, c in enumerate(paint) if c != m]
        return {"decode": decode_json(ans.decode), "margin": round(ans.margin, 2) if np.isfinite(ans.margin) else None,
                "doubtful": ans.margin < DOUBT_NATS, "read": to_model[logp.argmax(1)].tolist(),
                "readProb": [round(float(x), 4) for x in np.exp(logp.max(1))],
                "colours": {"paint": paint, "kind": "other" if changed else "default", "usual": not changed, "changed": changed},
                "alternatives": [], "photos": photos}

    def decode(self, body: dict) -> dict:
        return decode_json(decode_exact(ints(body, "observation", self.layout.n_positions, 0, 11), self.layout))

    def from_moves(self, body: dict) -> dict:
        text = str(body.get("moves", ""))[:4000]
        word = []
        for tok in text.split():
            m = re.fullmatch(r"([A-Z]+)(2?)('?)", tok.upper().replace("’", "'"))
            if not m or m.group(1) not in self.layout.move_names:
                raise HTTPException(422, f"Not a Megaminx move: {tok}")
            idx = self.layout.move_names.index(m.group(1)) + (1 if m.group(3) else 0)
            word += [idx] * (2 if m.group(2) else 1)
        return {"observation": self.layout.apply(self.layout.solved, word).tolist(), "moves": len(word)}

    def solve(self, body: dict) -> dict:
        obs = ints(body, "observation", self.layout.n_positions, 0, 11)
        d = decode_exact(obs, self.layout)
        if not d.legal:
            raise HTTPException(409, "This is not a state the moves can reach: " + " ".join(p["message"] for p in d.problems))
        try:
            return self.solver.solve(obs)
        except NotSolvable:
            raise
