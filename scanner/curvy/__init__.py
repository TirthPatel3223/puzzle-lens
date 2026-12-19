"""The Curvy Copter Plus: endpoints. A state is one pose per piece (the solver's pose ids, shared/curvy/layout.json);
observations are one value per position (696): colour 0-5 or 6 for no sticker."""
from __future__ import annotations

import numpy as np
from fastapi import HTTPException

from scanner.colours import page_json
from scanner.common import SolverNotReady, fractions, ints, jpeg_data_url
from scanner.server import Puzzle

from .decode import CurvyDecode, Problem, decode_exact
from .layout import EMPTY, load_layout
from .solver import CurvySolverService

CHECK_SURE = 0.85


def _make_vision():
    from .vision import CurvyVision

    return CurvyVision()


class CurvyPuzzle(Puzzle):
    id, key, title = "curvy-copter-plus", "curvy", "Curvy Copter Plus"

    def __init__(self, solver: CurvySolverService | None = None) -> None:
        super().__init__(load_layout(), solver or CurvySolverService(), _make_vision)
        self.extra = {"/from-poses": self.from_poses, "/check": self.check}

    def verify(self, d: CurvyDecode) -> CurvyDecode:
        """A jumbled state is checked with the solver's shape walk when the solver is loaded (cube-shaped ones are
        checked by their twists already); without the solver it stays unverified (``checked`` empty)."""
        if d.poses is None or d.checked == "twists" or not d.legal or self.solver.status.state != "ready":
            return d
        try:
            c = self.solver.check(d.poses)
        except (SolverNotReady, RuntimeError, ValueError):
            return d
        d.checked = "shape walk"
        if not c["reachable"]:
            d.legal = False
            d.problems.append(Problem("shape", "No way back to the cube shape was found from this shape: some piece is probably read in "
                                      "the wrong place. Check the stickers sticking out."))
        elif not c["twists"]:
            d.legal = False
            d.problems.append(Problem("twist", "The corners' twists do not add up: one corner (or a small triangle in a corner's place) is "
                                      "turned in its place."))
        return d

    def live(self, v, image, quad) -> dict:
        probs = v.read(image, quad, looks=1)
        p = probs.max(1)
        return {"unsure": int((p < CHECK_SURE).sum()), "minProb": round(float(p.min()), 4), "labels": probs.argmax(1).tolist()}

    def scan(self, v, images, names, quads, confidence, colours) -> dict:
        from scanner.vision import evidence

        from .vision import DOUBT_NATS, picture_order

        lay, geom = self.layout, v.geom
        points = [picture_order(q) for q in quads]
        readings = [v.read(im, p) for im, p in zip(images, points)]
        ans = v.find(readings, colours)
        cl = ans.colours
        logp = v.assemble([cl.model_columns(evidence(r)) for r in readings], ans.faces, ans.turns)
        d = self.verify(ans.decode)
        photos = []
        for i, (f, t) in enumerate(zip(ans.faces, ans.turns)):
            flat, pts = v.flatten(images[i], points[i], t)
            shown = cl.to_model(readings[i].argmax(1))
            photos.append({
                "shot": i, "name": names[i], "face": lay.face_names[f], "faceIndex": int(f), "turn": int(t),
                "quad": fractions(points[i], images[i]), "locateConfidence": round(float(confidence[i]), 4), "flat": jpeg_data_url(flat),
                "positions": [{"position": int(geom.position_of[f, t][j]), "x": round(float(pts[j][0] / 448), 4), "y": round(float(pts[j][1] / 448), 4),
                               "flat": bool(geom.flat[j]), "read": int(shown[j]), "prob": round(float(readings[i][j].max()), 4)} for j in range(geom.n)],
            })
        return {"decode": d.to_json(), "margin": round(ans.margin, 2) if np.isfinite(ans.margin) else None, "doubtful": ans.margin < DOUBT_NATS,
                "read": logp.argmax(1).tolist(), "readProb": [round(float(x), 4) for x in np.exp(logp.max(1))],
                "colours": page_json(cl, lay.colour_names), "alternatives": [page_json(c, lay.colour_names, n) for c, n in ans.alternatives],
                "photos": photos}

    def _poses(self, body: dict) -> np.ndarray:
        poses = ints(body, "poses", self.layout.n_pieces, 0, self.layout.n_poses - 1)
        problems = self.layout.check_state(poses)
        if problems:
            raise HTTPException(422, "; ".join(problems))
        return poses

    def decode(self, body: dict) -> dict:
        return self.verify(decode_exact(ints(body, "observation", self.layout.n_positions, 0, EMPTY), self.layout)).to_json()

    def from_poses(self, body: dict) -> dict:
        poses = self._poses(body)
        return {"poses": poses.tolist(), "observation": self.layout.observe(poses).tolist(), "cubeShape": self.layout.is_cube_shape(poses),
                "outOfShape": self.layout.pieces_out_of_shape(poses)}

    def check(self, body: dict) -> dict:
        try:
            return self.solver.check(self._poses(body))
        except SolverNotReady as err:
            raise HTTPException(503, str(err)) from err

    def solve(self, body: dict) -> dict:
        return self.solver.solve(self._poses(body), beam=body.get("beam"))
