"""The Curvy Copter Plus's endpoints (mounted at /api/curvy-copter-plus).

    GET  /health              what is loaded
    POST /solver/load         start loading the solver in the background
    POST /vision/load         start loading the vision networks in the background
    POST /decode              {observation: 696 values} -> the state it is, or what is wrong
    POST /from-poses          {poses: 68 values} -> what that state shows (practice scrambles made by the page's engine)
    POST /check               {poses} -> can moves reach it? (the solver's shape walk, and the corners' twists)
    POST /solve               {poses} -> a solution: exact turns with their tokens ("UF+", "UF"), checked on the oracle
    POST /vision/locate       a photo -> the face's four edge midpoints as ``quad`` (+ a preview with ?preview=true)
    POST /vision/check        a live webcam frame -> the midpoints and a quick reading (nothing is kept)
    POST /vision/scan         six face-on photos, any order and any way up -> the decoded state and the cube's colour layout
    POST /scans/{id}/confirm  the checked state of a scan: kept with its photos as labelled real data

A state is one pose per piece (the solver's pose ids; shared/curvy/layout.json). Observations are one value per
position: colour 0-5 (white yellow green blue red orange) or 6 for no sticker there. **Colours are always the
model's**; a scan also says the cube's colour layout (``colours.paint``), and the page paints with it.
"""
from __future__ import annotations

import json
import threading
import time

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator

from scanner.core.colours import ColourLayout, page_json, representative
from scanner.core.photos import PendingScans, fractions, jpeg_data_url, preview, read_photo
from scanner.core.services import LazyVision, NotSolvable, SolverNotReady
from scanner.paths import checkpoints_dir, real_dir

from .decode import CurvyDecode, Problem, decode_exact
from .layout import EMPTY, load_layout
from .solver import CurvySolverService

ID = "curvy-copter-plus"
KEY = "curvy"
TITLE = "Curvy Copter Plus"
N_POSITIONS = 696
N_PIECES = 68

CHECK_MIN_CONFIDENCE = 0.3
CHECK_SURE = 0.85
FLAT = 448
FLAT_HALF = 1.6


class ObservationIn(BaseModel):
    observation: list[int] = Field(min_length=N_POSITIONS, max_length=N_POSITIONS)

    @field_validator("observation")
    @classmethod
    def _values(cls, v: list[int]) -> list[int]:
        if any(c < 0 or c > EMPTY for c in v):
            raise ValueError("each position is a colour 0-5 (white, yellow, green, blue, red, orange) or 6 for no sticker")
        return v


class ConfirmIn(ObservationIn):
    source: str = Field(default="checked", pattern="^(checked|known-scramble)$")
    colours: list[int] | None = Field(default=None, min_length=6, max_length=6)


class PosesIn(BaseModel):
    poses: list[int] = Field(min_length=N_PIECES, max_length=N_PIECES)


class SolveIn(PosesIn):
    beam: int | None = Field(default=None, ge=1, le=65536)


def colour_layout(paint: list[int] | None) -> ColourLayout:
    lay = load_layout()
    try:
        return representative(lay.colour_layouts, paint, lay.colour_actions)
    except ValueError as err:
        raise HTTPException(422, str(err)) from err


def _make_vision():
    from .vision.pipeline import CurvyVision

    return CurvyVision()


class CurvyService:
    id = ID
    key = KEY
    title = TITLE

    def __init__(self, solver: CurvySolverService | None = None, vision=None) -> None:
        self.layout = load_layout()
        self.solver = solver or CurvySolverService()
        self.vision = LazyVision(_make_vision, "python -m scanner.vision.train reader --puzzle curvy --data <dataset>", vision)
        self.scans = PendingScans(real_dir(KEY))

    def describe(self) -> dict:
        return {"id": ID, "key": KEY, "title": TITLE, "photos": 6}

    def health(self) -> dict:
        ck = checkpoints_dir(KEY)
        return {
            "puzzle": ID, "solver": self.solver.status.to_json(),
            "vision": self.vision.status({"locator": (ck / "locator.pt").exists(), "reader": (ck / "reader.pt").exists()}),
            "labelledScans": self.scans.labelled_count(),
        }

    def verify(self, d: CurvyDecode) -> CurvyDecode:
        """A jumbled state is checked with the solver's shape walk when the solver is loaded (cube-shaped ones
        are already checked by their twists). Without the solver it stays unverified (``checked`` empty)."""
        if d.poses is None or d.checked == "twists" or not d.legal or self.solver.status.state != "ready":
            return d
        try:
            c = self.solver.check(d.poses)
        except (SolverNotReady, RuntimeError, ValueError):
            return d
        d.checked = "shape walk"
        if not c.reachable:
            d.legal = False
            d.problems.append(Problem("shape", "No way back to the cube shape was found from this shape: some piece is probably "
                                      "read in the wrong place. Check the stickers sticking out."))
        elif not c.twists:
            d.legal = False
            d.problems.append(Problem("twist", "The corners' twists do not add up: one corner (or a small triangle in a corner's "
                                      "place) is turned in its place."))
        return d

    def router(self) -> APIRouter:
        r = APIRouter()
        lay = self.layout
        solver = self.solver
        lazy = self.vision
        scans = self.scans

        @r.get("/health")
        def health() -> dict:
            return {"ok": True, **self.health()}

        @r.post("/solver/load")
        def solver_load() -> dict:
            if solver.status.state == "not-loaded":
                solver.status.state = "loading"
                threading.Thread(target=solver.load, daemon=True).start()
            return solver.status.to_json()

        @r.post("/vision/load")
        def vision_load() -> dict:
            lazy.load_in_background()
            return {"started": True}

        @r.post("/decode")
        def decode(body: ObservationIn) -> dict:
            return self.verify(decode_exact(np.array(body.observation), lay)).to_json()

        @r.post("/from-poses")
        def from_poses(body: PosesIn) -> dict:
            poses = np.array(body.poses)
            problems = lay.check_state(poses)
            if problems:
                raise HTTPException(422, "; ".join(problems))
            return {"poses": poses.tolist(), "observation": lay.observe(poses).tolist(), "cubeShape": lay.is_cube_shape(poses),
                    "outOfShape": lay.pieces_out_of_shape(poses)}

        @r.post("/check")
        def check(body: PosesIn) -> dict:
            try:
                return solver.check(body.poses).to_json()
            except ValueError as err:
                raise HTTPException(422, str(err)) from err
            except SolverNotReady as err:
                raise HTTPException(503, str(err)) from err

        @r.post("/solve")
        def solve(body: SolveIn) -> dict:
            try:
                return solver.solve(body.poses, beam=body.beam).to_json()
            except ValueError as err:
                raise HTTPException(422, str(err)) from err
            except NotSolvable as err:
                raise HTTPException(409, f"The solver cannot reach this state: {err}") from err
            except SolverNotReady as err:
                raise HTTPException(503, str(err)) from err
            except (AssertionError, RuntimeError) as err:
                raise HTTPException(500, f"The solver's answer was refused: {err}") from err

        # -- vision -----------------------------------------------------------------------------

        @r.post("/vision/locate")
        def locate(photo: UploadFile = File(...), preview: bool = False) -> dict:   # noqa: F811 (the query flag)
            image = read_photo(photo.file.read())
            v = lazy.get()
            with lazy.lock:
                points, confidence = v.locate(image)
            h, w = image.shape[:2]
            out = {"width": w, "height": h, "quad": fractions(points, image), "confidence": round(confidence, 4)}
            if preview:
                out["preview"] = _preview(image)
            return out

        @r.post("/vision/check")
        def live(photo: UploadFile = File(...)) -> dict:
            """A live webcam frame: is there a face the networks can read? ``labels`` lets the page tell a face it
            already has (its 160 face positions as read, in the frame the midpoints give)."""
            image = read_photo(photo.file.read())
            v = lazy.get()
            with lazy.lock:
                points, confidence = v.locate(image)
                probs = v.read(image, points, looks=1) if confidence >= CHECK_MIN_CONFIDENCE else None
            h, w = image.shape[:2]
            out: dict = {"width": w, "height": h, "quad": fractions(points, image), "confidence": round(confidence, 4), "reading": None}
            if probs is not None:
                p = probs.max(1)
                out["reading"] = {"unsure": int((p < CHECK_SURE).sum()), "minProb": round(float(p.min()), 4), "labels": probs.argmax(1).tolist()}
            return out

        @r.post("/vision/scan")
        def scan(photos: list[UploadFile] = File(...), quads: str | None = Form(default=None),
                 colours: str | None = Form(default=None)) -> dict:
            """Six face-on photos, one of each face, in any order and any way up. ``quads`` is optional JSON: per
            photo its four edge midpoints as fractions of the picture (any order), or null to have them found.
            ``colours`` is optional JSON: the cube's colour layout (``paint``), when the person chose one."""
            if len(photos) != 6:
                raise HTTPException(422, f"A scan is six photos, one of each face; got {len(photos)}.")
            images = [read_photo(p.file.read()) for p in photos]
            names = [p.filename or f"photo {i + 1}" for i, p in enumerate(photos)]
            given: list = [None] * 6
            if quads:
                try:
                    given = json.loads(quads)
                    if len(given) != 6:
                        raise ValueError
                except ValueError as err:
                    raise HTTPException(422, "quads must be a JSON list of six entries (four edge midpoints each, or null)") from err
            forced = None
            if colours:
                try:
                    forced = colour_layout(json.loads(colours))
                except (ValueError, TypeError) as err:
                    raise HTTPException(422, "colours must be a JSON list of six colours") from err
            v = lazy.get()
            t0 = time.time()
            with lazy.lock:
                px, confidence = [], []
                for image, q in zip(images, given):
                    h, w = image.shape[:2]
                    if q is None:
                        pts, c = v.locate(image)
                    else:
                        pts, c = np.asarray(q, dtype=np.float64).reshape(4, 2) * np.array([w, h]), 1.0
                    px.append(pts)
                    confidence.append(c)
                result = v.scan(images, px, colours=forced)
                flats = [v.flatten(im, p, t, FLAT, FLAT_HALF) for im, p, t in zip(images, result.points, result.turns)]
            seconds = time.time() - t0
            from .vision.pipeline import assemble

            geom = v.geom
            cl = result.colours
            logp = assemble(result.evidence(), result.faces, result.turns, geom, lay.n_positions)
            read = logp.argmax(1)
            d = self.verify(result.decode)
            scan_id = scans.new(images, {
                "names": names, "faces": [lay.face_names[f] for f in result.faces], "turns": list(result.turns),
                "points": [fractions(p, im) for p, im in zip(result.points, images)],
                "sizes": [[im.shape[1], im.shape[0]] for im in images], "legal": d.legal, "margin": round(result.margin, 3),
                "read": read.tolist(), "decoded": d.poses.tolist() if d.poses is not None else None,
                "colours": list(cl.paint), "coloursKind": cl.kind,
            }, {"readings": np.stack(result.readings)})
            photos_out = []
            for i, (f, t) in enumerate(zip(result.faces, result.turns)):
                flat, pts = flats[i]
                probs = result.readings[i]
                shown = cl.to_model(probs.argmax(1))
                photos_out.append({
                    "shot": i, "name": names[i], "face": lay.face_names[f], "faceIndex": int(f), "turn": int(t),
                    "quad": fractions(result.points[i], images[i]), "locateConfidence": round(float(confidence[i]), 4),
                    "flat": jpeg_data_url(flat),
                    "positions": [
                        {"position": int(geom.position_of[f, t][j]), "x": round(float(pts[j][0] / FLAT), 4), "y": round(float(pts[j][1] / FLAT), 4),
                         "flat": bool(geom.flat[j]), "read": int(shown[j]), "prob": round(float(probs[j].max()), 4)}
                        for j in range(geom.n)
                    ],
                })
            return {
                "id": scan_id, "seconds": round(seconds, 2), "decode": d.to_json(),
                "margin": round(result.margin, 2) if np.isfinite(result.margin) else None, "doubtful": result.doubtful,
                "read": read.tolist(), "readProb": [round(float(x), 4) for x in np.exp(logp.max(1))],
                "colours": page_json(cl, lay.colour_names),
                "alternatives": [page_json(c, lay.colour_names, nats) for c, nats in result.alternatives],
                "photos": photos_out,
            }

        @r.post("/scans/{scan_id}/confirm")
        def confirm(scan_id: str, body: ConfirmIn) -> dict:
            meta = scans.read_meta(scan_id)
            obs = np.array(body.observation)
            checked = self.verify(decode_exact(obs, lay))
            if not checked.legal:
                raise HTTPException(409, "Only a legal state can be kept as a labelled scan: " + "; ".join(p.message for p in checked.problems))
            cl = colour_layout(body.colours if body.colours is not None else meta.get("colours"))
            meta["labels"] = {"source": body.source, "poses": checked.poses.tolist(), "observation": obs.tolist(),
                              "colours": list(cl.paint), "seen": cl.to_cube(obs).tolist()}
            if meta.get("read"):
                meta["readErrors"] = int((np.array(meta["read"]) != obs).sum())
            if meta.get("decoded"):
                meta["decodedRight"] = bool(np.array_equal(lay.observe(np.array(meta["decoded"])), obs))
            kept = scans.confirm(scan_id, meta)
            return {"saved": str(kept), "scans": scans.labelled_count(), "readErrors": meta.get("readErrors"), "decodedRight": meta.get("decodedRight")}

        return r


_preview = preview


def create_service(**kwargs) -> CurvyService:
    return CurvyService(**kwargs)
