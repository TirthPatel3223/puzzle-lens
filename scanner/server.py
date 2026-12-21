"""The local server: the app (web/dist) and every puzzle's endpoints at /api/<puzzle id>/.

    GET  /api/health                 every puzzle's status
    GET  .../health                  one puzzle's: networks and solver
    POST .../solver/load, vision/load   start loading in the background
    POST .../vision/locate           a photo -> the face's keypoints (fractions of the picture) (+ preview)
    POST .../vision/check            a live webcam frame -> keypoints and a quick reading (nothing is kept)
    POST .../vision/scan             six photos (Megaminx twelve), any order and any way up -> the decoded state and colour layout
    POST .../decode                  a hand-edited state -> legal or what is wrong
    POST .../solve                   a state -> a verified solution
    plus each puzzle's own (``Puzzle.extra``): Maltese /from-array, Tangram /from-moves, Curvy /from-poses and /check
Colours are always the model's; a scan also says the cube's colour layout (``colours.paint``) for painting.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Callable

import numpy as np
from fastapi import APIRouter, Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from scanner import __version__
from scanner.colours import ColourLayout, representative
from scanner.common import WEB_DIST, LazyVision, NotSolvable, SolverNotReady, checkpoints_dir, fractions, preview, read_photo

#: A live check reads the face only when the locator is at least this sure there is one.
CHECK_MIN_CONFIDENCE = 0.3


class Puzzle:
    """One puzzle's server side. Subclasses set id, key, title, layout, solver, and the methods below."""
    id = key = title = ""
    extra: dict[str, Callable[[dict], dict]] = {}
    #: photos in a scan (one per face) and keypoints per photo
    photos, keypoints = 6, 4

    def __init__(self, layout, solver, vision_factory: Callable) -> None:
        self.layout, self.solver = layout, solver
        self.vision = LazyVision(vision_factory)

    def health(self) -> dict:
        return {"puzzle": self.id, "solver": self.solver.status.to_json(), "vision": self.vision.status(checkpoints_dir(self.key))}

    def colours(self, paint) -> ColourLayout:
        try:
            return representative(self.layout.colour_layouts, paint, self.layout.colour_actions)
        except (ValueError, TypeError) as err:
            raise HTTPException(422, f"colours must be a list of the six colours: {err}") from err

    def live(self, v, image: np.ndarray, quad: np.ndarray) -> dict:
        raise NotImplementedError

    def scan(self, v, images: list, names: list[str], quads: list, confidence: list[float], colours: ColourLayout | None) -> dict:
        raise NotImplementedError

    def decode(self, body: dict) -> dict:
        raise NotImplementedError

    def solve(self, body: dict) -> dict:
        raise NotImplementedError


def router(p: Puzzle) -> APIRouter:
    r = APIRouter()
    lazy = p.vision

    @r.get("/health")
    def health() -> dict:
        return {"ok": True, **p.health()}

    @r.post("/solver/load")
    def solver_load() -> dict:
        if p.solver.status.state == "not-loaded":
            p.solver.status.state = "loading"
            threading.Thread(target=p.solver.load, daemon=True).start()
        return p.solver.status.to_json()

    @r.post("/vision/load")
    def vision_load() -> dict:
        lazy.load_in_background()
        return {"started": True}

    @r.post("/vision/locate")
    def locate(photo: UploadFile = File(...)) -> dict:
        image = read_photo(photo.file.read())
        v = lazy.get()
        with lazy.lock:
            quad, confidence = v.locate(image)
        h, w = image.shape[:2]
        return {"width": w, "height": h, "quad": fractions(quad, image), "confidence": round(confidence, 4), "preview": preview(image)}

    @r.post("/vision/check")
    def check(photo: UploadFile = File(...)) -> dict:
        image = read_photo(photo.file.read())
        v = lazy.get()
        with lazy.lock:
            quad, confidence = v.locate(image)
            reading = p.live(v, image, quad) if confidence >= CHECK_MIN_CONFIDENCE else None
        h, w = image.shape[:2]
        return {"width": w, "height": h, "quad": fractions(quad, image), "confidence": round(confidence, 4), "reading": reading}

    @r.post("/vision/scan")
    def scan(photos: list[UploadFile] = File(...), quads: str | None = Form(default=None), colours: str | None = Form(default=None)) -> dict:
        """One photo of each face (six; the Megaminx twelve). ``quads``: optional JSON, per photo its keypoints as
        fractions (or null to have them found). ``colours``: optional JSON, the cube's colour layout when the person
        chose one."""
        n = p.photos
        if len(photos) != n:
            raise HTTPException(422, f"A scan is {n} photos, one of each face; got {len(photos)}.")
        images = [read_photo(f.file.read()) for f in photos]
        names = [f.filename or f"photo {i + 1}" for i, f in enumerate(photos)]
        try:
            given = json.loads(quads) if quads else [None] * n
            forced = p.colours(json.loads(colours)) if colours else None
            if len(given) != n:
                raise ValueError
        except ValueError as err:
            raise HTTPException(422, f"quads must be a JSON list of {n} entries, colours a JSON list of the colours") from err
        v = lazy.get()
        t0 = time.time()
        with lazy.lock:
            px, confidence = [], []
            for image, q in zip(images, given):
                h, w = image.shape[:2]
                quad, c = v.locate(image) if q is None else (np.asarray(q, dtype=np.float64).reshape(p.keypoints, 2) * np.array([w, h]), 1.0)
                px.append(quad)
                confidence.append(c)
            out = p.scan(v, images, names, px, confidence, forced)
        return {"seconds": round(time.time() - t0, 2), **out}

    @r.post("/decode")
    def decode(body: dict = Body(...)) -> dict:
        return p.decode(body)

    @r.post("/solve")
    def solve(body: dict = Body(...)) -> dict:
        try:
            return p.solve(body)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        except NotSolvable as err:
            raise HTTPException(409, f"The solver cannot reach this state: {err}") from err
        except SolverNotReady as err:
            raise HTTPException(503, str(err)) from err
        except (AssertionError, RuntimeError) as err:            # a solution that failed its replay is never shown
            raise HTTPException(500, f"The solver's answer was refused: {err}") from err

    def endpoint(fn: Callable[[dict], dict]):
        def call(body: dict = Body(...)) -> dict:
            return fn(body)
        return call

    for path, fn in p.extra.items():
        r.add_api_route(path, endpoint(fn), methods=["POST"])
    return r


def create_app(puzzles: list[Puzzle] | None = None) -> FastAPI:
    from scanner.curvy import CurvyPuzzle
    from scanner.maltese import MaltesePuzzle
    from scanner.megaminx import MegaminxPuzzle
    from scanner.tangram import TangramPuzzle

    app = FastAPI(title="Puzzle Lens", version=__version__)
    puzzles = puzzles or [MaltesePuzzle(), TangramPuzzle(), CurvyPuzzle(), MegaminxPuzzle()]
    app.state.puzzles = {p.id: p for p in puzzles}

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "version": __version__, "puzzles": {p.id: p.health() for p in puzzles}}

    for p in puzzles:
        app.include_router(router(p), prefix=f"/api/{p.id}")

    @app.middleware("http")
    async def isolate(request, call_next):
        """Cross-origin isolation: the page's networks (ONNX Runtime Web) may then use several CPU threads."""
        response = await call_next(request)
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        return response

    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app
