"""What every puzzle's server side shares: paths, a solver's status, the networks loaded lazily, photos in and out."""
from __future__ import annotations

import base64
import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "shared"
#: Trained networks and solver ladders (not versioned).
DATA = Path(os.environ.get("CUBE_SCANNER_DATA", ROOT / "data"))
WEB_DIST = ROOT / "web" / "dist"

try:                                   # iPhone photos (HEIC), when pillow-heif is installed
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:                    # pragma: no cover
    pass


def checkpoints_dir(puzzle: str) -> Path:
    """data/checkpoints/<puzzle>; the Maltese Gear Cube's are in data/checkpoints itself unless that folder exists."""
    d = DATA / "checkpoints" / puzzle
    return DATA / "checkpoints" if puzzle == "maltese" and not d.exists() else d


@dataclass
class SolverStatus:
    state: str = "not-loaded"              # not-loaded | loading | ready | missing | error
    detail: str = ""

    def to_json(self) -> dict:
        return {"state": self.state, "detail": self.detail}


class NotSolvable(Exception):
    """The solver's moves cannot reach the state (or the search found nothing)."""


class SolverNotReady(RuntimeError):
    """The solver is missing or failed to load."""


class LazyVision:
    """A puzzle's networks, created by ``factory`` on first use (importing torch takes seconds)."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self.factory = factory
        self.lock = threading.Lock()
        self.vision = None
        self.error: str | None = None

    def get(self) -> Any:
        with self.lock:
            if self.vision is None:
                self.vision = self.factory()
            v = self.vision
            missing = [k for k, ok in v.available().items() if not ok]
            if missing:
                raise HTTPException(503, f"No trained {' or '.join(missing)} in {v.dir}: download the checkpoints (see the README).")
            v.load()
            return v

    def load_in_background(self) -> None:
        def work() -> None:
            try:
                self.get()
                self.error = None
            except HTTPException as err:
                self.error = err.detail
            except Exception as err:          # pragma: no cover - shown in the app
                self.error = f"{type(err).__name__}: {err}"

        threading.Thread(target=work, daemon=True).start()

    def status(self, folder: Path) -> dict:
        v = self.vision
        return {"locator": (folder / "locator.pt").exists(), "reader": (folder / "reader.pt").exists(),
                "loaded": bool(v is not None and getattr(v, "reader", None) is not None),
                "device": str(v.device) if v is not None else None, "error": self.error}


def read_photo(data: bytes, max_side: int = 2400) -> np.ndarray:
    """An uploaded photo as RGB uint8, the right way up, its longer side at most ``max_side``."""
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError) as err:
        raise HTTPException(415, "That file is not a picture this tool can read (JPEG, PNG, WebP or HEIC).") from err
    if max(im.size) > max_side:
        f = max_side / max(im.size)
        im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
    return np.asarray(im)


def jpeg_data_url(rgb: np.ndarray, quality: int = 86) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode a picture")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def preview(rgb: np.ndarray, side: int = 520) -> str:
    f = side / max(rgb.shape[:2])
    return jpeg_data_url(cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else rgb, 82)


def fractions(points: np.ndarray, image: np.ndarray, digits: int = 5) -> list:
    """Pixel points as fractions of the picture."""
    h, w = image.shape[:2]
    return (np.asarray(points, dtype=np.float64) / np.array([w, h])).round(digits).tolist()


def ints(body: dict, key: str, n: int, lo: int, hi: int, what: str = "") -> np.ndarray:
    """``body[key]`` as n integers in lo..hi, or a 422 that says what is wrong."""
    v = body.get(key)
    if not isinstance(v, list) or len(v) != n or not all(isinstance(x, int) and lo <= x <= hi for x in v):
        raise HTTPException(422, f"{key} must be {n} whole numbers {lo}-{hi}{what}")
    return np.array(v, dtype=np.int64)


def rounded(a) -> list[float]:
    return [round(float(x), 4) for x in a]
