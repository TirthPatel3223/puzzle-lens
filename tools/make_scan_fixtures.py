"""What the Python vision makes of real scans, for the browser port's tests (web/tests/scan.test.ts).

    python tools/make_scan_fixtures.py OUT_DIR [--limit N]

For every saved scan in data/real (Maltese: data/real/pending, Tangram: data/real/tangram/pending, Curvy:
data/real/curvy/pending; the Megaminx, until it has real ones, its rendered scans) it writes OUT_DIR/<puzzle>/<scan id>/: each photo as decoded here (shotK.rgb: raw RGB bytes,
so both sides read the same pixels) and python.json: per photo the located keypoints and a one-look reading at them,
and the full scan's answer. The networks run on the CPU. Point the tests at it with SCAN_FIXTURES=OUT_DIR.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scanner.common import DATA, read_photo  # noqa: E402

SOURCES = {"maltese": DATA / "real" / "pending", "tangram": DATA / "real" / "tangram" / "pending", "curvy": DATA / "real" / "curvy" / "pending",
           "megaminx": DATA / "real" / "megaminx" / "pending"}
#: Without real scans, rendered ones (tools/gen_dataset.py on branch full-version: images/ and meta.jsonl).
RENDERED = {"megaminx": Path.home() / "cube_scanner_data" / "megaminx" / "v1" / "scans"}
SHOTS = {"megaminx": 12}


def scans_of(key: str, src: Path, limit: int) -> list[tuple[str, list[bytes]]]:
    """(scan id, its photos' bytes) per scan: saved real scans, else rendered ones."""
    n = SHOTS.get(key, 6)
    if src.is_dir():
        found = sorted(p for p in src.iterdir() if (p / "shot0.jpg").exists())[:limit]
        if found:
            return [(d.name, [(d / f"shot{k}.jpg").read_bytes() for k in range(n)]) for d in found]
    folder = RENDERED.get(key)
    if folder is None or not (folder / "meta.jsonl").exists():
        return []
    by_scan: dict[int, dict[int, Path]] = {}
    for line in (folder / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        by_scan.setdefault(r["scan"], {})[r["shot"]] = folder / r["file"]
    done = [s for s in sorted(by_scan) if len(by_scan[s]) == n][:limit]
    return [(f"rendered{s:04d}", [by_scan[s][k].read_bytes() for k in range(n)]) for s in done]


def strip(x):
    """The scan's answer without the flattened pictures (data URLs)."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != "flat"}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def puzzle_and_vision(key: str):
    if key == "maltese":
        from scanner.maltese import MaltesePuzzle
        from scanner.maltese.vision import MalteseVision
        return MaltesePuzzle(), MalteseVision(device="cpu").load()
    if key == "tangram":
        from scanner.tangram import TangramPuzzle
        from scanner.tangram.vision import TangramVision
        return TangramPuzzle(), TangramVision(device="cpu").load()
    if key == "megaminx":
        from scanner.megaminx import MegaminxPuzzle
        from scanner.megaminx.vision import MegaminxVision
        return MegaminxPuzzle(), MegaminxVision(device="cpu").load()
    from scanner.curvy import CurvyPuzzle
    from scanner.curvy.vision import CurvyVision
    return CurvyPuzzle(), CurvyVision(device="cpu").load()


def one_look(key: str, v, image, quad) -> dict:
    if key == "maltese":
        r = v.read(image, quad, looks=1)
        return {"cells": r.cells.round(6).tolist(), "gearColour": r.gear_colour.round(6).tolist(), "gearQuarter": r.gear_quarter.round(6).tolist()}
    if key == "curvy":
        from scanner.curvy.vision import picture_order
        quad = picture_order(quad)
    if key == "megaminx":
        from scanner.megaminx.vision import picture_order
        quad = picture_order(quad)
    return {"probs": v.read(image, quad, looks=1).round(6).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=3, help="scans per puzzle")
    ap.add_argument("--puzzle", action="append")
    a = ap.parse_args()
    for key, src in SOURCES.items():
        if a.puzzle and key not in a.puzzle:
            continue
        scans = scans_of(key, src, a.limit)
        if not scans:
            continue
        puzzle, v = puzzle_and_vision(key)
        n = SHOTS.get(key, 6)
        for name, raw in scans:
            out = a.out / key / name
            out.mkdir(parents=True, exist_ok=True)
            images, photos = [], []
            for k in range(n):
                image = read_photo(raw[k])
                (out / f"shot{k}.rgb").write_bytes(np.ascontiguousarray(image).tobytes())
                quad, conf = v.locate(image)
                images.append(image)
                photos.append({"width": image.shape[1], "height": image.shape[0], "quad": np.asarray(quad).tolist(), "confidence": float(conf),
                               "reading": one_look(key, v, image, quad)})
            quads = [np.asarray(p["quad"]) for p in photos]
            res = puzzle.scan(v, images, [f"shot{k}.jpg" for k in range(n)], quads, [p["confidence"] for p in photos], None)
            (out / "python.json").write_text(json.dumps({"photos": photos, "scan": strip(res)}), encoding="utf-8")
            print(f"{key} {name}: legal {res['decode']['legal']}")


if __name__ == "__main__":
    main()
