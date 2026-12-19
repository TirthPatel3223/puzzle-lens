"""Score the Curvy Copter Plus's networks the way they are used: from the picture alone.

    python -m scanner.vision.evaluate photos --puzzle curvy --data ../puzzle-data/curvy/v1/val
    python -m scanner.vision.evaluate scans  --puzzle curvy --data ../puzzle-data/curvy/v1/scans
    python -m scanner.vision.evaluate real   --puzzle curvy          # labelled real scans kept from the app

``photos``  every picture is located and read with no help: how far off the edge midpoints are, and how often each
            kind of answer (a colour, empty, hidden) is right.
``scans``   every six-photo scan goes through the whole pipeline with its photos shuffled (locate, read, work out
            which face each photo is and which way up, decode) and is compared with the truth; cube-shaped and
            jumbled scans are counted apart, and so are those with a sticker no photo sees.
``real``    the same for real photos kept from the app's Check step (data/real/curvy/scans).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from scanner.core.colours import find_class

from ..layout import EMPTY, load_layout
from .dataset import Photos
from .geometry import HIDDEN, face_geometry, keypoint_turn, quad_side
from .pipeline import DOUBT_NATS, CurvyVision


def _pct(xs: list) -> float | None:
    return round(100 * float(np.mean(xs)), 2) if xs else None


def _twist_pairs(lay) -> list[tuple[int, int]]:
    """(flat position, twisted position) of every small triangle slot and each of its two twisted poses."""
    flat_of = {int(lay.pose_placement[x]): int(lay.pose_positions[x, 0]) for x in lay.home_poses if lay.pose_kind[x] == 3}
    return [(flat_of[pl], int(lay.pose_positions[x, 0])) for x, pl in lay.twisted_triangles.items()]


def evaluate_photos(vision: CurvyVision, photos: Photos, limit: int | None = None, true_points: bool = False) -> dict:
    geom = vision.geom
    lay = vision.layout
    pairs = _twist_pairs(lay)
    twist = {"twisted triangle read as twisted": [], "flat triangle read as flat": []}
    n = len(photos) if limit is None else min(limit, len(photos))
    hits = defaultdict(list)
    point_err = []
    by_kind = defaultdict(list)
    t0 = time.time()
    for i in range(n):
        img = photos.image(i)
        truth = photos.keypoints[i]
        if true_points:
            pts, turn = keypoint_turn(truth)
        else:
            pts, _ = vision.locate(img)
            d = np.linalg.norm(truth[:, None] - pts[None], axis=2)
            point_err.append(float(d.min(1).max() / quad_side(truth)))
            # The frame the found points give: the face keypoint the first one is nearest to.
            turn = int(np.argmin(np.linalg.norm(truth - pts[0], axis=1)))
        pred = vision.read(img, pts).argmax(1)
        lab = photos.face_labels(i, geom, turn)
        # Flat or twisted, for every small triangle slot this photo reads whose sticker it really sees: right when
        # the sticker is read where it is (a colour) and nothing where it is not.
        where = {int(p): j for j, p in enumerate(geom.position_of[int(photos.faces[i]), turn])}
        content = photos.content(i)
        for flat, tw in pairs:
            if flat not in where or tw not in where:
                continue
            jf, jt = where[flat], where[tw]
            if content[tw] != EMPTY and lab[jt] < 6:
                twist["twisted triangle read as twisted"].append(bool(pred[jt] < 6 and pred[jf] == EMPTY))
            elif content[flat] != EMPTY and lab[jf] < 6 and content[tw] == EMPTY:
                twist["flat triangle read as flat"].append(bool(pred[jf] < 6 and pred[jt] == EMPTY))
        for name, mask in (("colour", lab < 6), ("empty", lab == EMPTY), ("hidden", lab == HIDDEN)):
            if mask.any():
                hits[name].append(float((pred[mask] == lab[mask]).mean()))
        hits["sticker or not"].append(float(((pred == EMPTY) == (lab == EMPTY)).mean()))
        ok = bool((pred == lab).all())
        hits["whole photo"].append(ok)
        by_kind[str(photos.kind[i])].append(ok)
    out = {
        "pictures": n,
        "seconds per picture": round((time.time() - t0) / max(1, n), 3),
        "accuracy %": {k: round(100 * float(np.mean(v)), 3) for k, v in hits.items()},
        "whole photo % by state": {k: round(100 * float(np.mean(v)), 2) for k, v in sorted(by_kind.items())},
        "small triangles, flat or twisted in their slots": {k: {"%": _pct(v), "cases": len(v)} for k, v in twist.items()},
    }
    if point_err:
        e = np.array(point_err)
        out["worst midpoint error, % of the midpoint spacing"] = {"median": round(100 * float(np.median(e)), 2),
                                                                  "p95": round(100 * float(np.quantile(e, 0.95)), 2),
                                                                  "over 6%": round(100 * float((e > 0.06).mean()), 2)}
    return out


def _unseen(lay, geom, photos: Photos, idx: list[int]) -> int:
    """Stickers of a scan's state that no photo of it really sees."""
    poses = photos.poses[idx[0]].astype(np.int64)
    occ = lay.observe(poses) != EMPTY
    seen = np.zeros(lay.n_positions, dtype=bool)
    for i in idx:
        p = geom.position_of[int(photos.faces[i]), 0]
        seen[p] |= photos.visible[i, p]
    return int((occ & ~seen).sum())


def evaluate_scans(vision: CurvyVision, photos: Photos, limit: int | None = None, shuffle_seed: int = 0) -> dict:
    lay = vision.layout
    geom = face_geometry(lay)
    scans = defaultdict(list)
    for i in range(len(photos)):
        scans[int(photos.scan[i])].append(i)
    ids = sorted(s for s in scans if s >= 0 and len(scans[s]) == 6)[:limit]
    rng = np.random.default_rng(shuffle_seed)
    rows = []
    t0 = time.time()
    for s in ids:
        idx = sorted(scans[s], key=lambda i: int(photos.shot[i]))
        paint = tuple(int(x) for x in photos.paint[idx[0]])
        shown = photos.content(idx[0])
        order = rng.permutation(6)
        result = vision.scan([photos.image(idx[j]) for j in order])
        d = result.decode
        seen = result.colours.to_cube(d.observation) if d.observation is not None else None
        # Right when the decoded state, painted in the layout found, shows what the puzzle shows, perhaps turned as a
        # whole: a colour layout is only known up to a whole-puzzle turn, and so is the state read with it (solving it
        # solves the puzzle held that way).
        exact = bool(seen is not None and lay.same_up_to_rotation(seen, shown))
        layout_right = lay.colour_layouts[find_class(lay.colour_layouts, paint, lay.colour_actions)] == result.colours
        faces_ok = [int(photos.faces[idx[j]]) for j in order] == list(result.faces)
        poses = photos.poses[idx[0]].astype(np.int64)
        rows.append({"scan": s, "exact": exact, "legal": d.legal, "faces right": faces_ok, "margin": result.margin,
                     "cube shape": lay.is_cube_shape(poses), "out of shape": lay.pieces_out_of_shape(poses),
                     "unseen stickers": _unseen(lay, geom, photos, idx),
                     "usual colours": paint == tuple(range(6)), "colour layout right": layout_right,
                     "wrong positions": (0 if exact else int((seen != shown).sum())) if seen is not None else None,
                     "repaired": bool(d.repairs), "setting": str(photos.setting[idx[0]])})
    n = len(rows)
    if not n:
        return {"scans": 0, "note": "no complete six-photo scans in this folder (render them with gen_dataset.py --scans)"}
    m = np.array([r["margin"] for r in rows])
    wrong = [r for r in rows if not r["exact"]]
    sel = lambda f: [r["exact"] for r in rows if f(r)]  # noqa: E731
    return {
        "scans": n,
        "seconds per scan": round((time.time() - t0) / n, 2),
        "exactly right %": round(100 * float(np.mean([r["exact"] for r in rows])), 2),
        "exactly right %, cube-shaped": _pct(sel(lambda r: r["cube shape"])),
        "exactly right %, jumbled": _pct(sel(lambda r: not r["cube shape"])),
        "exactly right %, every sticker seen by some photo": _pct(sel(lambda r: r["unseen stickers"] == 0)),
        "exactly right %, a sticker no photo sees": _pct(sel(lambda r: r["unseen stickers"] > 0)),
        "decoded to a legal state %": round(100 * float(np.mean([r["legal"] for r in rows])), 2),
        "faces worked out right %": round(100 * float(np.mean([r["faces right"] for r in rows])), 2),
        "colour layout right %": round(100 * float(np.mean([r["colour layout right"] for r in rows])), 2),
        "exactly right %, usual colours": _pct(sel(lambda r: r["usual colours"])),
        "exactly right %, stickered another way": _pct(sel(lambda r: not r["usual colours"])),
        "mean wrong positions per scan": round(float(np.mean([r["wrong positions"] or 0 for r in rows])), 3),
        "margin (nats)": {"min": round(float(m.min()), 2), "median": round(float(np.median(m)), 2)},
        "flagged as doubtful %": round(100 * float((m < DOUBT_NATS).mean()), 2),
        "wrong scans that were flagged": f"{sum(r['margin'] < DOUBT_NATS for r in wrong)} of {len(wrong)}",
        "failures": wrong[:25],
    }


def evaluate_real(vision: CurvyVision, folder: Path, limit: int | None = None) -> dict:
    """The real scans kept from the app (data/real/curvy/scans/<id>: shot0-5.jpg and scan.json with the checked
    state), read again with the current networks."""
    import cv2

    lay = load_layout()
    dirs = sorted(p for p in Path(folder).iterdir() if (p / "scan.json").exists()) if Path(folder).is_dir() else []
    rows = []
    t0 = time.time()
    for d in dirs:
        meta = json.loads((d / "scan.json").read_text(encoding="utf-8"))
        labels = meta.get("labels")
        if not labels:
            continue
        images = [cv2.cvtColor(cv2.imread(str(d / f"shot{i}.jpg")), cv2.COLOR_BGR2RGB) for i in range(6)]
        result = vision.scan(images)
        truth = np.array(labels["observation"], dtype=np.int64)
        dec = result.decode
        rows.append({"scan": d.name, "source": labels.get("source", "checked"),
                     "exact": bool(dec.observation is not None and np.array_equal(dec.observation, truth)),
                     "wrong positions": int((dec.observation != truth).sum()) if dec.observation is not None else None,
                     "margin": round(result.margin, 1)})
        if limit is not None and len(rows) >= limit:
            break
    n = len(rows)
    if not n:
        return {"scans": 0, "note": f"no labelled scans in {folder}: keep some from the app's Check step first"}
    return {
        "scans": n,
        "seconds per scan": round((time.time() - t0) / n, 2),
        "exactly right %": round(100 * float(np.mean([r["exact"] for r in rows])), 2),
        "mean wrong positions per scan": round(float(np.mean([r["wrong positions"] or 0 for r in rows])), 3),
        "per scan": rows,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m scanner.vision.evaluate --puzzle curvy", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["photos", "scans", "real"])
    ap.add_argument("--data", help="dataset folder (real: default data/real/curvy/scans)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--checkpoints", help="folder with locator.pt and reader.pt (default data/checkpoints/curvy)")
    ap.add_argument("--true-points", action="store_true", help="photos: give the reader the true edge midpoints instead of the locator's")
    ap.add_argument("--out", help="also write the report here as JSON")
    ap.add_argument("--device", help="cuda or cpu (default: the GPU if there is one)")
    args = ap.parse_args(argv)
    vision = CurvyVision(Path(args.checkpoints) if args.checkpoints else None, device=args.device).load()
    if args.what == "real":
        from scanner.paths import real_dir

        report = evaluate_real(vision, Path(args.data) if args.data else real_dir("curvy") / "scans", args.limit)
    else:
        if not args.data:
            ap.error("--data is needed for photos and scans")
        photos = Photos(args.data)
        report = evaluate_photos(vision, photos, args.limit, args.true_points) if args.what == "photos" else evaluate_scans(vision, photos, args.limit)
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
