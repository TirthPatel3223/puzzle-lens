"""Score the Megaminx's networks the way they are used: from the picture alone.

    python -m scanner.vision.evaluate photos --puzzle megaminx --data ../puzzle-data/megaminx/v1/val --out data/reports/megaminx_photos_v1.json
    python -m scanner.vision.evaluate scans  --puzzle megaminx --data ../puzzle-data/megaminx/v1/scans --out data/reports/megaminx_scans_v1.json

``photos``: the locator finds each face's corners, the reader reads the face there; per position, was it read right?
``scans``: twelve photos of one puzzle, any order: is the decoded state exactly the puzzle's? A puzzle stickered in
another scheme is compared as it looks (the scan may hold it another way up, with its colours named accordingly).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import Photos
from .geometry import face_geometry, keypoint_turn, quad_side
from .pipeline import MegaminxVision


def _position_rotations(vision: MegaminxVision) -> np.ndarray:
    """(60, 132): where each position goes under each rotation of the solid."""
    lay = vision.layout
    out = np.zeros((60, lay.n_positions), dtype=np.int64)
    for r, R in enumerate(vision.fit.rot):
        c = lay.centre @ R.T
        n = lay.normal @ R.T
        d = np.linalg.norm(c[:, None] - lay.centre[None], axis=2) + (1 - (n[:, None] * lay.normal[None]).sum(2))
        out[r] = d.argmin(1)
    return out


def photos(args) -> dict:
    v = MegaminxVision(device=args.device).load()
    ph = Photos(args.data, args.limit)
    geom = face_geometry()
    hits, kp_err = [], []
    t0 = time.time()
    for i in range(len(ph)):
        img = ph.image(i)
        pts, _ = v.locate(img)
        true, turn = keypoint_turn(ph.keypoints[i])
        kp_err.append(float(np.linalg.norm(pts - true, axis=1).max() / quad_side(true)))
        probs = v.read(img, pts)
        labels = ph.face_labels(i, geom, turn)
        hits.append(probs.argmax(1) == labels)
    h = np.array(hits)
    e = np.array(kp_err)
    return {"photos": len(ph), "seconds per photo": round((time.time() - t0) / len(ph), 3),
            "positions read right %": round(100 * float(h.mean()), 3), "photos all right %": round(100 * float(h.all(1).mean()), 2),
            "corners within 5% of the edge %": round(100 * float((e < 0.05).mean()), 2), "corner error, mean % of the edge": round(100 * float(e.mean()), 2)}


def scans(args) -> dict:
    v = MegaminxVision(device=args.device).load()
    ph = Photos(args.data)
    rot = _position_rotations(v)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(ph)):
        groups[int(ph.scan[i])].append(i)
    rows = []
    t0 = time.time()
    for n, (scan, idx) in enumerate(sorted(groups.items())):
        if args.limit and n >= args.limit:
            break
        idx = sorted(idx, key=lambda i: int(ph.shot[i]))
        rng = np.random.default_rng(scan)
        idx = [idx[k] for k in rng.permutation(len(idx))]           # any order
        res = v.scan([ph.image(i) for i in idx])
        truth = ph.content(idx[0])                                    # what the puzzle shows, per position
        got = res.paint[res.decode.observation]
        same = any(np.array_equal(got[rot[r]], truth) for r in range(60))
        wrong = min(int((got[rot[r]] != truth).sum()) for r in range(60))
        usual = bool((ph.paint[idx[0]] == np.arange(12)).all())
        rows.append({"scan": scan, "right": same, "wrong": wrong, "legal": res.decode.legal, "doubtful": res.doubtful, "usual": usual,
                     "faces": bool(usual and [f for f in res.faces] == [int(ph.faces[i]) for i in idx])})
        print(f"  scan {scan}: {'right' if same else f'{wrong} wrong'}{' (doubtful)' if res.doubtful else ''}", flush=True)
    r = rows
    pct = lambda xs: round(100 * float(np.mean(xs)), 2) if xs else None
    wrong = [x for x in r if not x["right"]]
    return {"scans": len(r), "seconds per scan": round((time.time() - t0) / max(1, len(r)), 2),
            "exactly right %": pct([x["right"] for x in r]),
            "exactly right %, usual colours": pct([x["right"] for x in r if x["usual"]]),
            "exactly right %, other colours": pct([x["right"] for x in r if not x["usual"]]),
            "faces worked out right %, usual colours": pct([x["faces"] for x in r if x["usual"]]),
            "mean wrong positions per scan": round(float(np.mean([x["wrong"] for x in r])), 3),
            "flagged as doubtful %": pct([x["doubtful"] for x in r]),
            "wrong scans that were flagged": f"{sum(x['doubtful'] for x in wrong)} of {len(wrong)}", "rows": r}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m scanner.vision.evaluate --puzzle megaminx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["photos", "scans"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device")
    args = ap.parse_args(argv)
    out = (photos if args.what == "photos" else scans)(args)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
