"""Export every puzzle's solver for the browser (web/public/solver/<puzzle id>/), so the app solves with no server.

    python tools/export_solver.py --pipeline ../Cube_Solving_Pipeline
    python tools/export_solver.py --pipeline ../Cube_Solving_Pipeline --puzzle maltese
    python tools/export_solver.py --pipeline ../Cube_Solving_Pipeline --out <a web checkout>/web/public/solver

Reads this repository's ladders (data/ladders: the rungs' moves and exact tables) and the Cube_Solving_Pipeline's
browser networks (data/qrung/.../onnx: a Q-and-V network per learned rung, the Curvy Copter Plus's shape network
and legality oracle). Writes per puzzle:

- solver.json and solver.bin: the puzzle's move tables, how a state is read as labelled pieces, the word algebra
  that simplifies a solution, and per rung its moves (``src``/``lut``: child[s] = lut[a][s][parent[src[a][s]]]),
  how it sees the pieces (``first``/``cls``) and its exact table or its network's search settings. Large arrays are in
  the .bin (little-endian; offset, dtype and shape in the header).
- <rung>.onnx and <rung>.int8.onnx: the learned rungs' networks (input ``states`` int32 (N, S), output ``qv`` (N, 1 + A):
  V, then Q per macro).
- Curvy Copter Plus also: shape(.int8).onnx, curvy_oracle.json/.bin (the legality oracle), and the cube-shape
  stickers and turn names in solver.json.

An exact table is stored as each state's distance (one byte) by the state's rank: a permutation-and-twist rank, a bit
pattern, or, for small tables, the sorted packed keys themselves. The browser walks it by taking any move whose
child is exactly that move's cost closer. Every table is checked here by such walks; every rung's moves are checked
against the pipeline's (the network was trained on them), and the Curvy oracle against this repository's facts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scanner.common import DATA, SHARED  # noqa: E402
from scanner.ladder import (ActionSet, GatherPuzzle, PointModel, Quotient, Structure, WordAlgebra, analyse,  # noqa: E402
                            load_specs, point_model)

OUT = ROOT / "web" / "public" / "solver"
FORMAT = "puzzle-lens-solver/1"

#: The browser's search settings per learned rung: the pipeline's CPU (ONNX Runtime, 8-bit) evaluations.
#: Tangram: eval_ft_cpu_int8 (50/50, 92 steps, 0.7 s); Maltese: eval_cpu_int8_r16_rc30_ringr16 (50/50, 473 quarter
#: turns, 9 s); Curvy: eval_whole_cpu_int8_n20 (20/20) and js_shape_int8_w2000_n50 (50/50, 1.4 s).
QNETS = {
    "tangram": {"dir": "tangram_extreme", "rungs": {"large": "large_ft", "small": "small_ft"},
                "search": {"width": 1024, "rerank": 4, "weight": 0.3, "recheck": None}},
    "maltese": {"dir": "maltese", "rungs": {"gear_col": "gear_col_long", "ring": "ring_r16"},
                "search": {"width": 1024, "rerank": 16, "weight": 0.3, "recheck": 3.0}},
    "curvy": {"dir": "curvy_copter_plus_home", "rungs": {"orbit14_full": "orbit14_full_cont", "orbit13_full": "orbit13_full"},
              "search": {"width": 1024, "rerank": 4, "weight": 0.3, "recheck": None}},
}
SHAPE_SEARCH = {"width": 2000, "rerank": 4, "restarts": 3, "wide": 25000, "maxSteps": 40}
PIPELINE_NAMES = {"tangram": "tangram_extreme", "maltese": "maltese", "curvy": "curvy_copter_plus_home"}
#: tables up to this many states are stored as their sorted keys (binary search in the browser)
SMALL_TABLE = 1 << 18


class Blobs:
    """Arrays for the .bin, each 8-byte aligned."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []
        self.index: dict[str, dict] = {}
        self.offset = 0

    def add(self, name: str, arr: np.ndarray, dtype: str) -> str:
        if name in self.index:
            raise KeyError(name)
        a = np.ascontiguousarray(np.asarray(arr).astype(np.dtype(dtype).newbyteorder("<")))
        b = a.tobytes()
        self.index[name] = {"offset": self.offset, "dtype": dtype, "shape": list(a.shape)}
        pad = (-len(b)) % 8
        self.parts.append(b + b"\0" * pad)
        self.offset += len(b) + pad
        return name

    def write(self, path: Path) -> None:
        with open(path, "wb") as f:
            for p in self.parts:
                f.write(p)


# ------------------------------------------------------------------------------------------ the ladder

def algebra_json(alg: WordAlgebra) -> dict:
    return {"inverse": alg.inverse, "order": alg.order, "base": alg.base, "sign": alg.sign,
            "commutes": [[int(x) for x in row] for row in alg.commutes]}


def decode_json(st: Structure) -> list[dict]:
    """Structure.decode: per orbit and slot, the visible pattern -> the labels at the slot's positions."""
    out = []
    for orb in st.orbits:
        slots = []
        for b in range(len(orb.pieces)):
            slots.append([[list(k), orb.arrangement[b, c].tolist()] for k, c in orb.decode_keys[b].items()])
        out.append({"pieces": orb.pieces.tolist(), "slots": slots})
    return out


def unpack(keys: np.ndarray, radix: np.ndarray) -> np.ndarray:
    rest = keys.astype(np.uint64).copy()
    vec = np.empty((len(keys), len(radix)), dtype=np.int64)
    for s, r in enumerate(radix.tolist()):
        vec[:, s] = (rest % np.uint64(r)).astype(np.int64)
        rest //= np.uint64(r)
    return vec


def lehmer(perm: np.ndarray) -> np.ndarray:
    n = perm.shape[1]
    out = np.zeros(perm.shape[0], dtype=np.int64)
    for i in range(n):
        c = (perm[:, i + 1:] < perm[:, i:i + 1]).sum(axis=1)
        out += c * math.factorial(n - 1 - i)
    return out


class Ranker:
    """A table's state -> index in its distance array (the browser's ``rank`` in solver.ts does the same)."""

    def __init__(self, kind: str, **kw) -> None:
        self.kind, self.kw = kind, kw

    def rank(self, vec: np.ndarray) -> np.ndarray:
        vec = np.atleast_2d(vec).astype(np.int64)
        if self.kind == "bits":
            bit = self.kw["bit"][np.arange(vec.shape[1]), vec]
            r = (bit[:, :-1] << np.arange(vec.shape[1] - 1)).sum(axis=1)
            return np.where((bit > 1).any(axis=1), -1, r)
        if self.kind == "perm":
            piece = self.kw["piece"][np.arange(vec.shape[1]), vec]
            ori = self.kw["ori"][np.arange(vec.shape[1]), vec]
            k = self.kw["k"]
            return lehmer(piece) * k ** (vec.shape[1] - 1) + (ori[:, :-1] * k ** np.arange(vec.shape[1] - 1)).sum(axis=1)
        keys = (vec.astype(np.float64) * self.kw["mult"]).sum(axis=1)
        pos = np.minimum(np.searchsorted(self.kw["keys"], keys), len(self.kw["keys"]) - 1)
        return np.where(self.kw["keys"][pos] == keys, pos, -1)


def make_ranker(q: Quotient, feats, keys: np.ndarray) -> Ranker:
    n = len(keys)
    mult = np.cumprod(np.concatenate([[1], q.radix[:-1]])).astype(np.float64)
    if n <= SMALL_TABLE:
        if float(keys.max()) >= 2 ** 53:
            raise ValueError("a small table's keys do not fit in a double")
        return Ranker("keys", keys=keys.astype(np.float64), mult=mult)
    vec = unpack(keys, q.radix)
    S, C = q.n_slots, q.n_classes
    # a bit per slot: exactly two classes seen at every slot, the last slot's bit set by the others
    seen = [np.unique(vec[:, s]) for s in range(S)]
    if all(len(x) == 2 for x in seen) and n == 2 ** (S - 1):
        bit = np.full((S, C), 255, dtype=np.int64)
        for s, x in enumerate(seen):
            bit[s, x] = [0, 1]
        r = Ranker("bits", bit=bit)
        if len(np.unique(r.rank(vec))) == n:
            return r
    # a permutation of S pieces with a twist each, the last twist set by the others (one full feature)
    if len(feats) == 1:
        f = feats[0]
        orb = f.orbit
        k = orb.pieces.shape[1]
        piece = np.full((S, C), -1, dtype=np.int64)
        ori = np.full((S, C), -1, dtype=np.int64)
        ok = True
        for b in range(S):
            for content in orb.points:
                if orb.arrangement[b, content, 0] < 0:
                    continue
                c = int(f.table[b, content])
                p, o = int(orb.slot_of[content]), int(orb.index_in_slot[content])
                if piece[b, c] >= 0 and (piece[b, c], ori[b, c]) != (p, o):
                    ok = False
                piece[b, c], ori[b, c] = p, o
        if ok and n == math.factorial(S) * k ** (S - 1):
            r = Ranker("perm", piece=np.maximum(piece, 0), ori=np.maximum(ori, 0), k=k)
            rk = r.rank(vec)
            if rk.min() >= 0 and rk.max() < n and len(np.unique(rk)) == n:
                return r
    raise ValueError(f"no compact rank for a table of {n} states ({S} slots)")


def check_walks(q: Quotient, ranker: Ranker, dist: np.ndarray, keys: np.ndarray, samples: int = 200) -> None:
    """Walk the table from sample states as the browser will: any move whose child is exactly its cost closer."""
    rng = np.random.default_rng(0)
    pick = rng.choice(len(keys), size=min(samples, len(keys)), replace=False)
    vecs = unpack(keys[pick], q.radix)
    acts, slots = np.arange(q.n_actions)[:, None], np.arange(q.n_slots)[None, :]
    for v in vecs:
        cur = v.astype(np.uint8)[None]
        d = int(dist[ranker.rank(cur)[0]])
        total = 0
        while d > 0:
            kids = q.lut_u8[acts, slots, cur[0][q.src]]                      # every move's child at once
            rk = ranker.rank(kids)
            dk = dist[np.maximum(rk, 0)].astype(np.int64)
            good = np.flatnonzero((rk >= 0) & (dk == d - q.costs))
            if not len(good):
                raise AssertionError("a table walk found no move one step closer")
            a = int(good[0])
            cur, d, total = kids[a][None], int(dk[a]), total + int(q.costs[a])
        if not np.array_equal(cur[0], q.goal):
            raise AssertionError("a table walk did not end at the goal")


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a).astype(np.int64)).tobytes()).hexdigest()[:16]


def export_ladder(key: str, puzzle: GatherPuzzle, specs, folder: Path, out: Path, blobs: Blobs, pipeline: Path,
                  reference: dict | None) -> dict:
    model = point_model(puzzle)
    st = analyse(model)
    alg = WordAlgebra(model)
    qn = QNETS[key]
    onnx_dir = pipeline / "data" / "qrung" / qn["dir"] / "onnx"
    ref = {r["name"]: r for r in (reference or {}).get(PIPELINE_NAMES[key], [])}
    counter = model.count[model.coord] > 1
    head = {
        "puzzle": {"names": list(puzzle.move_names), "idx": blobs.add(f"{key}.idx", puzzle.idx, "int16"),
                   "add": blobs.add(f"{key}.add", puzzle.add, "int16"), "modulus": puzzle.modulus.tolist(),
                   "goal": puzzle.goal.tolist(), "inverse": [int(x) for x in puzzle.inverse],
                   "cost": None if puzzle.cost is None else [int(x) for x in puzzle.cost]},
        "model": {"n": int(model.n), "gens": blobs.add(f"{key}.gens", model.gens, "int16"), "coord": model.coord.tolist(),
                  "residue": model.residue.tolist(), "counter": counter.astype(int).tolist()},
        "algebra": algebra_json(alg),
        "decode": decode_json(st),
        "rungs": [],
    }
    for i, (name, feat_specs, mode) in enumerate(specs):
        stem = folder / f"rung{i:02d}_{name}"
        saved = json.loads(stem.with_suffix(".json").read_text())
        feats = [st.feature(*fs) for fs in feat_specs]
        q = Quotient(feats, ActionSet.from_words(model, saved["words"], saved["inverse"]))
        r = ref.get(name)
        if r is not None:          # the pipeline's rung, which the network was trained on, must be this one
            same = (r["n_slots"] == q.n_slots and r["n_classes"] == q.n_classes and r["goal"] == q.goal.tolist()
                    and r["costs"] == q.costs.tolist() and r["words"] == [list(map(int, w)) for w in q.actions.words]
                    and r["src"] == sha(q.src) and r["lut"] == sha(q.lut_u8))
            if not same:
                raise AssertionError(f"{key} rung {name}: its moves or classes differ from the pipeline's")
        elif mode != "table":
            raise AssertionError(f"{key} rung {name}: no pipeline rung to check the network's encoding against")
        first = np.concatenate([f.orbit.pieces[:, 0] for f in feats])
        cls = np.concatenate([f.table for f in feats])
        rung = {"name": name, "mode": "table" if mode == "table" else "q", "S": int(q.n_slots), "C": int(q.n_classes),
                "A": int(q.n_actions), "goal": q.goal.tolist(), "costs": [int(c) for c in q.costs],
                "words": [list(map(int, w)) for w in q.actions.words],
                "src": blobs.add(f"{key}.{name}.src", q.src, "int16"), "lut": blobs.add(f"{key}.{name}.lut", q.lut_u8, "uint8"),
                "first": first.tolist(), "cls": blobs.add(f"{key}.{name}.cls", cls, "int16")}
        if mode == "table":
            with np.load(stem.with_suffix(".npz")) as z:
                keys, dist = z["keys"], z["dist"]
                if not bool(z["complete"]):
                    raise AssertionError(f"{key} rung {name}: its table is not complete")
            if dist.max() > 254:
                raise AssertionError(f"{key} rung {name}: distances over 254")
            ranker = make_ranker(q, feats, keys)
            vec_rank = ranker.rank(unpack(keys, q.radix)) if ranker.kind != "keys" else np.arange(len(keys))
            by_rank = np.full(len(keys), 255, dtype=np.uint8)
            by_rank[vec_rank] = dist
            check_walks(q, ranker, by_rank, keys)
            t = {"rank": ranker.kind, "states": int(len(keys)), "dist": blobs.add(f"{key}.{name}.dist", by_rank, "uint8")}
            if ranker.kind == "keys":
                t["keys"] = blobs.add(f"{key}.{name}.keys", ranker.kw["keys"], "float64")
                t["mult"] = ranker.kw["mult"].tolist()
            elif ranker.kind == "bits":
                t["bit"] = blobs.add(f"{key}.{name}.bit", ranker.kw["bit"], "uint8")
            else:
                t["piece"] = blobs.add(f"{key}.{name}.piece", ranker.kw["piece"], "uint8")
                t["ori"] = blobs.add(f"{key}.{name}.ori", ranker.kw["ori"], "uint8")
                t["k"] = int(ranker.kw["k"])
            rung["table"] = t
        else:
            src_stem = qn["rungs"][name]
            files = {}
            for kind, suffix in (("fp32", ".onnx"), ("int8", ".int8.onnx")):
                f = onnx_dir / f"{src_stem}{suffix}"
                if not f.exists():
                    raise FileNotFoundError(f"{f}: export it in the pipeline (scripts/export_rung_q.py)")
                shutil.copyfile(f, out / f"{name}{suffix}")
                files[kind] = f"{name}{suffix}"
            rj = onnx_dir / f"{src_stem}.rung.json"
            if rj.exists():        # the export's own copy of the rung, where there is one
                meta = json.loads(rj.read_text())
                if (meta["goal"] != q.goal.tolist() or meta["src"] != q.src.tolist() or meta["lut"] != q.lut_u8.tolist()
                        or meta["words"] != [list(map(int, w)) for w in q.actions.words]):
                    raise AssertionError(f"{key} rung {name}: {rj.name} differs from this ladder's rung")
            rung["q"] = {"onnx": files, "source": f"{qn['dir']}/{src_stem}", **qn["search"]}
        head["rungs"].append(rung)
        print(f"  rung {name}: {rung['mode']}, {q.n_slots} slots x {q.n_classes} classes, {q.n_actions} moves"
              + (f", {rung['table']['states']} states ({rung['table']['rank']})" if mode == "table" else f", {rung['q']['source']}"),
              flush=True)
    return head


# ------------------------------------------------------------------------------------------ puzzles

def maltese(out: Path, blobs: Blobs, pipeline: Path, ref: dict | None) -> dict:
    from scanner.maltese import SPECS

    t = json.loads((SHARED / "maltese" / "solver_tables.json").read_text())
    pz = GatherPuzzle.from_json({**t, "inverse": [1, 0, 3, 2, 5, 4], "modulus": [256] * 120 + [4] * 24})
    return {"ladder": export_ladder("maltese", pz, SPECS, DATA / "ladders" / "learned_r7", out, blobs, pipeline, ref)}


def tangram(out: Path, blobs: Blobs, pipeline: Path, ref: dict | None) -> dict:
    from scanner.tangram import SPECS

    t = json.loads((SHARED / "tangram" / "solver_tables.json").read_text())
    pz = GatherPuzzle.from_json(t)
    lad = export_ladder("tangram", pz, SPECS, DATA / "ladders" / "tangram_extreme" / "learned_r7", out, blobs, pipeline, ref)
    return {"ladder": lad, "positions": [int(x) for x in t["positions"]]}


def curvy(out: Path, blobs: Blobs, pipeline: Path, ref: dict | None) -> dict:
    from scanner.curvy.layout import load_layout
    from scanner.curvy.solver import Stickers, read_facts

    d = DATA / "ladders" / "curvy_plus"
    header, facts = read_facts(d / "facts")
    if header.get("signature") != load_layout().facts_signature:
        raise AssertionError("data/ladders/curvy_plus/facts is for other poses than shared/curvy/layout.json")
    with np.load(d / "home_puzzle.npz", allow_pickle=False) as z:
        h = {k: z[k] for k in z.files}
    idx = h["idx"].astype(np.intp)
    home = GatherPuzzle("curvy_home", tuple(json.loads(str(h["meta"]))["names"]), idx, np.zeros(idx.shape, dtype=np.int16),
                        np.full(idx.shape[1], 256, dtype=np.int16), h["goal"].astype(np.uint8), h["inverse"].astype(np.intp),
                        h["cost"].astype(np.int64))
    folder = d / "home_ladder"
    lad = export_ladder("curvy", home, load_specs(folder / "ladder.json"), folder / "rungs", out, blobs, pipeline, ref)
    ptr, mv = h["word_ptr"], h["word_moves"]
    words = [[int(x) for x in mv[ptr[i]:ptr[i + 1]]] for i in range(len(ptr) - 1)]

    # the shape stage: the pipeline's network and oracle, checked against this repository's facts
    src = pipeline / "data" / "qrung" / "curvy_copter_plus" / "onnx"
    for f in ("shape.onnx", "shape.int8.onnx", "curvy_oracle.json", "curvy_oracle.bin"):
        shutil.copyfile(src / f, out / f)
    check_oracle(header, facts, src)

    stickers = Stickers(header)
    poses = header["poses"]
    corners = [i for i, p in enumerate(header["pieces"]) if p["kind_name"] == "corner"]
    home_poses = [p["home_pose"] for p in header["pieces"]]
    twist = [int(p["twist"]) for p in poses]
    return {
        "ladder": lad, "words": words,
        "shape": {"onnx": {"fp32": "shape.onnx", "int8": "shape.int8.onnx"}, "oracle": {"json": "curvy_oracle.json", "bin": "curvy_oracle.bin"},
                  **SHAPE_SEARCH},
        "turns": [{"name": t["name"], "axis": int(t["axis"]), "angle": float(t["angle"]), "cos": float(t["cos"]), "sin": float(t["sin"])}
                  for t in header["turns"]],
        "tokens": list(header["tokens"]), "edges": list(header["edges"]),
        "twist": {"pose": twist, "corners": corners, "home": int(sum(twist[home_poses[c]] for c in corners) % 3)},
        "stickers": {"face": blobs.add("curvy.stickers.face", stickers.face, "int8"),
                     "placement": blobs.add("curvy.stickers.placement", stickers.pose_placement, "int16"),
                     "pos": blobs.add("curvy.stickers.pos", stickers.pos, "int16"),
                     "colour": blobs.add("curvy.stickers.colour", stickers.colour, "uint8"),
                     "valid": blobs.add("curvy.stickers.valid", stickers.valid, "uint8"),
                     "goal": stickers.goal.tolist()},
    }


def check_oracle(header: dict, facts: dict, src: Path) -> None:
    """The pipeline's oracle tables (curvy_oracle_tests.json: states and its answers) against this repository's."""
    from scanner.curvy.solver import Oracle
    from scanner.ladder import device

    tests = json.loads((src / "curvy_oracle_tests.json").read_text())
    o = Oracle(header, facts, device("cpu"))
    states = np.asarray(tests["states"])
    got = o.resolve(states).cpu().numpy()
    if not np.array_equal(got, np.asarray(tests["resolve"])):
        raise AssertionError("the pipeline's Curvy oracle resolves moves differently from data/ladders/curvy_plus/facts")
    if not np.array_equal(o.is_home_shape(states).cpu().numpy().astype(int), np.asarray(tests["home_shape"])):
        raise AssertionError("the pipeline's Curvy oracle sees the cube shape differently")
    res = np.asarray(tests["resolve"])
    kids = o.apply(np.repeat(states, res.shape[1], axis=0), res.reshape(-1)).cpu().numpy()
    sums = ((kids + 1) * np.arange(1, states.shape[1] + 1)).sum(-1).reshape(res.shape)
    if not np.array_equal(sums, np.asarray(tests["children_sum"])):
        raise AssertionError("the pipeline's Curvy oracle moves pieces differently")
    print(f"  oracle: {len(states)} test states agree with this repository's facts", flush=True)


PUZZLES = {"maltese": ("maltese-gear-cube", maltese), "tangram": ("tangram-cube-extreme", tangram),
           "curvy": ("curvy-copter-plus", curvy)}


def pipeline_reference(pipeline: Path) -> dict:
    """The pipeline's own rungs (moves, goal, class tables), dumped by its code, read-only."""
    code = r'''
import sys, json, hashlib
import numpy as np
sys.path.insert(0, '.')
from scripts.train_rung_q import load_ladder
h = lambda a: hashlib.sha256(np.ascontiguousarray(np.asarray(a).astype(np.int64)).tobytes()).hexdigest()[:16]
out = {}
for name in sys.argv[1:]:
    _e, _p, ladder = load_ladder(name, 'learned', 7)
    out[name] = [{'name': r.spec.name, 'n_slots': int(r.quotient.n_slots), 'n_classes': int(r.quotient.n_classes),
                  'goal': r.quotient.goal.tolist(), 'costs': r.quotient.costs.tolist(),
                  'words': [list(map(int, w)) for w in r.quotient.actions.words],
                  'src': h(r.quotient.src), 'lut': h(r.quotient._lut_u8)} for r in ladder.rungs]
print(json.dumps(out))
'''
    import os
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    res = subprocess.run([sys.executable, "-c", code, *PIPELINE_NAMES.values()], cwd=pipeline, env=env,
                         capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", required=True, help="a Cube_Solving_Pipeline checkout with data/qrung")
    ap.add_argument("--puzzle", choices=sorted(PUZZLES), action="append")
    ap.add_argument("--reference", default=None, help="the pipeline's rungs as JSON (default: dumped by running its code)")
    ap.add_argument("--out", type=Path, default=OUT, help="where the solvers go (default: web/public/solver here)")
    args = ap.parse_args()
    pipeline = Path(args.pipeline).resolve()
    print("reading the pipeline's rungs...", flush=True)
    ref = json.loads(Path(args.reference).read_text()) if args.reference else pipeline_reference(pipeline)
    for key in args.puzzle or list(PUZZLES):
        pid, fn = PUZZLES[key]
        out = args.out / pid
        out.mkdir(parents=True, exist_ok=True)
        print(f"{pid}:", flush=True)
        blobs = Blobs()
        head = {"format": FORMAT, "puzzle": pid, **fn(out, blobs, pipeline, ref)}
        head["bin"] = "solver.bin"
        head["blobs"] = blobs.index
        blobs.write(out / "solver.bin")
        (out / "solver.json").write_text(json.dumps(head, separators=(",", ":")))
        size = sum(f.stat().st_size for f in out.iterdir())
        print(f"  wrote {out} ({size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
