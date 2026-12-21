"""The browser's subgroup-ladder solver (web/src/local/solver/ladder.ts and qsearch.ts on branch production) in Python,
on the same files: solver.json, solver.bin and the rungs' Q-networks (ONNX, run with onnxruntime), as
tools/export_solver.py writes them. Used for the Megaminx, whose learned rungs are Q-networks: one pass gives V and a Q
per macro.

A visible state is read as labelled pieces; each rung puts some features right, from an exact table (any move whose
child is exactly its cost closer) or with a Q* beam search. The word is simplified and replayed on the puzzle's own
tables by the caller before it is trusted.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from scanner.common import NotSolvable

DTYPES = {"int8": np.int8, "uint8": np.uint8, "int16": np.int16, "int32": np.int32, "float64": np.float64}


class Blobs:
    def __init__(self, index: dict, buf: bytes) -> None:
        self.index, self.buf = index, buf

    def get(self, name: str) -> np.ndarray:
        b = self.index[name]
        n = int(np.prod(b["shape"])) if b["shape"] else 1
        return np.frombuffer(self.buf, dtype=DTYPES[b["dtype"]], count=n, offset=b["offset"]).reshape(b["shape"])


class WordAlgebra:
    def __init__(self, j: dict) -> None:
        self.inverse, self.order, self.base, self.sign = j["inverse"], j["order"], j["base"], j["sign"]
        self.commutes = j["commutes"]

    def _expand(self, runs) -> list[int]:
        out: list[int] = []
        for b, e in runs:
            k = self.order[b]
            out += [b] * e if e <= k - e else [self.inverse[b]] * (k - e)
        return out

    def reduce(self, word: Sequence[int]) -> list[int]:
        runs: list[list[int]] = []
        for m in word:
            b = self.base[m]
            s = 1 if self.inverse[b] == b else self.sign[m]
            if runs and runs[-1][0] == b:
                runs[-1][1] += s
            else:
                runs.append([b, s])
            while runs:
                e = runs[-1][1] % self.order[runs[-1][0]]
                if e == 0:
                    runs.pop()
                    if len(runs) >= 2 and runs[-1][0] == runs[-2][0]:
                        runs[-2][1] += runs[-1][1]
                        runs.pop()
                        continue
                else:
                    runs[-1][1] = e
                break
        return self._expand(runs)

    def simplify(self, word: Sequence[int]) -> list[int]:
        runs: list[list[int]] = []
        for m in self.reduce(word):
            b = self.base[m]
            s = 1 if self.inverse[b] == b else self.sign[m]
            j = len(runs) - 1
            while j >= 0 and runs[j][0] != b and self.commutes[runs[j][0]][b]:
                j -= 1
            if j >= 0 and runs[j][0] == b:
                runs[j][1] = (runs[j][1] + s) % self.order[b]
                if runs[j][1] == 0:
                    del runs[j]
            else:
                runs.append([b, s % self.order[b]])
        return self.reduce(self._expand(runs))

    def runs(self, word: Sequence[int]) -> list[tuple[int, int]]:
        out: list[list[int]] = []
        for m in self.reduce(word):
            b, s = self.base[m], self.sign[m]
            if out and out[-1][0] == b:
                out[-1][1] += s
            else:
                out.append([b, s])
        return [(b, e) for b, e in out]


class Rung:
    def __init__(self, j: dict, blobs: Blobs) -> None:
        self.name, self.S, self.C, self.A = j["name"], j["S"], j["C"], j["A"]
        self.goal = np.asarray(j["goal"], dtype=np.uint8)
        self.costs = np.asarray(j["costs"], dtype=np.float32)
        self.src = blobs.get(j["src"]).reshape(self.A, self.S).astype(np.int64)
        self.lut = blobs.get(j["lut"]).reshape(self.A, self.S, self.C)
        self.words = j["words"]
        self.first = np.asarray(j["first"], dtype=np.int64)
        self.cls = blobs.get(j["cls"]).reshape(self.S, -1)
        self.q = j["q"] if j["mode"] == "q" else None
        self.table = None
        if j["mode"] == "table":
            t = j["table"]
            self.dist = blobs.get(t["dist"])
            self.rank = t["rank"]
            if self.rank not in ("keys", "sparse"):
                raise ValueError(f"table rank {self.rank} is not read here")
            self.keys = blobs.get(t["keys"])
            self.table = t
        self._ar = np.arange(self.S)

    def project(self, lab: np.ndarray) -> np.ndarray:
        c = self.cls[self._ar, lab[self.first]]
        if (c < 0).any():
            raise NotSolvable(f"rung {self.name}: a piece is where it can never be")
        return c.astype(np.uint8)

    def step(self, states: np.ndarray, a: np.ndarray | int) -> np.ndarray:
        """states (n, S), actions (n,) or one -> children (n, S)."""
        a = np.broadcast_to(np.asarray(a), (states.shape[0],))
        par = np.take_along_axis(states, self.src[a], axis=1)
        return self.lut[a[:, None], self._ar[None, :], par]

    # -- exact tables
    def _key(self, v: np.ndarray) -> float:
        if self.rank == "keys":
            return float((v.astype(np.float64) * np.asarray(self.table["mult"], dtype=np.float64)).sum())
        bulk, k, base = self.table["bulk"], self.table["k"], float(self.S * self.C)
        off = np.flatnonzero(v != bulk)
        if len(off) != k:
            return -1.0
        return float(sum((int(s) * self.C + int(v[s])) * base ** i for i, s in enumerate(off)))

    def distance(self, v: np.ndarray) -> int:
        key = self._key(v)
        if key < 0:
            return 255
        pos = int(np.searchsorted(self.keys, key))
        return int(self.dist[pos]) if pos < len(self.keys) and self.keys[pos] == key else 255

    def walk(self, start: np.ndarray) -> list[int]:
        cur, d = start.copy(), self.distance(start)
        if d == 255:
            raise NotSolvable("the state is outside its table")
        out: list[int] = []
        while d > 0:
            kids = self.step(np.repeat(cur[None], self.A, 0), np.arange(self.A))
            nxt = next((a for a in range(self.A) if self.distance(kids[a]) == d - self.costs[a]), -1)
            if nxt < 0:
                raise RuntimeError("the table has no move one step closer")
            cur, d = kids[nxt], d - int(self.costs[nxt])
            out.append(nxt)
        if not np.array_equal(cur, self.goal):
            raise RuntimeError("a table walk did not end at the goal")
        return out


class QNet:
    def __init__(self, path: Path, threads: int = 4) -> None:
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])

    def __call__(self, states: np.ndarray, chunk: int = 4096) -> np.ndarray:
        outs = [self.sess.run(["qv"], {"states": states[i:i + chunk].astype(np.int32)})[0] for i in range(0, len(states), chunk)]
        return np.concatenate(outs) if outs else np.zeros((0, 1), dtype=np.float32)


class SearchTimeout(Exception):
    pass


def q_search(net: QNet, r: Rung, start: np.ndarray, width=1024, rerank=4, weight=0.3, max_steps=200, deadline=float("inf")):
    """qsearch.ts ``qSearch``: (actions, cost) or None."""
    S, A, costs = r.S, r.A, r.costs
    if np.array_equal(start, r.goal):
        return [], 0.0
    min_cost = float(costs.min())
    beam, g = start[None].copy(), np.zeros(1, dtype=np.float32)
    visited = {start.tobytes()}
    parents, acts = [], []
    best_cost, best_path = float("inf"), None
    for step in range(max_steps):
        if time.perf_counter() > deadline:
            if best_path:
                break
            raise SearchTimeout("timeout")
        out = net(beam)
        kg_all = g[:, None] + costs[None, :]
        q = np.maximum(out[:, 1:], costs[None, :])
        f = (weight * kg_all + np.maximum(q - costs[None, :], 0)).astype(np.float32)
        f[kg_all >= best_cost] = np.inf
        flat = f.ravel()
        k = width * max(1, rerank) + (width >> 2)
        finite = np.flatnonzero(np.isfinite(flat))
        if len(finite) == 0:
            break
        sel = finite[np.argsort(flat[finite], kind="stable")[:k]] if len(finite) > k else finite[np.argsort(flat[finite], kind="stable")]
        p_idx, a_idx = sel // A, sel % A
        kids = r.step(beam[p_idx], a_idx)
        c = g[p_idx] + costs[a_idx]
        goal = (kids == r.goal).all(1)
        for j in np.flatnonzero(goal):
            if c[j] < best_cost:
                best_cost, best_path = float(c[j]), (step, int(p_idx[j]), int(a_idx[j]))
        kept_kids, kg, kp, ka, kf, seen = [], [], [], [], [], {}
        for j in np.flatnonzero(~goal):
            key = kids[j].tobytes()
            if key in visited:
                continue
            prev = seen.get(key)
            if prev is not None:
                if c[j] < kg[prev]:
                    kg[prev], kp[prev], ka[prev], kf[prev] = c[j], p_idx[j], a_idx[j], flat[sel[j]]
                continue
            seen[key] = len(kg)
            kept_kids.append(kids[j])
            kg.append(c[j]), kp.append(p_idx[j]), ka.append(a_idx[j]), kf.append(flat[sel[j]])
        m = len(kg)
        if m == 0:
            break
        kids_m = np.stack(kept_kids)
        kg_a = np.asarray(kg, dtype=np.float32)
        score = np.asarray(kf, dtype=np.float32)
        if rerank > 1 and m > width:
            v = net(kids_m)[:, 0]
            score = (weight * kg_a + np.maximum(v, 0)).astype(np.float32)
        keep = np.argsort(score, kind="stable")[:width] if m > width else np.arange(m)
        beam, g = kids_m[keep], kg_a[keep]
        parents.append(np.asarray(kp)[keep])
        acts.append(np.asarray(ka)[keep])
        for i in keep:
            visited.add(kids_m[i].tobytes())
        if best_path and float(g.min()) + min_cost >= best_cost:
            break
    if not best_path:
        return None
    step, idx, a = best_path
    path = [a]
    for t in range(step - 1, -1, -1):
        path.append(int(acts[t][idx]))
        idx = int(parents[t][idx])
    return path[::-1], best_cost


def solve_rung(net: QNet, r: Rung, start: np.ndarray, width=1024, rerank=4, weight=0.3, recheck=None, deadline=float("inf")):
    first = None
    for w in (width, 4 * width):
        first = q_search(net, r, start, w, rerank, weight, deadline=deadline)
        if first:
            break
    if not first or recheck is None or first[1] == 0:
        return first
    v0 = max(float(net(start[None])[0, 0]), 0.0)
    if first[1] <= recheck * v0:
        return first
    try:
        again = q_search(net, r, start, width, 4 * rerank, weight, deadline=deadline)
    except SearchTimeout:
        again = None
    return again if again and again[1] < first[1] else first


class QLadder:
    """solver.json + solver.bin + the rungs' ONNX files in one folder."""

    def __init__(self, folder: Path, int8: bool = True, seconds: float = 120.0) -> None:
        head = json.loads((folder / "solver.json").read_text(encoding="utf-8"))
        if head["format"] != "puzzle-lens-solver/1":
            raise ValueError(f"unknown solver format {head['format']}")
        blobs = Blobs(head["blobs"], (folder / head.get("bin", "solver.bin")).read_bytes())
        head = head["ladder"]
        p, m = head["puzzle"], head["model"]
        self.names, self.inverse = p["names"], p["inverse"]
        self.goal = np.asarray(p["goal"], dtype=np.int64)
        D = len(self.goal)
        self.idx = blobs.get(p["idx"]).reshape(-1, D).astype(np.int64)
        self.add = blobs.get(p["add"]).reshape(-1, D).astype(np.int64)
        self.modulus = np.asarray(p["modulus"], dtype=np.int64)
        self.n = m["n"]
        self.gens = blobs.get(m["gens"]).reshape(-1, self.n).astype(np.int64)
        self.coord, self.residue, self.counter = np.asarray(m["coord"]), np.asarray(m["residue"]), np.asarray(m["counter"])
        self.alg = WordAlgebra(head["algebra"])
        self.orbits = [{"pieces": o["pieces"], "keys": [{tuple(k): row for k, row in entries} for entries in o["slots"]]} for o in head["decode"]]
        self.rungs = [Rung(r, blobs) for r in head["rungs"]]
        self.folder, self.int8, self.seconds = folder, int8, seconds
        self.nets: dict[str, QNet] = {}

    def apply(self, state, word: Sequence[int]) -> np.ndarray:
        s = np.asarray(state, dtype=np.int64)
        for m in word:
            s = (s[self.idx[m]] + self.add[m]) % self.modulus
        return s

    def decode(self, state) -> np.ndarray:
        state = np.asarray(state, dtype=np.int64)
        colour = np.where(self.counter.astype(bool), (state[self.coord] == self.residue).astype(np.int64), state[self.coord])
        lab = np.arange(self.n, dtype=np.int64)
        for o, orb in enumerate(self.orbits):
            for b, pts in enumerate(orb["pieces"]):
                k = tuple(int(colour[p]) for p in pts)
                row = orb["keys"][b].get(k)
                if row is None:
                    raise NotSolvable(f"slot {b} of orbit {o} shows a pattern no piece can show: {k}")
                lab[pts] = row
        return lab

    def net(self, r: Rung) -> QNet:
        if r.name not in self.nets:
            self.nets[r.name] = QNet(self.folder / r.q["onnx"]["int8" if self.int8 else "fp32"])
        return self.nets[r.name]

    def solve(self, state) -> tuple[list[int], list[float]]:
        lab = self.decode(state)
        moves: list[int] = []
        per_rung: list[float] = []
        for r in self.rungs:
            vec = r.project(lab)
            if r.table is not None:
                acts = r.walk(vec)
            else:
                q = r.q
                try:
                    found = solve_rung(self.net(r), r, vec, q["width"], q["rerank"], q["weight"], q.get("recheck"),
                                       deadline=time.perf_counter() + self.seconds)
                except SearchTimeout as err:
                    raise NotSolvable(f"rung {r.name}: the search ran out of time") from err
                if not found:
                    raise NotSolvable(f"rung {r.name}: the search found no solution")
                acts = found[0]
            cost = 0.0
            for a in acts:
                for mv in r.words[a]:
                    lab = lab[self.gens[mv]]
                moves += r.words[a]
                cost += float(r.costs[a])
            per_rung.append(cost)
        return self.alg.simplify(self.alg.reduce(moves)), per_rung
