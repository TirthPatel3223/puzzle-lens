"""The Curvy Copter Plus solver (from Cube_Solving_Pipeline), run in the server.

1. **Shape.** A beam search with a value network over legal moves only, until the puzzle is cube-shaped. Legality
   comes from a batched oracle that composes the 3D engine's exported facts on the GPU (``facts/``).
2. **Home puzzle.** The cube-shape state as its 96 sticker colours, solved by a ladder (``scanner/ladder.py``)
   whose moves are half turns and jumbling loops; each stands for the physical word it is made of.
3. A turn followed by its inverse is dropped, and the whole word is replayed with every move checked by the oracle.

A state is one pose per piece (68 pose ids). Files, in data/ladders/curvy_plus: facts/, home_puzzle.npz,
shape_davi.pt, home_ladder/.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from scanner.ladder import GatherPuzzle, Ladder, device, evaluate, load_specs, resnet
from scanner.common import DATA, NotSolvable, SolverNotReady, SolverStatus

from .layout import load_layout

NAX, NTOK = 12, 36
MOVING, DEEP = 1, 4
NEEDED = ("facts/header.json", "home_puzzle.npz", "shape_davi.pt", "home_ladder/ladder.json")
FACE_NORMAL = {"U": (0, 1, 0), "D": (0, -1, 0), "F": (0, 0, 1), "B": (0, 0, -1), "R": (1, 0, 0), "L": (-1, 0, 0)}


def read_facts(folder: Path) -> tuple[dict, dict]:
    header = json.loads((folder / "header.json").read_text(encoding="utf-8"))
    arrays = {}
    for k in ("cat", "cand", "probe", "pairs", "apply"):
        spec = header["arrays"][k]
        raw = (folder / spec["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError(f"{folder / spec['file']}: its sha256 does not match the header")
        arrays[k] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
    arrays["cand"] = arrays["cand"].astype(bool)
    return header, arrays


class Oracle:
    """Resolves the 36 tokens (axis * 3 + 0 ``+``, 1 ``-``, 2 half turn) to exact turns, and applies turns, for a
    batch of states, as the 3D engine does: a candidate stop unlocks when no turning piece crosses that edge's cut
    there but one does just past or short of it; a stop is made only if no deep straddler collides along the way."""

    def __init__(self, header: dict, f: dict, dev) -> None:
        import torch

        self.h, self.device = header, dev
        self.fdtype = torch.float16 if dev.type == "cuda" else torch.float32
        self.chunk = 4096 if dev.type == "cuda" else 512
        X, T = f["apply"].shape
        self.n_poses, self.n_turns = X, T
        lt = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=dev)  # noqa: E731
        self.turn_inverse = lt([t["inverse"] for t in header["turns"]])
        self.pose_placement = lt([p["placement"] for p in header["poses"]])
        home = lt([p["home_pose"] for p in header["pieces"]])
        self.home_mask = torch.zeros(len(header["placements"]), dtype=torch.bool, device=dev)
        self.home_mask[self.pose_placement[home]] = True
        mov = (f["cat"].astype(np.int16) & MOVING) != 0
        self.moving = torch.as_tensor(mov, device=dev)
        # turns per axis, ranked nearest stop first per direction
        self.TA = TA = max(len(t) for t in header["axis_turns"])
        turn_of = np.full((NAX, TA), -1, dtype=np.int64)
        rank = np.full((NAX, 2, TA), 1 << 20, dtype=np.int64)
        for a, turns in enumerate(header["axis_turns"]):
            turn_of[a, :len(turns)] = turns
            ang = np.asarray(header["axis_angles"][a], dtype=np.float64)
            for d in range(2):
                ok = np.flatnonzero(np.abs(ang[:, d]) < 2 * np.pi - 1e-9)
                rank[a, d, ok[np.argsort(np.abs(ang[ok, d]), kind="stable")]] = np.arange(len(ok))
        self.turn_of, self.rank = lt(turn_of), lt(rank)
        self.half = lt(header["axis_half"])
        axis = np.asarray([t["axis"] for t in header["turns"]])
        dest = np.repeat(np.arange(X)[:, None], T + 1, axis=1)
        turning = mov[:, axis]
        dest[:, :T] = np.where(turning, np.where(f["apply"] >= 0, f["apply"], -2), dest[:, :T])
        self.dest = lt(dest)
        # unlocking: per axis, candidate columns (turn, edge) x {candidate, crossing at, just past, just short}
        cand, probe = f["cand"].reshape(X, NAX, -1), f["probe"].reshape(X, NAX, -1)
        cols = [np.flatnonzero(cand[:, a].any(axis=0)) for a in range(NAX)]
        self.U = U = max(1, max(len(c) for c in cols))
        mat = np.zeros((X, NAX, 4, U), dtype=np.float32)
        col_turn = np.zeros((NAX, U, TA), dtype=np.float32)
        for a, c in enumerate(cols):
            mat[:, a, 0, :len(c)] = cand[:, a, c]
            for i, bit in enumerate((1, 2, 4)):
                mat[:, a, 1 + i, :len(c)] = (probe[:, a, c] & bit) != 0
            mat[~mov[:, a], a] = 0
            col_turn[a, np.arange(len(c)), c // NAX] = 1
        self.unlock_mat = torch.as_tensor(mat.reshape(X, -1), dtype=self.fdtype, device=dev)
        self.col_turn = torch.as_tensor(col_turn, dtype=self.fdtype, device=dev)
        # collisions: column (axis, deep straddler, stop, direction) has a 1 at every pose it hits
        deep = (f["cat"].astype(np.int16) & DEEP) != 0
        deep_idx = [np.flatnonzero(deep[:, a]) for a in range(NAX)]
        self.D = D = max(1, max(len(d) for d in deep_idx))
        idx, where = np.full((NAX, D), X, dtype=np.int64), np.full((NAX, X), -1, dtype=np.int64)
        for a, d in enumerate(deep_idx):
            idx[a, :len(d)] = d
            where[a, d] = np.arange(len(d))
        p = f["pairs"].astype(np.int64)
        cm = np.zeros((X, NAX, D, TA, 2), dtype=np.float32)
        cm[p[:, 5], p[:, 0], where[p[:, 0], p[:, 4]], p[:, 1], p[:, 2]] = 1
        self.deep_idx = lt(idx)
        self.collide_mat = torch.as_tensor(cm.reshape(X, -1), dtype=self.fdtype, device=dev)

    def tensor(self, states):
        import torch

        return torch.as_tensor(states if torch.is_tensor(states) else np.asarray(states), device=self.device).long()

    def is_home_shape(self, pieces):
        return self.home_mask[self.pose_placement[self.tensor(pieces)]].all(dim=1)

    def resolve(self, pieces):
        """(B, 68) poses -> (B, 36) the turn each token makes, -1 where it is blocked."""
        import torch

        pieces = self.tensor(pieces)
        occ = torch.zeros((pieces.shape[0], self.n_poses), dtype=torch.bool, device=self.device)
        occ.scatter_(1, pieces, True)
        out = torch.empty((occ.shape[0], NTOK), dtype=torch.long, device=self.device)
        with torch.no_grad():
            for s in range(0, occ.shape[0], self.chunk):
                out[s:s + self.chunk] = self._resolve(occ[s:s + self.chunk])
        return out

    def _resolve(self, occ):
        import torch

        B, TA, U, D = occ.shape[0], self.TA, self.U, self.D
        f = occ.to(self.fdtype)
        r = (f @ self.unlock_mat).view(B, NAX, 4, U) > 0.5
        unl = r[:, :, 0] & ~r[:, :, 1] & (r[:, :, 2] | r[:, :, 3])
        unl_turn = torch.einsum("bau,aut->bat", unl.to(self.fdtype), self.col_turn) > 0.5
        big = 1 << 20
        score = torch.where(unl_turn[:, :, None, :], self.rank[None], torch.full_like(self.rank[None], big))
        best, tl = score.min(dim=3)
        has = best < big
        g = (f @ self.collide_mat).view(B * NAX, D, TA * 2)
        ext = torch.cat([f, torch.zeros((B, 1), dtype=f.dtype, device=f.device)], dim=1)
        hits = torch.bmm(ext[:, self.deep_idx].view(B * NAX, 1, D), g).view(B, NAX, TA, 2) > 0.5
        out = torch.full((B, NAX, 3), -1, dtype=torch.long, device=self.device)
        axes = torch.arange(NAX, device=self.device)
        for d in range(2):
            t = tl[:, :, d]
            hit = hits.gather(2, t[:, :, None, None].expand(B, NAX, 1, 2))[:, :, 0, d]
            out[:, :, d] = torch.where(has[:, :, d] & ~hit, self.turn_of[axes[None], t], out[:, :, d])
        hh = hits[:, axes, self.half]
        out[:, :, 2] = torch.where(~hh[:, :, 0] | ~hh[:, :, 1], self.turn_of[axes, self.half][None].expand(B, NAX), out[:, :, 2])
        return out.view(B, NTOK)

    def apply(self, pieces, turns):
        import torch

        pieces, turns = self.tensor(pieces), self.tensor(turns)
        out = self.dest[pieces, torch.where(turns >= 0, turns, torch.full_like(turns, self.n_turns))[:, None]]
        if bool((out == -2).any()):
            raise RuntimeError("a turn takes a piece to a pose outside the facts")
        return out

    def replay(self, state, word) -> tuple[np.ndarray, int]:
        """Play a word with every move checked; the end state and the index of the first blocked move (-1)."""
        import torch

        s = self.tensor(np.asarray(state)[None])
        for k, m in enumerate(word):
            if not bool((self.resolve(s)[0] == m).any()):
                return s[0].cpu().numpy(), k
            s = self.apply(s, torch.as_tensor([m], device=self.device))
        return s[0].cpu().numpy(), -1


class Stickers:
    """The 96 sticker colours of a cube-shape state, in the home puzzle's order: position = (placement, cube face)."""

    def __init__(self, h: dict) -> None:
        rot = np.asarray([p["rotation"] for p in h["poses"]], dtype=np.float64) / float(h["denominator"])
        normals = np.asarray(list(FACE_NORMAL.values()), dtype=np.float64)
        n_st = max(len(k["stickers"]) for k in h["kinds"])
        kind_normals = np.zeros((len(h["kinds"]), n_st, 3))
        n_stickers = [len(k["stickers"]) for k in h["kinds"]]
        for q, k in enumerate(h["kinds"]):
            for s, f in enumerate(k["stickers"]):
                kind_normals[q, s] = FACE_NORMAL[f]
        world = np.einsum("xij,xsj->xsi", rot, kind_normals[[p["kind"] for p in h["poses"]]])
        match = np.abs(world[:, :, None, :] - normals[None, None]).max(axis=3) < 1e-9
        self.face = np.where(match.any(axis=2), match.argmax(axis=2), -1)
        self.pose_placement = np.asarray([p["placement"] for p in h["poses"]])
        kinds = [p["kind"] for p in h["pieces"]]
        home = np.asarray([p["home_pose"] for p in h["pieces"]])
        self.pos = np.full((len(h["placements"]), 6), -1, dtype=np.int64)
        colour = []
        for i, x in enumerate(home):
            for s in range(n_stickers[kinds[i]]):
                self.pos[self.pose_placement[x], self.face[x, s]] = len(colour)
                colour.append(int(self.face[x, s]))
        self.goal = np.asarray(colour, dtype=np.uint8)
        self.valid = np.zeros((len(home), n_st), dtype=bool)
        for i in range(len(home)):
            self.valid[i, :n_stickers[kinds[i]]] = True
        self.colour = np.where(self.valid, self.face[home], 0).astype(np.uint8)

    def colours(self, pieces: np.ndarray) -> np.ndarray:
        pieces = np.asarray(pieces)[None]
        f = self.face[pieces]
        pos = self.pos[self.pose_placement[pieces][:, :, None], np.maximum(f, 0)]
        if (self.valid[None] & ((f < 0) | (pos < 0))).any():
            raise ValueError("a state is not at the cube shape")
        pos = np.where(self.valid[None], pos, -1)
        out = np.zeros(len(self.goal), dtype=np.uint8)
        _, i, s = np.nonzero(pos >= 0)
        out[pos[0, i, s]] = self.colour[i, s]
        return out


class CurvySolverService:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.layout = load_layout()
        self.dir = Path(data_dir or os.environ.get("CUBE_SCANNER_CURVY", DATA / "ladders" / "curvy_plus"))
        self.status = SolverStatus()
        self._lock = threading.Lock()

    def load(self) -> SolverStatus:
        import torch

        with self._lock:
            if self.status.state in ("ready", "missing"):
                return self.status
            missing = [n for n in NEEDED if not (self.dir / n).exists()]
            if missing:
                self.status = SolverStatus("missing", f"The Curvy Copter Plus solver is not in {self.dir} (missing {', '.join(missing)}).")
                return self.status
            t0 = time.time()
            try:
                dev = device()
                header, facts = read_facts(self.dir / "facts")
                if header.get("signature") != self.layout.facts_signature:
                    raise SolverNotReady("The solver's tables are for other poses than shared/curvy/layout.json.")
                self.h, self.oracle = header, Oracle(header, facts, dev)
                data = torch.load(self.dir / "shape_davi.pt", map_location=dev, weights_only=False)
                cfg = data["cfg"]
                self.shape_net = resnet(self.oracle.n_poses, cfg.get("res_dim", 1000), cfg.get("num_blocks", 4),
                                        cfg.get("batch_norm", True), 1.0).to(dev)
                self.shape_net.load_state_dict(data["net"])
                self.shape_net.eval()
                with np.load(self.dir / "home_puzzle.npz", allow_pickle=False) as z:
                    d = {k: z[k] for k in z.files}
                idx = d["idx"].astype(np.intp)
                home = GatherPuzzle("curvy_home", tuple(json.loads(str(d["meta"]))["names"]), idx, np.zeros(idx.shape, dtype=np.int16),
                                    np.full(idx.shape[1], 256, dtype=np.int16), d["goal"].astype(np.uint8),
                                    d["inverse"].astype(np.intp), d["cost"].astype(np.int64))
                ptr, mv = d["word_ptr"], d["word_moves"]
                self.words = [tuple(int(x) for x in mv[ptr[i]:ptr[i + 1]]) for i in range(len(ptr) - 1)]
                folder = self.dir / "home_ladder"
                self.ladder = Ladder(home, load_specs(folder / "ladder.json"), folder / "rungs")
                self.stickers = Stickers(header)
                self.inverse = self.oracle.turn_inverse.cpu().numpy()
                poses = header["poses"]
                self.pose_twist = np.asarray([p["twist"] for p in poses])
                self.corners = np.asarray([i for i, p in enumerate(header["pieces"]) if p["kind_name"] == "corner"])
                home_poses = np.asarray([p["home_pose"] for p in header["pieces"]])
                self.home_twist = int(self.pose_twist[home_poses[self.corners]].sum() % 3)
                self.status = SolverStatus("ready", f"Loaded in {time.time() - t0:.1f} s on {dev} from {self.dir}")
            except SolverNotReady as err:
                self.status = SolverStatus("missing", str(err))
            except Exception as err:  # shown in the app
                self.status = SolverStatus("error", f"{type(err).__name__}: {err}")
            return self.status

    def _ready(self, poses: Sequence[int]) -> np.ndarray:
        p = np.asarray(poses, dtype=np.int64)
        problems = self.layout.check_state(p)
        if problems:
            raise ValueError("; ".join(problems))
        if self.load().state != "ready":
            raise SolverNotReady(self.status.detail)
        return p

    def _shape_value(self, states):
        import torch

        v = evaluate(self.shape_net, states, chunk=1 << 16).clamp_(min=0)
        return torch.where(self.oracle.is_home_shape(states), torch.zeros_like(v), v)

    def _shape_beam(self, start, width: int, max_steps: int, weight: float) -> list[int] | None:
        """Beam search to the cube shape over legal moves, f = weight * g + h; duplicate states merged."""
        import torch

        o = self.oracle
        s = o.tensor(start).reshape(1, -1)
        if bool(o.is_home_shape(s)[0]):
            return []
        g = torch.zeros(1, device=o.device)
        parents: list = []
        made: list = []
        with torch.no_grad():
            for _ in range(max_steps):
                moves = o.resolve(s)
                rows, toks = torch.nonzero(moves >= 0, as_tuple=True)
                if rows.numel() == 0:
                    return None
                mv = moves[rows, toks]
                kids = o.apply(s[rows], mv)
                goal = o.is_home_shape(kids)
                if bool(goal.any()):
                    i = int(torch.nonzero(goal)[0])
                    out, r = [int(mv[i])], int(rows[i])
                    for p, m in zip(reversed(parents), reversed(made)):
                        out.append(int(m[r]))
                        r = int(p[r])
                    return out[::-1]
                uniq, inv = torch.unique(torch.sort(kids, dim=1).values, dim=0, return_inverse=True)
                first = torch.full((uniq.shape[0],), kids.shape[0], dtype=torch.long, device=kids.device)
                first.scatter_reduce_(0, inv, torch.arange(kids.shape[0], device=kids.device), reduce="amin")
                kids, rows, mv = kids[first], rows[first], mv[first]
                f = weight * (g[rows] + 1) + self._shape_value(kids)
                keep = torch.topk(f, min(width, f.shape[0]), largest=False).indices
                s, g = kids[keep], g[rows[keep]] + 1
                parents.append(rows[keep].cpu())
                made.append(mv[keep].cpu())
        return None

    def _shape_walk(self, poses, width: int = 2000, widen: int = 2) -> list[int] | None:
        for k in range(widen + 1):
            walk = self._shape_beam(poses, width * 5 ** k, 150, 0.6)
            if walk is not None:
                return walk
        return None

    def check(self, poses: Sequence[int]) -> dict:
        """Can moves reach this state? The shape walk reaches the cube shape, and there the corners' twists add up."""
        p = self._ready(poses)
        t0 = time.time()
        with self._lock:
            if bool(self.oracle.is_home_shape(p[None])[0]):
                walk, end = [], p
            else:
                walk = self._shape_walk(p, widen=1)
                end = None
                if walk is not None:
                    end, k = self.oracle.replay(p, walk)
                    if k >= 0:
                        walk = None
        twists = None if walk is None else int(self.pose_twist[np.asarray(end)[self.corners]].sum() % 3) == self.home_twist
        return {"reachable": walk is not None, "walk": None if walk is None else len(walk), "twists": twists,
                "legal": bool(walk is not None and twists), "seconds": round(time.time() - t0, 2)}

    def solve(self, poses: Sequence[int], beam: int | None = None) -> dict:
        p = self._ready(poses)
        o = self.oracle
        t0 = time.time()
        with self._lock:
            walk = self._shape_walk(p)
            if walk is None:
                raise NotSolvable("no way back to the cube shape was found")
            cube, k = o.replay(p, walk)
            if k >= 0 or not bool(o.is_home_shape(cube[None])[0]):
                raise RuntimeError("the shape walk does not replay to the cube shape")
            try:
                inner, per_rung = self.ladder.solve(self.stickers.colours(cube), beam=beam)
            except LookupError as err:
                raise NotSolvable(str(err)) from err
            physical = [m for h in inner for m in self.words[h]]
            word: list[int] = []
            for m in walk + physical:      # drop a turn followed by its inverse
                if word and int(self.inverse[word[-1]]) == m:
                    word.pop()
                else:
                    word.append(m)
            end, k = o.replay(p, word)
            if k >= 0 or not bool(o.is_home_shape(end[None])[0]) or not np.array_equal(self.stickers.colours(end), self.stickers.goal):
                raise RuntimeError("the solution does not replay to solved")
            moves = self._describe(p, word)
        return {"word": " ".join(m["token"] for m in moves), "moves": moves, "turns": len(moves), "shapeMoves": len(walk),
                "seconds": round(time.time() - t0, 2), "verified": True, "source": "solver",
                "detail": {"perRung": [len(walk)] + [int(c) for c in per_rung], "homeMoves": len(physical)}}

    def _describe(self, start: np.ndarray, word: list[int]) -> list[dict]:
        """Each move with the token that makes it there and its exact turn."""
        import torch

        o, h = self.oracle, self.h
        s = o.tensor(start[None])
        out = []
        for m in word:
            made = o.resolve(s)[0].cpu().numpy()
            which = [k for k in range(NTOK) if int(made[k]) == m]
            t = h["turns"][m]
            k = next((k for k in which if h["tokens"][k] == t["name"]), which[0])
            out.append({"turn": int(m), "token": h["tokens"][k], "edge": h["edges"][t["axis"]], "angle": float(t["angle"]),
                        "cos": float(t["cos"]), "sin": float(t["sin"])})
            s = o.apply(s, torch.as_tensor([m], device=o.device))
        return out
