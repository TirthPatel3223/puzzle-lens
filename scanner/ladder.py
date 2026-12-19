"""The subgroup-ladder solver at run time: load a trained ladder and solve with it.

Trimmed from Cube_Solving_Pipeline (where the ladders are designed and trained). A puzzle is a ``GatherPuzzle``
(``next[i] = (s[idx[m, i]] + add[m, i]) % modulus[i]``); its labelled point model splits it into orbits of pieces,
and each rung of a ladder puts some features of those orbits right, with an exact coset table or a value network
that guides a beam search. Every solution is replayed by the caller before it is trusted.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

Word = tuple[int, ...]


# ------------------------------------------------------------------------------------------ the puzzle

@dataclass(frozen=True)
class GatherPuzzle:
    name: str
    move_names: tuple[str, ...]
    idx: np.ndarray       # (M, D) gather indices
    add: np.ndarray       # (M, D) addends applied after the gather
    modulus: np.ndarray   # (D,) reduction modulus per coordinate
    goal: np.ndarray      # (D,) solved state, uint8
    inverse: np.ndarray   # (M,) index of the inverse of each move
    cost: np.ndarray | None = None   # (M,) cost of each move (default 1)

    def apply_word(self, state: np.ndarray, word: Sequence[int]) -> np.ndarray:
        s = np.asarray(state, dtype=np.uint8)
        for m in word:
            s = ((s[self.idx[m]].astype(np.int16) + self.add[m]) % self.modulus).astype(np.uint8)
        return s

    @staticmethod
    def from_json(d: dict) -> "GatherPuzzle":
        idx = np.asarray(d["idx"], dtype=np.intp)
        return GatherPuzzle(d.get("name", ""), tuple(d["moves"]), idx,
                            np.asarray(d.get("add", np.zeros(idx.shape)), dtype=np.int16),
                            np.asarray(d.get("modulus", [256] * idx.shape[1]), dtype=np.int16),
                            np.asarray(d["goal"], dtype=np.uint8), np.asarray(d["inverse"], dtype=np.intp))


@dataclass(frozen=True)
class PointModel:
    """Every coordinate that is only moved is one point; a counter with modulus q is q points. A move is then a
    permutation of the points, and a labelled state ``lab`` (the home label of the point at each position) moves
    as ``lab[gather]``."""
    puzzle: GatherPuzzle
    n: int
    gens: np.ndarray            # (M, n) gather tables of the moves
    inverse: np.ndarray
    coord: np.ndarray           # (n,) coordinate of each point
    residue: np.ndarray         # (n,) residue of a counter point, 0 otherwise
    count: np.ndarray           # (D,) points per coordinate
    visible: np.ndarray         # (n,) visible colour of each home label

    @property
    def num_moves(self) -> int:
        return self.gens.shape[0]

    def identity(self) -> np.ndarray:
        return np.arange(self.n, dtype=np.int32)

    def compile(self, word: Sequence[int]) -> np.ndarray:
        table = self.identity()
        for m in word:
            table = table[self.gens[m]]
        return table

    def word_cost(self, word: Sequence[int]) -> int:
        cost = self.puzzle.cost
        return len(word) if cost is None else int(sum(int(cost[m]) for m in word))

    def state_to_colours(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state)
        out = np.zeros(state.shape[:-1] + (self.n,), dtype=np.int16)
        out[...] = state[..., self.coord]
        counter = self.count[self.coord] > 1
        out[..., counter] = state[..., self.coord[counter]] == self.residue[counter]
        return out


def _union_find(n: int, tables) -> np.ndarray:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in tables:
        for i in range(n):
            a, b = find(i), find(int(g[i]))
            if a != b:
                parent[a] = b
    return np.array([find(i) for i in range(n)])


def point_model(puzzle: GatherPuzzle) -> PointModel:
    idx, add, modulus = puzzle.idx, puzzle.add, puzzle.modulus
    m, d = idx.shape
    root = _union_find(d, idx)
    counter_roots = set(root[(add != 0).any(axis=0)].tolist())
    is_counter = np.array([r in counter_roots for r in root])
    count = np.where(is_counter, modulus.astype(np.int64), 1)
    offset = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    n = int(count.sum())
    coord = np.repeat(np.arange(d), count)
    residue = np.concatenate([np.arange(c) for c in count]).astype(np.int64)
    gens = np.empty((m, n), dtype=np.int32)
    for mv in range(m):
        q = count[coord]
        gens[mv] = offset[idx[mv, coord]] + np.where(q > 1, (residue - add[mv, coord]) % q, 0)
    goal = puzzle.goal.astype(np.int64)
    visible = np.where(count[coord] > 1, (residue == goal[coord]).astype(np.int64), goal[coord])
    return PointModel(puzzle, n, gens, np.asarray(puzzle.inverse), coord, residue, count, visible)


def _cycle_order(perm: np.ndarray) -> int:
    seen = np.zeros(len(perm), dtype=bool)
    order = 1
    for start in range(len(perm)):
        length, j = 0, start
        while not seen[j]:
            seen[j] = True
            j = int(perm[j])
            length += 1
        if length:
            order = order * length // math.gcd(order, length)
    return order


class WordAlgebra:
    """Free reduction of words, runs of one move reduced modulo its order, and turns merged across commuting moves."""

    def __init__(self, model: PointModel) -> None:
        self.model = model
        self.inverse = [int(x) for x in model.inverse]
        self.order = [_cycle_order(g) for g in model.gens]
        self.base = [min(m, self.inverse[m]) for m in range(model.num_moves)]
        self.sign = [1 if m == self.base[m] else -1 for m in range(model.num_moves)]
        gens = [np.asarray(g) for g in model.gens]
        self.commutes = [[bool(np.array_equal(ga[gb], gb[ga])) for gb in gens] for ga in gens]

    def _expand(self, runs) -> list[int]:
        out: list[int] = []
        for b, e in runs:
            k = self.order[b]
            out.extend([b] * e if e <= k - e else [self.inverse[b]] * (k - e))
        return out

    def reduce(self, word: Sequence[int]) -> Word:
        runs: list[list[int]] = []
        for m in word:
            b, s = self.base[int(m)], self.sign[int(m)]
            if self.inverse[b] == b:
                s = 1
            if runs and runs[-1][0] == b:
                runs[-1][1] += s
            else:
                runs.append([b, s])
            while runs:
                b2, e = runs[-1]
                e %= self.order[b2]
                if e == 0:
                    runs.pop()
                    if len(runs) >= 2 and runs[-1][0] == runs[-2][0]:
                        runs[-2][1] += runs[-1][1]
                        runs.pop()
                        continue
                else:
                    runs[-1][1] = e
                break
        return tuple(self._expand(runs))

    def simplify(self, word: Sequence[int]) -> Word:
        """``reduce``, and merge a turn into an earlier one of its move when everything between commutes with it."""
        runs: list[list[int]] = []
        for m in self.reduce(word):
            b, s = self.base[m], self.sign[m]
            if self.inverse[b] == b:
                s = 1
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
        """The reduced word as (base move, signed exponent) runs: U U U' L' -> [(U, 1), (L, -1)]."""
        out: list[tuple[int, int]] = []
        for m in self.reduce(word):
            b, s = self.base[m], self.sign[m]
            if out and out[-1][0] == b:
                out[-1] = (b, out[-1][1] + s)
            else:
                out.append((b, s))
        return out


# ------------------------------------------------------------------------------------------ structure

def _tuple_orbit(img: np.ndarray, start: tuple[int, ...], limit: int | None = None) -> list[tuple[int, ...]]:
    seen = {start}
    frontier = [start]
    while frontier:
        nxt = []
        for t in frontier:
            for g in img:
                u = tuple(int(g[x]) for x in t)
                if u not in seen:
                    seen.add(u)
                    nxt.append(u)
                    if limit is not None and len(seen) > limit:
                        return list(seen)
        frontier = nxt
    return list(seen)


def _block_system(img: np.ndarray, points: np.ndarray, a: int, b: int) -> np.ndarray:
    """Smallest block system of the action on ``points`` in which a and b share a block (Atkinson)."""
    pos = {int(p): i for i, p in enumerate(points)}
    parent = list(range(len(points)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    queue = [(pos[a], pos[b])]
    parent[find(pos[b])] = find(pos[a])
    while queue:
        x, y = queue.pop()
        for g in img:
            gx, gy = find(pos[int(g[points[x]])]), find(pos[int(g[points[y]])])
            if gx != gy:
                parent[gy] = gx
                queue.append((gx, gy))
    roots = [find(i) for i in range(len(points))]
    ids = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([ids[r] for r in roots])


@dataclass
class Orbit:
    points: np.ndarray        # sorted points of the orbit
    pieces: np.ndarray        # (n_pieces, k) points of each piece
    arrangement: np.ndarray   # (n_pieces, n, k) labels at a slot's positions given the label at its first one (-1: impossible)
    sub_blocks: list[np.ndarray]
    pattern: np.ndarray       # (n_pieces, n, k) visible colours shown, -1 where impossible
    decode_keys: list[dict]   # per slot: pattern -> canonical content label
    slot_of: np.ndarray
    index_in_slot: np.ndarray


def _build_orbit(model: PointModel, img: np.ndarray, orbit: np.ndarray) -> Orbit:
    n, size = model.n, len(orbit)
    groups: dict[int, list[int]] = {}
    assigned: set[int] = set()
    for p in map(int, orbit):           # the piece of p: the points every permutation fixing p also fixes
        if p in assigned:
            continue
        members = [p] + [int(q) for q in orbit if int(q) != p and len(_tuple_orbit(img, (p, int(q)), limit=size)) == size]
        groups[p] = sorted(members)
        assigned.update(members)
    pieces = np.array(sorted(groups.values()), dtype=np.int64)
    n_pieces, k = pieces.shape
    slot_of, idx_in_slot = np.full(n, -1), np.full(n, -1)
    for b in range(n_pieces):
        slot_of[pieces[b]] = b
        idx_in_slot[pieces[b]] = np.arange(k)
    arrangement = np.full((n_pieces, n, k), -1, dtype=np.int32)
    for b in range(n_pieces):
        home = tuple(int(x) for x in pieces[b])
        for image in _tuple_orbit(img, home):
            row = np.empty(k, dtype=np.int32)
            for t in range(k):
                row[idx_in_slot[image[t]]] = home[t]
            arrangement[slot_of[image[0]], row[0]] = row
    sub_blocks: list[np.ndarray] = []
    seen: set[bytes] = set()
    for t in range(1, k):
        ids = _block_system(img, orbit, int(pieces[0, 0]), int(pieces[0, t]))
        n_blocks = len(set(ids.tolist()))
        if n_blocks <= n_pieces or n_blocks >= len(orbit):
            continue
        id_of = dict(zip(orbit.tolist(), ids.tolist()))
        per_slot = np.empty((n_pieces, k), dtype=np.int64)
        for b in range(n_pieces):
            raw = [id_of[int(x)] for x in pieces[b]]
            order = {v: i for i, v in enumerate(dict.fromkeys(raw))}
            per_slot[b] = [order[v] for v in raw]
        if per_slot.tobytes() not in seen:
            seen.add(per_slot.tobytes())
            sub_blocks.append(per_slot)
    vis = model.visible
    pattern = np.where(arrangement >= 0, vis[np.maximum(arrangement, 0)], -1)
    decode_keys = []
    for b in range(n_pieces):
        table: dict[tuple, int] = {}
        for content in orbit:
            if arrangement[b, content, 0] >= 0:
                table.setdefault(tuple(int(x) for x in pattern[b, content]), int(content))
        decode_keys.append(table)
    return Orbit(orbit, pieces, arrangement, sub_blocks, pattern, decode_keys, slot_of, idx_in_slot)


@dataclass
class Feature:
    """``table[slot, label]``: the class of a slot whose first position holds ``label`` (-1 if impossible)."""
    name: str
    orbit: Orbit
    table: np.ndarray
    radix: np.ndarray
    goal: np.ndarray

    @property
    def n_slots(self) -> int:
        return self.table.shape[0]

    @property
    def n_classes(self) -> int:
        return int(self.radix.max())

    def compute(self, lab: np.ndarray) -> np.ndarray:
        return self.table[np.arange(self.n_slots), np.asarray(lab)[..., self.orbit.pieces[:, 0]]]

    def transition(self, gather: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``new[s] = lut[s, old[src[s]]]`` for one permutation."""
        orb = self.orbit
        q = gather[orb.pieces[:, 0]]
        src, t, labels = orb.slot_of[q], orb.index_in_slot[q], orb.points
        ok = orb.arrangement[src][:, labels, 0] >= 0
        new_content = orb.arrangement[src[:, None], labels[None, :], t[:, None]]
        old_cls = self.table[src][:, labels]
        new_cls = self.table[np.arange(self.n_slots)[:, None], np.maximum(new_content, 0)]
        lut = np.full((self.n_slots, self.n_classes), -1, dtype=np.int16)
        rows = np.broadcast_to(np.arange(self.n_slots)[:, None], old_cls.shape)
        lut[rows[ok], old_cls[ok]] = new_cls[ok]
        return src.astype(np.int16), lut


def _first_seen(p: tuple) -> tuple:
    order: dict[int, int] = {}
    return tuple(order.setdefault(x, len(order)) for x in p)


COARSENINGS: dict[str, Callable[[tuple], tuple]] = {
    "full": tuple, "multiset": lambda p: tuple(sorted(p)), "shape": _first_seen,
    "type": lambda p: tuple(sorted(p.count(c) for c in set(p))),
}


@dataclass
class Structure:
    model: PointModel
    orbits: list[Orbit]

    def decode(self, state: np.ndarray) -> np.ndarray:
        """A labelled state consistent with a visible one (look-alike pieces get the first candidate)."""
        colours = self.model.state_to_colours(np.asarray(state))
        lab = np.arange(self.model.n, dtype=np.int32)
        for i, orb in enumerate(self.orbits):
            for b in range(len(orb.pieces)):
                key = tuple(int(x) for x in colours[orb.pieces[b]])
                content = orb.decode_keys[b].get(key)
                if content is None:
                    raise ValueError(f"slot {b} of orbit {i} shows a pattern no piece can show: {key}")
                lab[orb.pieces[b]] = orb.arrangement[b, content]
        return lab

    def feature(self, orbit: int, kind: str, mask: Sequence[int] | None = None) -> Feature:
        orb, n = self.orbits[orbit], self.model.n
        keep = None if mask is None else {int(c) for c in mask}
        name = f"orbit{orbit}.{kind}" + ("" if keep is None else "@" + ",".join(map(str, sorted(keep))))

        def masked(p: tuple) -> tuple:
            return p if keep is None else tuple(c if c in keep else -1 for c in p)

        if kind in COARSENINGS:
            fn = COARSENINGS[kind]
            classify = lambda b, p: fn(masked(p))  # noqa: E731
        else:
            blocks = orb.sub_blocks[int(kind[3:])]          # "sub<i>": the colours in each sub-block

            def classify(b: int, p: tuple) -> tuple:
                groups: dict[int, list[int]] = {}
                for t, colour in enumerate(masked(p)):
                    groups.setdefault(int(blocks[b, t]), []).append(colour)
                return tuple(tuple(sorted(groups[g])) for g in sorted(groups))
        n_pieces = len(orb.pieces)
        table = np.full((n_pieces, n), -1, dtype=np.int16)
        radix = np.zeros(n_pieces, dtype=np.int64)
        for b in range(n_pieces):
            ids: dict[tuple, int] = {}
            for content in orb.points:
                if orb.arrangement[b, content, 0] >= 0:
                    table[b, content] = ids.setdefault(classify(b, tuple(int(x) for x in orb.pattern[b, content])), len(ids))
            radix[b] = len(ids)
        return Feature(name, orb, table, radix, table[np.arange(n_pieces), orb.pieces[:, 0]].copy())


def analyse(model: PointModel) -> Structure:
    img = np.empty_like(model.gens)
    for m in range(model.num_moves):
        img[m, model.gens[m]] = np.arange(model.n)
    roots = _union_find(model.n, model.gens)
    firsts = sorted(set(roots.tolist()), key=lambda r: int(np.nonzero(roots == r)[0][0]))
    orbits = [np.nonzero(roots == r)[0] for r in firsts]
    return Structure(model, [_build_orbit(model, img, pts) for pts in orbits if len(pts) > 1])


# ------------------------------------------------------------------------------------------ rungs

@dataclass
class ActionSet:
    words: list[Word]
    costs: np.ndarray
    tables: np.ndarray
    inverse: np.ndarray

    @staticmethod
    def from_words(model: PointModel, words: Sequence[Sequence[int]], inverse: Sequence[int]) -> "ActionSet":
        words = [tuple(int(m) for m in w) for w in words]
        tables = np.stack([model.compile(w) for w in words]) if words else np.empty((0, model.n), dtype=np.int32)
        return ActionSet(words, np.asarray([model.word_cost(w) for w in words], dtype=np.int64), tables,
                         np.asarray(inverse, dtype=np.int64))


class Quotient:
    """One rung as a small puzzle: its state is the features' vector, moved by ``new[s] = lut[a, s, old[src[a, s]]]``."""

    def __init__(self, features: Sequence[Feature], actions: ActionSet) -> None:
        self.features, self.actions = list(features), actions
        self.n_actions, self.costs = len(actions.words), actions.costs.copy()
        self.radix = np.concatenate([f.radix for f in self.features]).astype(np.int64)
        self.n_slots, self.n_classes = len(self.radix), int(self.radix.max())
        self.goal = np.concatenate([f.goal for f in self.features]).astype(np.uint8)
        src = np.empty((self.n_actions, self.n_slots), dtype=np.int64)
        lut = np.zeros((self.n_actions, self.n_slots, self.n_classes), dtype=np.int16)
        base = 0
        for f in self.features:
            s, c = f.n_slots, f.n_classes
            for a in range(self.n_actions):
                f_src, f_lut = f.transition(actions.tables[a])
                src[a, base:base + s] = f_src + base
                lut[a, base:base + s, :c] = f_lut
            base += s
        self.src, self.lut_u8 = src, np.maximum(lut, 0).astype(np.uint8)
        mult = [1]
        for r in self.radix[:-1].tolist():
            mult.append(mult[-1] * int(r))
        self.mult = np.array(mult, dtype=np.uint64) if mult[-1] * int(self.radix[-1]) < 1 << 63 else None   # table rungs only

    def step(self, states: np.ndarray, action: int) -> np.ndarray:
        return self.lut_u8[action, np.arange(self.n_slots), states[:, self.src[action]]]

    def project(self, lab: np.ndarray) -> np.ndarray:
        return np.concatenate([f.compute(lab) for f in self.features], axis=-1).astype(np.uint8)

    def pack(self, states: np.ndarray) -> np.ndarray:
        return (states.astype(np.uint64) * self.mult).sum(axis=-1, dtype=np.uint64)


def table_solve(q: Quotient, table: dict, state: np.ndarray, max_steps: int = 10_000) -> list[int] | None:
    """The cheapest actions to the goal, read off an exact coset table; None if the state is not in it."""
    cur = np.asarray(state, dtype=np.uint8)[None, :]
    keys = table["keys"]
    out: list[int] = []
    for _ in range(max_steps):
        key = q.pack(cur)
        pos = min(int(np.searchsorted(keys, key)[0]), len(keys) - 1)
        if keys[pos] != key[0]:
            return None
        a = int(table["action"][pos])
        if a < 0:
            return out
        out.append(a)
        cur = q.step(cur, a)
    raise RuntimeError("table walk did not terminate")


def device(name: str | None = None):
    import torch

    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def resnet(n_inputs: int, res_dim: int, num_blocks: int, batch_norm: bool, scale: float, n_slots: int | None = None):
    """DeepCubeA's value network (as in DeepXube, MIT): one-hot input as an embedding sum, residual blocks.
    ``n_slots`` given: the input is a feature vector (slot s, class c -> embedding s * classes + c); otherwise a set
    of ids (a pose per piece)."""
    import torch
    from torch import nn

    class ResBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(res_dim, res_dim), nn.Linear(res_dim, res_dim)
            self.bn1 = nn.BatchNorm1d(res_dim) if batch_norm else nn.Identity()
            self.bn2 = nn.BatchNorm1d(res_dim) if batch_norm else nn.Identity()

        def forward(self, x):
            return torch.relu(x + self.bn2(self.fc2(torch.relu(self.bn1(self.fc1(x))))))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.EmbeddingBag(n_inputs, res_dim, mode="sum")
            self.bias = nn.Parameter(torch.zeros(res_dim))
            self.bn0 = nn.BatchNorm1d(res_dim) if batch_norm else nn.Identity()
            self.blocks = nn.ModuleList([ResBlock() for _ in range(num_blocks)])
            self.out = nn.Linear(res_dim, 1)
            if n_slots is not None:
                self.register_buffer("offsets", torch.arange(n_slots) * (n_inputs // n_slots), persistent=False)

        def forward(self, states):
            x = states.long() + self.offsets if n_slots is not None else states.long()
            x = torch.relu(self.bn0(self.embed(x) + self.bias))
            for block in self.blocks:
                x = block(x)
            return self.out(x).float() * scale

    return Net()


def evaluate(net, states, chunk: int = 1 << 17):
    """The network on many states, in chunks, under bf16 autocast on the GPU. Returns (N,) float32."""
    import torch

    out = []
    with torch.no_grad():
        for s in range(0, states.shape[0], chunk):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=states.is_cuda):
                out.append(net(states[s:s + chunk]).float().reshape(-1))
    return torch.cat(out) if out else torch.empty(0, device=states.device)


class RungValue:
    """A trained value network for one rung, with a batched beam search on the GPU on top."""

    widths = (256, 4096, 32768)

    def __init__(self, q: Quotient, path: Path, dev) -> None:
        import torch

        data = torch.load(path, map_location=dev, weights_only=False)
        cfg = data["cfg"]
        self.dev, self.walk_max = dev, cfg.get("walk_max", 30)
        self.net = resnet(q.n_slots * q.n_classes, cfg.get("res_dim", 1000), cfg.get("num_blocks", 4),
                          cfg.get("batch_norm", True), float(q.costs.mean()), n_slots=q.n_slots).to(dev)
        self.net.load_state_dict(data["net"])
        self.net.eval()
        t = lambda a, dtype: torch.as_tensor(a, dtype=dtype, device=dev)  # noqa: E731
        a, s, c = q.n_actions, q.n_slots, q.n_classes
        self.n_actions = a
        self.src, self.lut = t(q.src, torch.long), t(q.lut_u8.reshape(-1), torch.uint8)
        self.base = torch.arange(a, device=dev)[:, None] * (s * c) + torch.arange(s, device=dev)[None, :] * c
        self.goal, self.costs = t(q.goal, torch.uint8), t(q.costs, torch.float32)
        gen = torch.Generator().manual_seed(20260713)
        self.hash_vec = torch.randint(1, 2 ** 62, (s,), dtype=torch.int64, generator=gen).to(dev)

    def is_goal(self, states):
        return (states == self.goal).all(dim=-1)

    def value(self, states):
        import torch

        v = evaluate(self.net, states).clamp_(min=0)
        return torch.where(self.is_goal(states), torch.zeros_like(v), v)

    def solve(self, vec, width: int | None, weight: float) -> list[int] | None:
        import torch

        start = torch.as_tensor(vec, dtype=torch.uint8, device=self.dev)
        if width is None:
            widths = self.widths
        else:
            widths = tuple(dict.fromkeys(min(w, self.widths[-1]) for w in (width, 8 * width, 64 * width)))
        for w in widths:
            found = self.beam(start, w, max(200, 6 * self.walk_max), weight)
            if found is not None:
                return found
        return None

    def beam(self, start, width: int, max_steps: int, weight: float, chunk: int = 1 << 15) -> list[int] | None:
        """Expand every beam state by every action, drop duplicates and expanded states, keep the ``width`` best by
        f = weight * g + h. Costs differ, so the search goes on while a beam state could still beat the best goal."""
        import torch

        dev, n_act, costs = self.dev, self.n_actions, self.costs
        beam = start.reshape(1, -1)
        if bool(self.is_goal(beam)[0]):
            return []
        hashed = lambda s: (s.long() * self.hash_vec).sum(dim=-1)  # noqa: E731
        g = torch.zeros(1, device=dev)
        visited = hashed(beam)
        parents: list = []
        actions: list = []
        best_cost, best_path = float("inf"), None
        with torch.no_grad():
            for step in range(max_steps):
                parts = []
                for s in range(0, beam.shape[0], chunk):
                    part = beam[s:s + chunk]
                    n = part.shape[0]
                    kids = self.lut[part[:, self.src].long() + self.base[None]].reshape(n * n_act, -1)
                    kg = (g[s:s + chunk, None] + costs[None, :]).reshape(-1)
                    par = torch.arange(s, s + n, device=dev).repeat_interleave(n_act)
                    act = torch.arange(n_act, device=dev).repeat(n)
                    solved = self.is_goal(kids)
                    if solved.any():
                        i = int(torch.argmin(torch.where(solved, kg, torch.full_like(kg, float("inf")))))
                        if float(kg[i]) < best_cost:
                            best_cost, best_path = float(kg[i]), (step, int(par[i]), int(act[i]))
                    keep = ~solved & (kg < best_cost)
                    parts.append((kids[keep], kg[keep], par[keep], act[keep]))
                kids, kg, par, act = (torch.cat(x) for x in zip(*parts))
                del parts
                if kids.shape[0] == 0:
                    break
                h = hashed(kids)
                order = torch.argsort(kg, stable=True)
                order = order[torch.argsort(h[order], stable=True)]
                hs = h[order]
                first = torch.ones(hs.shape[0], dtype=torch.bool, device=dev)
                first[1:] = hs[1:] != hs[:-1]
                order, hs = order[first], hs[first]
                pos = torch.searchsorted(visited, hs).clamp_(max=visited.shape[0] - 1)
                order = order[visited[pos] != hs]
                if order.shape[0] == 0:
                    break
                kids, kg, par, act = kids[order], kg[order], par[order], act[order]
                f = weight * kg + self.value(kids)
                if f.shape[0] > width:
                    top = torch.topk(f, width, largest=False).indices
                    kids, kg, par, act = kids[top], kg[top], par[top], act[top]
                beam, g = kids, kg
                parents.append(par.cpu())
                actions.append(act.cpu())
                visited = torch.sort(torch.cat([visited, hashed(beam)]))[0]
                if best_path is not None and float(g.min()) + float(costs.min()) >= best_cost:
                    break
        if best_path is None:
            return None
        step, idx, action = best_path
        out = [action]
        for t in range(step - 1, -1, -1):
            out.append(int(actions[t][idx]))
            idx = int(parents[t][idx])
        return out[::-1]


@dataclass
class Rung:
    name: str
    quotient: Quotient
    table: dict | None = None
    value: RungValue | None = None


class Ladder:
    """A trained ladder loaded from its files: ``rungNN_<name>.json`` (the rung's actions) and ``.npz`` (an exact
    table) or ``.pt`` (a value network). ``specs``: (name, features, mode) per rung, features as (orbit, kind[, mask])."""

    def __init__(self, puzzle: GatherPuzzle, specs: Sequence[tuple], folder: Path, device_name: str | None = None) -> None:
        self.puzzle = puzzle
        self.model = point_model(puzzle)
        self.structure = analyse(self.model)
        self.alg = WordAlgebra(self.model)
        self.rungs: list[Rung] = []
        dev = None
        for i, (name, feats, mode) in enumerate(specs):
            stem = folder / f"rung{i:02d}_{name}"
            saved = json.loads(stem.with_suffix(".json").read_text())
            features = [self.structure.feature(*fs) for fs in feats]
            q = Quotient(features, ActionSet.from_words(self.model, saved["words"], saved["inverse"]))
            rung = Rung(name, q)
            if mode == "table":
                with np.load(stem.with_suffix(".npz")) as z:
                    rung.table = {"keys": z["keys"], "action": z["action"]}
            else:
                dev = dev or device(device_name)
                rung.value = RungValue(q, stem.with_suffix(".pt"), dev)
            self.rungs.append(rung)

    def solve(self, state: np.ndarray, beam: int | None = None, weight: float = 0.3) -> tuple[Word, list[int]]:
        """A visible state -> (the simplified word, the cost spent per rung). Raises LookupError when a rung fails."""
        lab = self.structure.decode(state)
        pieces: list[Word] = []
        per_rung: list[int] = []
        for rung in self.rungs:
            q = rung.quotient
            vec = q.project(lab)
            if rung.table is not None:
                acts = table_solve(q, rung.table, vec)
                if acts is None:
                    raise LookupError(f"rung {rung.name}: the state is outside its table")
            else:
                acts = rung.value.solve(vec, beam, weight)
                if acts is None:
                    raise LookupError(f"rung {rung.name}: the search found no solution")
            for a in acts:
                lab = lab[q.actions.tables[a]]
                pieces.append(q.actions.words[a])
            per_rung.append(int(sum(int(q.actions.costs[a]) for a in acts)))
        return self.alg.simplify(self.alg.reduce([m for w in pieces for m in w])), per_rung


def load_specs(path: Path) -> list[tuple]:
    """Rung specs from a ladder.json written by Cube_Solving_Pipeline."""
    saved = json.loads(path.read_text())
    return [(d["name"], [tuple(f[:2]) + ((tuple(f[2]),) if len(f) > 2 and f[2] is not None else ()) for f in d["features"]],
             d.get("mode", "table")) for d in (saved["specs"] if isinstance(saved, dict) else saved)]

