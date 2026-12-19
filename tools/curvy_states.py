"""A pool of Curvy Copter Plus states for the synthetic photos, made with the solver's legality oracle.

The browser engine checks every turn against the real piece shapes (about 5 ms a move), too slow to scramble
a jumbling puzzle tens of thousands of times. The solver's batched oracle (third_party/curvy_solver,
puzzles/curvy/oracle.py, checked move for move against the engine) makes the same moves for a whole batch at
once. tools/gen_dataset.py --puzzle curvy calls this when a dataset folder has no states.bin yet.

The pool mixes, by share of the states:
    cube      0.25   cube-shaped: 1-40 random moves of the cube-shape puzzle (half turns and jumbling loops that
                     come back flush), so corners, petals and triangles are mixed but nothing sticks out
    jumbled   0.60   a cube-shaped state, then a random walk of 2-120 proposed moves (a blocked proposal does
                     nothing), so anything from one turn out of shape to deeply jumbled
    near      0.15   a few proposed moves from solved
    twisted   0      cube-shaped (any colours, as "cube"), then 1-3 small triangles twisted in their own slots: the
                     puzzle looks like a cube but for those triangles, tilted 27° and standing 4 mm proud, the closest
                     look-alikes it has (not made by the default mix; ask for it with --mix)

    python tools/curvy_states.py --out ../puzzle-data/curvy/v1/train/states.bin --count 40000 --seed 1
    python tools/curvy_states.py --out ... --mix twisted=1                      # only twisted-triangle states

File format: count x 68 little-endian uint16 pose ids (the solver's), then count uint8 kinds (0 cube,
1 jumbled, 2 near, 3 twisted).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOLVER = ROOT / "third_party" / "curvy_solver"
sys.path.insert(0, str(ROOT))
KINDS = {"cube": 0, "jumbled": 1, "near": 2, "twisted": 3}
SHARES = {"cube": 0.25, "jumbled": 0.60, "near": 0.15, "twisted": 0.0}


def parse_mix(text: str | None) -> dict[str, float]:
    """"twisted=1" or "cube=0.2,jumbled=0.5,twisted=0.3" -> shares adding up to 1 (missing kinds get 0)."""
    if not text:
        return dict(SHARES)
    out = {k: 0.0 for k in KINDS}
    for part in text.split(","):
        k, v = part.split("=")
        if k.strip() not in KINDS:
            raise SystemExit(f"unknown state kind {k!r}; known: {', '.join(KINDS)}")
        out[k.strip()] = float(v)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def twist_triangles(poses: np.ndarray, rng: np.random.Generator, layout=None) -> np.ndarray:
    """Cube-shaped states (any colours) with small triangles twisted in their own slots, as a real puzzle can show
    them: 1-3 triangles twisted at random, then the twists balanced (layout.twists_add_up, the rule the solver's
    shape walk confirms) by twisting one more triangle on some face (most of the time) or by turning a corner in its
    place. So 1-4 triangles stand out, on one face or several, and every state is reachable."""
    from scanner.puzzles.curvy.layout import CORNER, load_layout

    lay = layout or load_layout()
    by_slot: dict[int, list[int]] = {}
    for x, pl in lay.twisted_triangles.items():
        by_slot.setdefault(pl, []).append(x)
    slots_all = sorted(by_slot)
    out = np.array(poses, dtype=np.int64).copy()
    for row in out:
        pl = lay.pose_placement[row]
        k = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
        chosen = list(rng.choice(slots_all, size=k, replace=False))
        for slot in chosen:
            row[int(np.nonzero(pl == slot)[0][0])] = int(rng.choice(by_slot[int(slot)]))
        need = (lay.home_twist - int(lay.twist_step[row].sum())) % 3
        if need:
            if rng.random() < 0.7:                          # one more triangle, twisted the way that balances
                slot = int(rng.choice([s_ for s_ in slots_all if s_ not in chosen]))
                row[int(np.nonzero(pl == slot)[0][0])] = next(x for x in by_slot[slot] if lay.twist_step[x] == need)
            else:                                           # or a corner turned in its place
                i = int(rng.choice(np.nonzero(lay.piece_kind == CORNER)[0]))
                row[i] = next(y for y in lay.placement_poses[int(lay.pose_placement[row[i]])]
                              if (lay.twist_step[y] - lay.twist_step[row[i]]) % 3 == need)
        if lay.check_state(row) or not lay.twists_add_up(row):
            raise RuntimeError("a twisted state came out overlapping or with its twists not adding up")
    return out


def solver_dir() -> Path:
    from scanner.paths import DATA

    return Path(os.environ.get("CUBE_SCANNER_CURVY", DATA / "ladders" / "curvy_plus"))


def make_pool(count: int, seed: int, device: str = "cpu", batch: int = 4096, log=print, mix: dict[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    sys.path.insert(0, str(SOLVER))
    import torch
    from puzzles.curvy.oracle import CurvyOracle, read_facts
    from puzzles.curvy.plus_home import load_home_puzzle, replay

    d = solver_dir()
    if not (d / "facts" / "header.json").is_file():
        raise SystemExit(f"no Curvy Copter Plus solver data in {d}: python tools/import_ladder.py --puzzle curvy")
    oracle = CurvyOracle(read_facts(d / "facts"), device)
    _home, words, _ = load_home_puzzle(d / "home_puzzle.npz")
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=oracle.device).manual_seed(seed)
    shares = mix or SHARES
    n = {k: int(round(count * s)) for k, s in shares.items()}
    big = max(n, key=lambda k: shares[k])
    n[big] = count - sum(v for k, v in n.items() if k != big)
    out, kinds = [], []
    t0 = time.time()

    def cube_states(m: int) -> torch.Tensor:
        """m cube-shaped states, each after 1-40 random cube-shape moves (each move checked by the oracle)."""
        s = oracle.home(m)
        rounds = rng.integers(1, 41, m)
        for r in range(int(rounds.max())):
            live = np.flatnonzero(rounds > r)
            pick = rng.integers(0, len(words), len(live))
            end, ok = replay(oracle, s[live], [list(words[i]) for i in pick])
            if not bool(ok.all()) or not bool(oracle.is_home_shape(end).all()):
                raise RuntimeError("a cube-shape move was blocked or left the cube shape")
            s[live] = end
        return s

    def walk(s: torch.Tensor, steps: np.ndarray) -> torch.Tensor:
        """Random walks of a given number of proposals each (a blocked proposal leaves the state)."""
        rows = torch.arange(s.shape[0], device=oracle.device)
        for r in range(int(steps.max())):
            tok = torch.randint(0, 36, (s.shape[0],), device=oracle.device, generator=gen)
            turns = oracle.resolve(s)[rows, tok]
            turns = torch.where(torch.as_tensor(steps > r, device=oracle.device), turns, torch.full_like(turns, -1))
            s = oracle.apply(s, turns)
        return s

    for kind in ("cube", "jumbled", "near", "twisted"):
        for a in range(0, n[kind], batch):
            m = min(batch, n[kind] - a)
            if kind == "cube":
                s = cube_states(m)
            elif kind == "jumbled":
                s = walk(cube_states(m), rng.integers(2, 121, m))
            elif kind == "near":
                s = walk(oracle.home(m), rng.integers(1, 9, m))
            else:
                s = torch.as_tensor(twist_triangles(cube_states(m).cpu().numpy(), rng), device=oracle.device)
            out.append(s.cpu().numpy().astype(np.uint16))
            kinds.append(np.full(m, KINDS[kind], dtype=np.uint8))
            log(f"  {kind}: {a + m}/{n[kind]}  ({time.time() - t0:.0f} s)")
    states, kinds_arr = np.concatenate(out), np.concatenate(kinds)
    order = rng.permutation(len(states))
    return states[order], kinds_arr[order]


def save(path: Path, states: np.ndarray, kinds: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(states.astype("<u2").tobytes())
        f.write(kinds.astype(np.uint8).tobytes())
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cpu", help="cpu or cuda (the oracle is fast on either)")
    ap.add_argument("--mix", help='shares of the state kinds, e.g. "twisted=1" (default: cube 0.25, jumbled 0.6, near 0.15)')
    args = ap.parse_args()
    states, kinds = make_pool(args.count, args.seed, args.device, mix=parse_mix(args.mix))
    save(Path(args.out), states, kinds)
    print(f"{len(states)} states -> {args.out}")


if __name__ == "__main__":
    main()
