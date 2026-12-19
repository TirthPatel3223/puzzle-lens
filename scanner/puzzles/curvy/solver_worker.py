"""The Curvy Copter Plus solver in a process of its own (started by solver.py; not imported by the scanner).

The solver (third_party/curvy_solver: the batched legality oracle, the learned shape rung and the cube-shape
ladder, from Cube_Solving_Pipeline) imports itself as ``core`` and ``puzzles``, like the older solver in
third_party/cube_solver that the other puzzles use, and the two ``core`` packages differ. So it runs here, with
only its own folder on the path, and answers one JSON request per line on stdin:

    {"op": "solve", "poses": [68 pose ids], "beam": null}    -> {"ok": true, "moves": [...], "shape": 15, ...}
    {"op": "check", "poses": [68 pose ids]}                  -> {"ok": true, "reachable": true, "walk": 12, "twists": true}

Every move of a solution is replayed with the oracle (each must be what some token resolves to at that state)
and the end must show one colour per face; a move is reported with its exact turn and the token that makes it.

    python scanner/puzzles/curvy/solver_worker.py <solver data dir> [cpu|cuda]
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
SOLVER = HERE.parents[3] / "third_party" / "curvy_solver"


def main() -> None:
    data = Path(sys.argv[1])
    device = sys.argv[2] if len(sys.argv) > 2 else None
    sys.path[:] = [str(SOLVER)] + [p for p in sys.path if "cube_solver" not in p and Path(p).resolve() != HERE.parent]
    import numpy as np
    import torch

    import puzzles.curvy.plus_home as ph
    from puzzles.curvy import plus_solver as ps
    from puzzles.curvy.oracle import CurvyOracle, read_facts

    out = sys.stdout
    sys.stdout = sys.stderr                     # anything the solver prints goes to the log, not the answers

    def say(msg: dict) -> None:
        out.write(json.dumps(msg) + "\n")
        out.flush()

    t0 = time.time()
    try:
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        oracle = CurvyOracle(read_facts(data / "facts"), dev)
        home_path = data / "home_puzzle.npz"
        original = ph.load_home_puzzle
        ps.load_home_puzzle = lambda path=home_path: original(path)
        davi = ps.load_shape_rung(oracle, data / "shape_davi.pt")
        ladder, _home, words = ps.load_home_ladder(data / "home_ladder")
        solver = ps.PlusSolver(oracle, davi, ladder, words)
    except Exception as err:                    # reported to the scanner, which shows it
        say({"ready": False, "error": f"{type(err).__name__}: {err}"})
        return
    h = oracle.facts.header
    turns = h["turns"]
    tokens = h["tokens"]
    pose_twist = np.asarray([p["twist"] for p in h["poses"]])
    corners = np.asarray([i for i, p in enumerate(h["pieces"]) if p["kind_name"] == "corner"])
    home_twist = int(pose_twist[np.asarray([p["home_pose"] for p in h["pieces"]])[corners]].sum() % 3)
    say({"ready": True, "device": str(oracle.device), "seconds": round(time.time() - t0, 1), "signature": h.get("signature")})

    def tensor(poses) -> torch.Tensor:
        return torch.as_tensor(np.asarray(poses, dtype=np.int64)[None], device=oracle.device)

    def describe(start: np.ndarray, word: list[int]) -> list[dict]:
        """Each move with the token that makes it there (its notation) and its exact turn."""
        s = tensor(start)
        moves = []
        for m in word:
            made = oracle.resolve(s)[0].cpu().numpy()
            which = [k for k in range(len(tokens)) if int(made[k]) == m]
            if not which:
                raise AssertionError("a move of the solution is blocked")
            t = turns[m]
            # The half turn's own token if it makes it, else the jumble stop's.
            k = next((k for k in which if tokens[k] == t["name"]), which[0])
            moves.append({"turn": int(m), "token": tokens[k], "edge": h["edges"][t["axis"]], "angle": float(t["angle"]),
                          "cos": float(t["cos"]), "sin": float(t["sin"])})
            s = oracle.apply(s, torch.as_tensor([m], device=oracle.device))
        return moves

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            poses = np.asarray(req["poses"], dtype=np.int64)
            if req["op"] == "solve":
                t = time.time()
                sol = solver.solve(poses, beam=req.get("beam"), time_limit=req.get("time_limit"))
                say({"ok": True, "moves": describe(poses, list(map(int, sol.word))), "shape": int(sol.shape_moves),
                     "home": int(sol.home_moves), "perRung": [int(x) for x in sol.per_rung], "seconds": round(time.time() - t, 2)})
            elif req["op"] == "check":
                t = time.time()
                if bool(oracle.is_home_shape(tensor(poses))[0]):
                    walk, end = [], poses
                else:
                    walk, _width = solver.shape_phase(poses, width=req.get("width", 2000), widen=req.get("widen", 1))
                    end = None
                    if walk is not None:
                        end, k = ps.replay(oracle, poses, walk)
                        if k >= 0:
                            walk, end = None, None
                if walk is None:
                    say({"ok": True, "reachable": False, "walk": None, "twists": None, "seconds": round(time.time() - t, 2)})
                else:
                    twists = int(pose_twist[np.asarray(end)[corners]].sum() % 3) == home_twist
                    say({"ok": True, "reachable": True, "walk": len(walk), "twists": bool(twists), "seconds": round(time.time() - t, 2)})
            else:
                say({"ok": False, "error": f"unknown op {req['op']!r}"})
        except ps.SolveError as err:
            say({"ok": False, "unsolvable": True, "error": str(err)})
        except Exception as err:
            traceback.print_exc()
            say({"ok": False, "error": f"{type(err).__name__}: {err}"})


if __name__ == "__main__":
    main()
