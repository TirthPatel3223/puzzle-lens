"""The Curvy Copter Plus's solver: the one trained in Cube_Solving_Pipeline, run in a process of its own.

It has three parts (docs/bandaged.md, section 5, there): a batched legality oracle that decides every move
the way the 3D engine does, a learned *shape rung* (a value network over poses, by masked DAVI) whose beam search
walks a jumbled puzzle back to the cube shape, and a ladder for the cube-shape puzzle (half turns and jumbling
loops that come back flush). 200 of 200 of the simulator's own full scrambles solved, about 280 moves in about
2 s on the GPU. Its code is copied into third_party/curvy_solver/, its tables and networks into
data/ladders/curvy_plus/ (``python tools/import_ladder.py --puzzle curvy``).

**Why a separate process.** That solver imports itself as ``core`` and ``puzzles``, as the older solver the
other puzzles use does, and the two ``core`` packages differ. solver_worker.py runs it with only its own folder
on the path and answers JSON lines.

**The two sides' states are the same thing.** Both are a pose per piece, numbered by the solver's facts export
(shared/curvy/facts_header.json is a copy of its header; the worker refuses to answer if its signature differs).
A solution comes back as exact turns with their tokens ("UF+", "UF"), replayed on the oracle with every move
checked and ending solved; the page replays it once more on the 3D engine before showing it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from scanner.core.services import NotSolvable, SolverNotReady, SolverStatus
from scanner.paths import DATA, ROOT

from .layout import load_layout

__all__ = ["CurvyCheck", "CurvySolution", "CurvySolverService", "NotSolvable", "SolverNotReady", "SolverStatus"]

WORKER = Path(__file__).with_name("solver_worker.py")
NEEDED = ("facts/header.json", "facts/pairs.i32", "home_puzzle.npz", "shape_davi.pt", "home_ladder/ladder.json")


@dataclass
class CurvySolution:
    moves: list[dict]                  # [{"turn", "token", "edge", "angle" (degrees), "cos", "sin"}, ...]
    shape_moves: int                   # the walk back to the cube shape
    seconds: float
    detail: dict
    verified: bool = True

    @property
    def word(self) -> str:
        return " ".join(m["token"] for m in self.moves)

    def to_json(self) -> dict:
        return {"word": self.word, "moves": self.moves, "turns": len(self.moves), "shapeMoves": self.shape_moves,
                "seconds": round(self.seconds, 2), "verified": self.verified, "source": "solver", "detail": self.detail}


@dataclass
class CurvyCheck:
    """Can moves reach a state? The shape walk found a way to the cube shape (so the shape is reachable), and
    there the corners' twists add up (the only condition left)."""

    reachable: bool
    walk: int | None
    twists: bool | None
    seconds: float

    @property
    def legal(self) -> bool:
        return bool(self.reachable and self.twists)

    def to_json(self) -> dict:
        return {"reachable": self.reachable, "walk": self.walk, "twists": self.twists, "legal": self.legal, "seconds": round(self.seconds, 2)}


class CurvySolverService:
    def __init__(self, data_dir: Path | None = None, device: str | None = None, timeout: float = 180.0) -> None:
        self.layout = load_layout()
        self.dir = Path(data_dir or os.environ.get("CUBE_SCANNER_CURVY", DATA / "ladders" / "curvy_plus"))
        self.device = device or os.environ.get("CUBE_SCANNER_CURVY_DEVICE")
        self.timeout = timeout
        self.status = SolverStatus()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    # -- the worker -----------------------------------------------------------------------------------
    def _start(self) -> None:
        missing = [n for n in NEEDED if not (self.dir / n).exists()]
        if missing:
            raise SolverNotReady(f"The Curvy Copter Plus solver is not in {self.dir} (missing {', '.join(missing)}). "
                                 "Copy it there: python tools/import_ladder.py --puzzle curvy")
        if not (ROOT / "third_party" / "curvy_solver" / "puzzles" / "curvy" / "plus_solver.py").exists():
            raise SolverNotReady("The Curvy Copter Plus solver's code is not in third_party/curvy_solver.")
        args = [sys.executable, str(WORKER), str(self.dir)] + ([self.device] if self.device else [])
        log = (DATA / "cache" / "curvy_solver.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        self._log = log.open("a", encoding="utf-8")
        self._proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True, bufsize=1,
                                      cwd=str(ROOT))
        hello = self._read(timeout=300.0)
        if not hello.get("ready"):
            self._stop()
            raise SolverNotReady(f"The Curvy Copter Plus solver did not start: {hello.get('error', 'no answer')} (see {log})")
        if hello.get("signature") != self.layout.facts_signature:
            self._stop()
            raise SolverNotReady("The Curvy Copter Plus solver's tables are for other poses than shared/curvy/layout.json; "
                                 "re-import them, or regenerate the layout from their header")
        self.status.detail = f"Loaded in {hello.get('seconds')} s on {hello.get('device')} from {self.dir}"

    def _read(self, timeout: float) -> dict:
        assert self._proc is not None and self._proc.stdout is not None
        box: list[str] = []
        t = threading.Thread(target=lambda: box.append(self._proc.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if not box or not box[0]:
            self._stop()
            raise SolverNotReady("The Curvy Copter Plus solver stopped answering (see data/cache/curvy_solver.log)")
        return json.loads(box[0])

    def _stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
            except OSError:
                pass
            self._proc = None

    def _ask(self, req: dict) -> dict:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            return self._read(self.timeout)

    def close(self) -> None:
        with self._lock:
            self._stop()

    # -- what the server calls -------------------------------------------------------------------------
    def load(self) -> SolverStatus:
        if self.status.state in ("ready", "missing"):
            return self.status
        self.status = SolverStatus("loading", "Loading the Curvy Copter Plus solver")
        try:
            with self._lock:
                if self._proc is None:
                    self._start()
            self.status = SolverStatus("ready", self.status.detail or "ready")
        except SolverNotReady as err:
            self.status = SolverStatus("missing", str(err))
        except Exception as err:
            self.status = SolverStatus("error", f"{type(err).__name__}: {err}")
        return self.status

    def _ready(self) -> None:
        if self.status.state != "ready":
            status = self.load()
            if status.state != "ready":
                raise SolverNotReady(status.detail)

    def _poses(self, poses: Sequence[int]) -> list[int]:
        p = np.asarray(poses, dtype=np.int64)
        problems = self.layout.check_state(p)
        if problems:
            raise ValueError("; ".join(problems))
        return p.tolist()

    def solve(self, poses: Sequence[int], beam: int | None = None, time_limit: float | None = None) -> CurvySolution:
        p = self._poses(poses)
        self._ready()
        t0 = time.time()
        ans = self._ask({"op": "solve", "poses": p, "beam": beam, "time_limit": time_limit})
        if not ans.get("ok"):
            if ans.get("unsolvable"):
                raise NotSolvable(ans.get("error", ""))
            raise RuntimeError(ans.get("error", "the solver failed"))
        return CurvySolution(ans["moves"], int(ans["shape"]), time.time() - t0,
                             {"perRung": ans.get("perRung"), "homeMoves": ans.get("home"), "solverSeconds": ans.get("seconds")})

    def check(self, poses: Sequence[int]) -> CurvyCheck:
        p = self._poses(poses)
        self._ready()
        ans = self._ask({"op": "check", "poses": p})
        if not ans.get("ok"):
            raise RuntimeError(ans.get("error", "the solver failed"))
        return CurvyCheck(bool(ans["reachable"]), ans.get("walk"), ans.get("twists"), float(ans.get("seconds", 0.0)))
