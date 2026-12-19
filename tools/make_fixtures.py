"""Golden outputs of the Python decoders, for the browser port's tests (web/tests/fixtures/decode-*.json).

    python tools/make_fixtures.py

Each case is an input (a hand-edited observation, or reader-like log-probabilities) and what the Python decoder
answers. The cases: solved states, scrambles, scrambles with stickers changed by hand, and noisy readings of scrambles
(each position's true value made likely, the rest random), some with a few positions read wrong on purpose.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "web" / "tests" / "fixtures"


def noisy(rng, truth: np.ndarray, k: int, strength: float, wrong: int) -> np.ndarray:
    """(n, k) log-probabilities that favour ``truth`` (with ``wrong`` positions favouring something else)."""
    n = len(truth)
    logits = rng.normal(0.0, 1.0, (n, k))
    target = truth.copy()
    for i in rng.choice(n, size=wrong, replace=False):
        target[i] = (target[i] + rng.integers(1, k)) % k
    logits[np.arange(n), target] += strength * rng.uniform(0.6, 1.4, n)
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    return np.round(logp, 6)


def maltese(rng) -> list[dict]:
    from scanner.maltese.decode import decode_exact, decode_probs
    from scanner.maltese.layout import Observation, load_layout

    lay = load_layout()
    cases = []
    for i in range(12):
        obs = lay.solved if i == 0 else lay.random_state(rng, 40)
        if i % 3 == 2:                                    # a hand-edit mistake: two cells or a gear changed
            cells, gc, gq = obs.cells.copy(), obs.gear_colour.copy(), obs.gear_quarter.copy()
            a, b = rng.choice(96, 2, replace=False)
            cells[a], cells[b] = cells[b], cells[a]
            if i % 2:
                gq[rng.integers(24)] = (gq[rng.integers(24)] + 1) % 4
            obs = Observation(cells, gc, gq)
        cases.append({"kind": "exact", "input": obs.to_json(), "output": decode_exact(obs, lay).to_json()})
    for i in range(16):
        obs = lay.random_state(rng, 40)
        wrong = [0, 1, 3, 8][i % 4]
        cp = np.exp(noisy(rng, obs.cells, 6, 6.0, wrong))
        gcp = np.exp(noisy(rng, obs.gear_colour, 6, 6.0, wrong // 3))
        gqp = np.exp(noisy(rng, obs.gear_quarter, 4, 6.0, wrong // 3))
        # a whole-cube turn too, as photos give it
        rot = lay.rotations[int(rng.integers(len(lay.rotations)))]
        cp, gcp = cp[rot.cells], gcp[rot.gears]
        gqp = np.stack([np.roll(gqp[g], int(rot.dk[j])) for j, g in enumerate(rot.gears)])
        cases.append({"kind": "probs", "input": {"cells": np.round(cp, 7).tolist(), "gearColour": np.round(gcp, 7).tolist(), "gearQuarter": np.round(gqp, 7).tolist()},
                      "output": decode_probs(np.round(cp, 7), np.round(gcp, 7), np.round(gqp, 7), lay).to_json()})
    return cases


def tangram(rng) -> list[dict]:
    from scanner.tangram.decode import decode_exact, decode_logp
    from scanner.tangram.layout import load_layout

    lay = load_layout()
    cases = []
    for i in range(12):
        obs = lay.observe(lay.solved_orient if i == 0 else lay.random_state(rng, 60))
        if i % 3 == 2:
            a, b = rng.choice(np.nonzero(obs != 6)[0], 2, replace=False)
            obs[a], obs[b] = obs[b], obs[a]
        cases.append({"kind": "exact", "input": obs.tolist(), "output": decode_exact(obs, lay).to_json()})
    for i in range(16):
        obs = lay.observe(lay.random_state(rng, 60))
        logp = noisy(rng, obs, 7, 5.0, [0, 1, 3, 6][i % 4])
        cases.append({"kind": "logp", "input": logp.tolist(), "output": decode_logp(logp, lay).to_json()})
    return cases


def curvy(rng) -> list[dict]:
    from scanner.curvy.decode import decode_exact, decode_logp
    from scanner.curvy.layout import load_layout

    lay = load_layout()
    cases = []
    solved = lay.solved.copy()
    for i in range(4):
        obs = solved.copy()
        if i >= 1:
            on = np.nonzero(obs != 6)[0]
            for _ in range(i):
                a, b = rng.choice(on, 2, replace=False)
                obs[a], obs[b] = obs[b], obs[a]
        cases.append({"kind": "exact", "input": obs.tolist(), "output": decode_exact(obs, lay).to_json()})
    for i in range(6):
        logp = noisy(rng, solved, 7, 5.0, [0, 2, 6][i % 3])
        cases.append({"kind": "logp", "input": logp.tolist(), "output": decode_logp(logp, lay).to_json()})
    return cases


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("maltese", maltese), ("tangram", tangram), ("curvy", curvy)):
        cases = fn(np.random.default_rng(7))
        path = OUT / f"decode-{name}.json"
        path.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {len(cases)} cases, {path.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
