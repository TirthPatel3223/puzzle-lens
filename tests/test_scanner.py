"""Decoders, face searches (with readings made from known states: no networks needed), the API, and the solvers
(``-m solver``: needs data/ladders)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from scanner.server import create_app
from scanner.vision import EMPTY, HIDDEN, N_CLASSES

CURVY = json.loads((Path(__file__).parent / "fixtures" / "curvy_states.json").read_text(encoding="utf-8"))


def soft(labels, n: int, rng, sure: float = 0.97, wrong: float = 0.0, hidden: float = 0.0) -> np.ndarray:
    """Probabilities with ``sure`` on each label; some rows misread, some hidden (for 8-class readings)."""
    p = np.full((len(labels), n), (1 - sure) / (n - 1))
    for i, c in enumerate(labels):
        if n == N_CLASSES and c != EMPTY and rng.random() < hidden:
            p[i] = 0.01
            p[i, HIDDEN] = 0.93
        elif rng.random() < wrong:
            p[i, c], p[i, int(rng.choice([k for k in range(min(n, 7)) if k != c]))] = 0.3, 0.6
        else:
            p[i, c] = sure
        p[i] /= p[i].sum()
    return p


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


# ------------------------------------------------------------------------------------------ Maltese Gear Cube

def test_maltese_decode_and_arrangement():
    from scanner.maltese.decode import decode_exact
    from scanner.maltese.layout import N_COLOURS, load_layout
    from scanner.maltese.vision import FaceReading, MalteseVision

    lay = load_layout()
    v = MalteseVision(device="cpu")
    for seed in range(4):
        rng = np.random.default_rng(seed)
        truth = lay.rotations[int(rng.integers(24))].apply(lay.random_state(rng, 60))
        d = decode_exact(truth, lay)
        assert d.legal and d.state144 is not None
        readings, order = [], rng.permutation(6)
        for f in order:
            own = FaceReading(soft(truth.cells[16 * f:16 * f + 16], N_COLOURS, rng, wrong=0.03), soft(truth.gear_colour[4 * f:4 * f + 4], N_COLOURS, rng),
                              soft(truth.gear_quarter[4 * f:4 * f + 4], 4, rng))
            readings.append(own.turned(-int(rng.integers(4)) % 4))
        a = v.find_arrangement(readings)
        assert a.decode.legal and a.decode.observation == d.observation and a.margin > 10
    bad = lay.solved.gear_quarter.copy()
    bad[0] = (bad[0] + 1) % 4
    d = decode_exact(type(lay.solved)(lay.solved.cells, lay.solved.gear_colour, bad), lay)
    assert not d.legal and {p.code for p in d.problems} == {"gear-sum"}


# ------------------------------------------------------------------------------------------ Tangram Cube Extreme

def test_tangram_decode_and_face_search():
    from scanner.tangram.decode import decode_exact
    from scanner.tangram.layout import load_layout
    from scanner.tangram.vision import TangramVision

    lay = load_layout()
    v = TangramVision(device="cpu")
    for seed in range(3):
        rng = np.random.default_rng(100 + seed)
        o = lay.random_state(rng, 120)
        obs = lay.observe(o)
        d = decode_exact(obs, lay)
        assert d.legal and np.array_equal(d.orient, o)
        order = [int(f) for f in rng.permutation(6)]
        readings = [soft(obs[v.geom.position_of[f]], N_CLASSES, rng, sure=0.95, wrong=0.02, hidden=0.05) for f in order]
        a = v.other_colours(readings, v._find(readings, lay.colour_layouts[:1]))
        assert a.decode.legal and np.array_equal(a.decode.orient, o) and list(a.faces) == order and a.colours.is_default
    bad = lay.observe(lay.solved_orient)
    bad[0] = (bad[0] + 1) % 6
    assert not decode_exact(bad, lay).legal


# ------------------------------------------------------------------------------------------ Curvy Copter Plus

def test_curvy_decode_and_face_search():
    from scanner.curvy.decode import decode_exact, decode_logp, exact_logp
    from scanner.curvy.layout import CORNER, load_layout
    from scanner.curvy.vision import CurvyVision

    lay = load_layout()
    for s in [np.array(s) for k in ("cube", "jumbled", "near") for s in CURVY[k]]:
        obs = lay.observe(s)
        d = decode_logp(exact_logp(obs, lay), lay)
        assert lay.check_state(s) == [] and d.legal and np.array_equal(d.observation, obs)
    s = np.array(CURVY["cube"][0])
    c = int(np.nonzero(lay.piece_kind == CORNER)[0][0])
    s[c] = next(y for y in lay.placement_poses[int(lay.pose_placement[s[c]])] if y != s[c])
    d = decode_exact(lay.observe(s), lay)
    assert not d.legal and any(p.code == "twist" for p in d.problems)
    v = CurvyVision(device="cpu")
    rng = np.random.default_rng(3)
    for s in (np.array(CURVY["cube"][1]), np.array(CURVY["jumbled"][2])):
        obs = lay.observe(s)
        faces, turns = rng.permutation(6), rng.integers(0, 4, 6)
        readings = []
        for f, t in zip(faces, turns):
            p = np.full((v.geom.n, 8), 0.02 / 7)
            p[np.arange(v.geom.n), obs[v.geom.position_of[f, t]]] = 0.98
            readings.append(p)
        ans = v.find(readings)
        assert np.array_equal(ans.decode.observation, obs)
        assert ans.faces == tuple(map(int, faces)) and ans.turns == tuple(map(int, turns))


# ------------------------------------------------------------------------------------------ the API

def test_api(client):
    from scanner.maltese.layout import load_layout as maltese
    from scanner.tangram.layout import load_layout as tangram

    h = client.get("/api/health").json()
    assert set(h["puzzles"]) == {"maltese-gear-cube", "tangram-cube-extreme", "curvy-copter-plus"}
    solved = maltese().solved.to_json()
    r = client.post("/api/maltese-gear-cube/decode", json=solved).json()
    assert r["legal"] and r["state144"]
    assert client.post("/api/maltese-gear-cube/from-array", json={"state144": r["state144"]}).json()["legal"]
    assert client.post("/api/maltese-gear-cube/decode", json={**solved, "cells": [9] * 96}).status_code == 422
    m = client.post("/api/tangram-cube-extreme/from-moves", json={"moves": "U2 F D' R"}).json()
    assert client.post("/api/tangram-cube-extreme/decode", json={"observation": m["observation"]}).json()["legal"]
    assert client.post("/api/tangram-cube-extreme/from-moves", json={"moves": "X"}).status_code == 422
    assert m["observation"] != tangram().solved.tolist()
    c = client.post("/api/curvy-copter-plus/from-poses", json={"poses": CURVY["jumbled"][0]}).json()
    assert not c["cubeShape"] and c["outOfShape"] > 0
    assert client.post("/api/curvy-copter-plus/decode", json={"observation": c["observation"]}).json()["observation"] == c["observation"]
    assert client.post("/api/curvy-copter-plus/from-poses", json={"poses": [0] * 68}).status_code == 422


@pytest.mark.solver
@pytest.mark.parametrize("pid", ["maltese-gear-cube", "tangram-cube-extreme", "curvy-copter-plus"])
def test_solvers(client, pid):
    """Solve a scramble; the server has replayed it already, and it is replayed here on the model too."""
    from scanner.maltese.layout import load_layout as maltese
    from scanner.tangram.layout import load_layout as tangram

    p = client.app.state.puzzles[pid]
    if p.solver.load().state == "missing":
        pytest.skip(p.solver.status.detail)
    B = f"/api/{pid}"
    if pid == "maltese-gear-cube":
        lay = maltese()
        state = client.post(f"{B}/decode", json=lay.random_state(np.random.default_rng(1), 60).to_json()).json()["state144"]
        s = client.post(f"{B}/solve", json={"state144": state}).json()
        assert s["verified"] and s["quarterTurns"] > 20 and s["engineMoves"]
    elif pid == "tangram-cube-extreme":
        lay = tangram()
        o = lay.random_state(np.random.default_rng(11), 200)
        s = client.post(f"{B}/solve", json={"orient": o.tolist()}).json()
        assert np.array_equal(lay.apply(o, s["word"]), lay.solved_orient)
    else:
        for poses in (CURVY["jumbled"][1], CURVY["cube"][2]):
            assert client.post(f"{B}/check", json={"poses": poses}).json()["legal"]
            s = client.post(f"{B}/solve", json={"poses": poses}).json()
            assert s["moves"] and all(m["token"][:2] == m["edge"] for m in s["moves"])
