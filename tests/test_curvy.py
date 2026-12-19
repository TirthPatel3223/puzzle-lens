"""The Curvy Copter Plus: layout, decoder, face search and API (no trained networks needed; the solver tests are
marked ``solver``)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from scanner.puzzles.curvy.decode import decode_exact, decode_logp, exact_logp, program
from scanner.puzzles.curvy.layout import CORNER, EMPTY, load_layout
from scanner.puzzles.curvy.vision.geometry import face_geometry, keypoint_turn, picture_order
from scanner.server import create_app

BASE = "/api/curvy-copter-plus"
STATES = json.loads((Path(__file__).parent / "fixtures" / "curvy_states.json").read_text(encoding="utf-8"))


def _all_states() -> list[np.ndarray]:
    return [np.array(s) for k in ("cube", "jumbled", "near") for s in STATES[k]]


@pytest.fixture(scope="module")
def lay():
    return load_layout()


def test_layout(lay):
    assert (lay.n_positions, lay.n_poses, lay.n_placements, lay.n_pieces) == (696, 696, 500, 68)
    assert np.array_equal(lay.observe(lay.home_poses), lay.solved)
    assert lay.on_cube.sum() == 96 and all((lay.solved == c).sum() == 16 for c in range(6))
    for s in _all_states():
        assert lay.check_state(s) == []
        assert (lay.observe(s) != EMPTY).sum() == 96
    assert all(lay.is_cube_shape(np.array(s)) for s in STATES["cube"])
    assert not any(lay.is_cube_shape(np.array(s)) for s in STATES["jumbled"])


def test_every_face_and_turn_shows_the_same_160_positions(lay):
    g = face_geometry(lay)
    assert g.n == 160 and g.flat.sum() == 16
    seen = np.bincount(g.position_of[:, 0].ravel(), minlength=lay.n_positions)
    assert seen.min() >= 1 and seen.max() <= 2          # every position is read in one or two photos
    for f in range(6):
        for t in range(4):
            assert len(set(g.position_of[f, t].tolist())) == 160


def test_picture_order_and_turns():
    face_order = np.array([[50, 10], [90, 50], [50, 90], [10, 50]], dtype=float)   # top right bottom left, upright
    for k in range(4):
        rolled = np.roll(face_order, -k, axis=0)
        assert np.allclose(picture_order(rolled), face_order)
        po, t = keypoint_turn(rolled)
        assert np.allclose(po, face_order) and t == (4 - k) % 4


def test_decoder_recovers_true_states(lay):
    for s in _all_states():
        obs = lay.observe(s)
        d = decode_logp(exact_logp(obs, lay), lay)
        assert np.array_equal(d.observation, obs) and d.legal
        assert d.cube_shape == lay.is_cube_shape(s)


def test_a_twisted_corner_is_repaired_or_reported(lay):
    prog = program(lay)
    s = np.array(STATES["cube"][0])
    c = int(np.nonzero(lay.piece_kind == CORNER)[0][0])
    s[c] = next(y for y in lay.placement_poses[int(lay.pose_placement[s[c]])] if y != s[c])
    assert not prog.twist_ok(s)
    d = decode_exact(lay.observe(s), lay)
    assert not d.legal and any(p.code == "twist" for p in d.problems)


def test_decode_exact_explains(lay):
    bad = lay.solved.copy()
    p = int(np.nonzero(bad != EMPTY)[0][0])
    bad[p] = (bad[p] + 1) % 6
    d = decode_exact(bad, lay)
    assert not d.legal and {q.code for q in d.problems} >= {"colour-count"}


def test_face_search_with_perfect_readings(lay):
    """Six photos' readings made from the truth, shuffled and each turned: the faces, turns and state come back."""
    from scanner.puzzles.curvy.vision.pipeline import CurvyVision

    v = CurvyVision(device="cpu")
    g = v.geom
    rng = np.random.default_rng(3)
    for s in (np.array(STATES["cube"][1]), np.array(STATES["jumbled"][2])):
        obs = lay.observe(s)
        faces = rng.permutation(6)
        turns = rng.integers(0, 4, 6)
        readings = []
        for f, t in zip(faces, turns):
            lab = obs[g.position_of[f, t]]
            p = np.full((g.n, 8), 0.02 / 7)
            p[np.arange(g.n), lab] = 0.98
            readings.append(p)
        ans = v.find(readings)
        assert np.array_equal(ans.decode.observation, obs)
        assert ans.faces == tuple(int(f) for f in faces) and ans.turns == tuple(int(t) for t in turns)


# ------------------------------------------------------------------------------------------------ API

@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_listed_and_healthy(client):
    ids = [p["id"] for p in client.get("/api/puzzles").json()["puzzles"]]
    assert "curvy-copter-plus" in ids
    h = client.get(f"{BASE}/health").json()
    assert h["ok"] and h["puzzle"] == "curvy-copter-plus"


def test_decode_and_from_poses(client, lay):
    r = client.post(f"{BASE}/decode", json={"observation": lay.solved.tolist()}).json()
    assert r["legal"] and r["poses"] == lay.home_poses.tolist() and r["cubeShape"]
    s = STATES["jumbled"][0]
    m = client.post(f"{BASE}/from-poses", json={"poses": s}).json()
    assert not m["cubeShape"] and m["outOfShape"] > 0
    r = client.post(f"{BASE}/decode", json={"observation": m["observation"]}).json()
    assert r["observation"] == m["observation"] and not r["cubeShape"]


def test_bad_input_is_refused(client, lay):
    assert client.post(f"{BASE}/decode", json={"observation": [9] * 696}).status_code == 422
    assert client.post(f"{BASE}/from-poses", json={"poses": [0] * 68}).status_code == 422


def test_solve_says_plainly_when_the_solver_is_missing(tmp_path, lay):
    from scanner.puzzles.curvy.api import CurvyService
    from scanner.puzzles.curvy.solver import CurvySolverService

    service = CurvyService(solver=CurvySolverService(data_dir=tmp_path))
    c = TestClient(create_app(services={"curvy-copter-plus": service}))
    r = c.post(f"{BASE}/solve", json={"poses": STATES["jumbled"][0]})
    assert r.status_code == 503 and "import_ladder" in r.json()["detail"]


@pytest.mark.solver
def test_solver_round_trip(lay):
    """Solve a jumbled and a cube-shaped state; check reachability, and refuse a twisted corner."""
    from scanner.puzzles.curvy.solver import CurvySolverService

    s = CurvySolverService()
    try:
        assert s.load().state == "ready", s.status.detail
        for poses in (STATES["jumbled"][1], STATES["cube"][2]):
            c = s.check(poses)
            assert c.legal
            sol = s.solve(poses)
            assert sol.moves and all(m["token"][:2] == m["edge"] for m in sol.moves)
        bad = np.array(STATES["cube"][0])
        corner = int(np.nonzero(lay.piece_kind == CORNER)[0][0])
        bad[corner] = next(y for y in lay.placement_poses[int(lay.pose_placement[bad[corner]])] if y != bad[corner])
        assert not s.check(bad).legal
    finally:
        s.close()


def _twisted(lay, base, steps):
    """``base`` with the triangle in each given home triangle slot twisted by its step (1 or 2)."""
    by_slot = {}
    for x, pl in lay.twisted_triangles.items():
        by_slot.setdefault(pl, {})[int(lay.twist_step[x])] = x
    st = np.array(base).copy()
    pl = lay.pose_placement[st]
    for slot, step in steps:
        st[int(np.nonzero(pl == slot)[0][0])] = by_slot[slot][step]
    return st


def test_twisted_triangles_follow_the_twist_rule(lay):
    """48 twisted poses, 2 per small triangle slot; a twisted triangle counts like a corner twist (measured with the
    solver's shape walk: one twisted triangle alone is unreachable, balanced by a corner or by two more it is not)."""
    assert len(lay.twisted_triangles) == 48 and len(set(lay.twisted_triangles.values())) == 24
    slots = sorted(set(lay.twisted_triangles.values()))
    base = np.array(STATES["cube"][2])
    one = _twisted(lay, base, [(slots[0], 1)])
    assert lay.is_near_cube(one) and not lay.is_cube_shape(one) and not lay.twists_add_up(one)
    three = _twisted(lay, base, [(slots[0], 1), (slots[5], 1), (slots[9], 1)])
    pair = _twisted(lay, base, [(slots[0], 1), (slots[7], 2)])
    for st in (three, pair):
        assert lay.check_state(st) == [] and lay.twists_add_up(st)
        d = decode_exact(lay.observe(st), lay)
        assert d.legal and d.checked == "twists" and np.array_equal(d.observation, lay.observe(st))
    d = decode_exact(lay.observe(one), lay)
    assert not d.legal and any(p.code == "twist" for p in d.problems)
