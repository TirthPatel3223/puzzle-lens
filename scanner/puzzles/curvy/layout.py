"""The Curvy Copter Plus as the Python side knows it.

Nothing here is geometry or move logic of its own: it is all read from ``shared/curvy/layout.json``, which
the browser side generates from the 3D engine and the solver's pose table (``web/src/curvy/layout.ts``; see
there for poses, placements, positions, conflicts and faces).

A **state** is one pose per piece (68 numbers, indices into the 696 poses): exactly the solver's state.
An **observation** is one value per position (696): the colour of the sticker there (0-5) or EMPTY (6).
Colours are the cube faces U D F B R L: white, yellow, green, blue, red, orange.
"""
from __future__ import annotations

import json
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from scanner.paths import SHARED

N_COLOURS = 6
EMPTY = 6
KINDS = ("edge", "corner", "petal", "triangle")
EDGE, CORNER, PETAL, TRIANGLE = range(4)


class CurvyLayout:
    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.facts_signature: str = raw["factsSignature"]
        self.colour_names: list[str] = [c["name"] for c in raw["colours"]]
        self.colour_hex: list[str] = [c["hex"] for c in raw["colours"]]
        self.kind_names: list[str] = [k["name"] for k in raw["kinds"]]
        pieces = raw["pieces"]
        self.n_pieces = len(pieces)
        self.piece_kind = np.array([p["kind"] for p in pieces], dtype=np.int64)
        self.piece_slot: list[str] = [p["slot"] for p in pieces]
        self.piece_colours: list[tuple[int, ...]] = [tuple(p["colours"]) for p in pieces]
        self.home_poses = np.array([p["homePose"] for p in pieces], dtype=np.int64)
        poses = raw["poses"]
        self.n_poses = len(poses)
        self.pose_kind = np.array([p["kind"] for p in poses], dtype=np.int64)
        self.pose_placement = np.array([p["placement"] for p in poses], dtype=np.int64)
        self.pose_twist = np.array([p["twist"] for p in poses], dtype=np.int64)
        self.pose_rotation = np.array([p["rotation"] for p in poses], dtype=np.float64).reshape(-1, 3, 3) / raw["denominator"]
        k = max(len(p["positions"]) for p in poses)
        #: (n_poses, 3) the position of each sticker of a pose, -1 past the kind's stickers
        self.pose_positions = np.full((self.n_poses, k), -1, dtype=np.int64)
        for x, p in enumerate(poses):
            self.pose_positions[x, : len(p["positions"])] = p["positions"]
        pl = raw["placements"]
        self.n_placements = len(pl)
        self.placement_kind = np.array([p["kind"] for p in pl], dtype=np.int64)
        self.placement_poses: list[list[int]] = [list(p["poses"]) for p in pl]
        self.conflicts: list[list[int]] = [list(p["conflicts"]) for p in pl]
        pos = raw["positions"]
        self.n_positions = len(pos)
        self.centre = np.array([p["centre"] for p in pos], dtype=np.float64)
        self.normal = np.array([p["normal"] for p in pos], dtype=np.float64)
        self.polygons = [np.array(p["polygon"], dtype=np.float64) for p in pos]
        self.position_kind = np.array([p["kind"] for p in pos], dtype=np.int64)
        self.on_cube = np.array([p["onCube"] for p in pos], dtype=bool)
        self.solved = np.array(raw["solved"], dtype=np.int64)
        self.face_names: list[str] = [f["face"] for f in raw["faces"]]
        self.face_rows = np.array([[f["right"], f["up"], f["normal"]] for f in raw["faces"]], dtype=np.float64)   # (6, 3, 3)
        self.face_keypoints = np.array([f["keypoints"] for f in raw["faces"]], dtype=np.float64)                  # (6, 4, 3)
        self.face_min_cos = float(raw["faceMinCos"])

    # -- states and observations ------------------------------------------------------------------
    @cached_property
    def piece_colour_table(self) -> np.ndarray:
        """(n_pieces, 3) the colour of each sticker of a piece, -1 past its stickers."""
        out = np.full((self.n_pieces, self.pose_positions.shape[1]), -1, dtype=np.int64)
        for i, c in enumerate(self.piece_colours):
            out[i, : len(c)] = c
        return out

    def observe(self, poses: Sequence[int]) -> np.ndarray:
        """What a state shows: per position, a colour or EMPTY."""
        return self.observe_many(np.asarray(poses)[None])[0]

    def observe_many(self, poses: np.ndarray) -> np.ndarray:
        """(B, n_pieces) poses -> (B, n_positions) observations."""
        poses = np.asarray(poses, dtype=np.int64)
        b = poses.shape[0]
        pos = self.pose_positions[poses]                                    # (B, N, 3)
        col = np.broadcast_to(self.piece_colour_table[None], pos.shape)
        out = np.full((b, self.n_positions), EMPTY, dtype=np.int64)
        bi, ni, si = np.nonzero(pos >= 0)
        out[bi, pos[bi, ni, si]] = col[bi, ni, si]
        return out

    def check_state(self, poses: Sequence[int]) -> list[str]:
        """What is physically wrong with a state (wrong kinds, two pieces in one place, overlapping pieces)."""
        poses = np.asarray(poses, dtype=np.int64)
        out = []
        if poses.shape != (self.n_pieces,):
            return [f"a state is {self.n_pieces} poses"]
        if poses.min() < 0 or poses.max() >= self.n_poses:
            return ["a pose is out of range"]
        bad = np.nonzero(self.pose_kind[poses] != self.piece_kind)[0]
        if len(bad):
            out.append(f"{len(bad)} pieces are in poses of another kind of piece")
        pl = self.pose_placement[poses]
        if len(set(pl.tolist())) != len(pl):
            out.append("two pieces are in the same place")
        occupied = set(pl.tolist())
        if any(c in occupied for p in occupied for c in self.conflicts[p]):
            out.append("two pieces overlap")
        return out

    @cached_property
    def home_placements(self) -> frozenset[int]:
        return frozenset(self.pose_placement[self.home_poses].tolist())

    def is_cube_shape(self, poses: Sequence[int]) -> bool:
        return all(int(p) in self.home_placements for p in self.pose_placement[np.asarray(poses)])

    def pieces_out_of_shape(self, poses: Sequence[int]) -> int:
        return int(sum(int(p) not in self.home_placements for p in self.pose_placement[np.asarray(poses)]))

    def piece_name(self, piece: int) -> str:
        """"the white-green-red corner", "a green petal"."""
        kind = self.kind_names[int(self.piece_kind[piece])]
        cols = "-".join(self.colour_names[c] for c in self.piece_colours[piece])
        return f"the {cols} {kind}" if kind in ("edge", "corner") else f"a {cols} {'small triangle' if kind == 'triangle' else kind}"

    # -- colour layouts (scanner.core.colours) ------------------------------------------------------
    @cached_property
    def colour_normals(self) -> np.ndarray:
        """(6, 3): the direction of the face each colour covers when solved."""
        out = np.zeros((N_COLOURS, 3))
        for c in range(N_COLOURS):
            n = self.normal[(self.solved == c) & self.on_cube].mean(0)
            out[c] = np.round(n / np.linalg.norm(n))
        return out

    @cached_property
    def cube_rotations(self) -> list[np.ndarray]:
        """The 24 rotations of the cube (every one is a symmetry of the cuts)."""
        out = []
        for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0)):
            for signs in np.ndindex(2, 2, 2):
                m = np.zeros((3, 3))
                for r, c in enumerate(perm):
                    m[r, c] = 1 - 2 * signs[r]
                if np.linalg.det(m) > 0:
                    out.append(m)
        return out

    @cached_property
    def twisted_triangles(self) -> dict[int, int]:
        """The 48 poses of a small triangle twisted (120° either way) in a small triangle's home slot, and that slot's
        home placement. Twisted, a triangle tilts 27° out of the face and stands about 4 mm proud, its sticker's centre
        1.6 mm from the flat one's: the closest look-alikes on the puzzle."""
        home = {int(self.pose_positions[x, 0]): int(self.pose_placement[x]) for x in self.home_poses if self.pose_kind[x] == TRIANGLE}
        hp = np.array(sorted(home))
        out = {}
        for x in np.nonzero(self.pose_kind == TRIANGLE)[0]:
            p = int(self.pose_positions[x, 0])
            if self.on_cube[p]:
                continue
            d = np.linalg.norm(self.centre[hp] - self.centre[p], axis=1)
            k = int(np.argmin(d))
            if d[k] < 0.15 and self.normal[p] @ self.normal[hp[k]] > np.cos(np.radians(35)):
                out[int(x)] = home[int(hp[k])]
        return out

    @cached_property
    def twist_step(self) -> np.ndarray:
        """(n_poses,) per pose its twist in 120° steps (mod 3) for the twist rule: a corner's twist index (one step per
        +120° about its outward axis), a twisted triangle's turn from flat (+1 or -1 = 2), 0 for everything else."""
        out = np.zeros(self.n_poses, dtype=np.int64)
        corners = self.pose_kind == CORNER
        out[corners] = self.pose_twist[corners]
        axis = np.array([1.0, 1.0, 5.0]) / np.sqrt(27.0)          # a triangle's 3-fold axis in its kind's frame
        for x, pl in self.twisted_triangles.items():
            hx = next(h for h in self.home_poses if self.pose_placement[h] == pl)
            r = self.pose_rotation[x] @ self.pose_rotation[hx].T
            a = self.pose_rotation[hx] @ axis
            ang = np.degrees(np.arctan2(a @ np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]), np.trace(r) - 1))
            out[x] = int(round(ang / 120.0)) % 3
        return out

    @cached_property
    def home_twist(self) -> int:
        return int(self.twist_step[self.home_poses].sum() % 3)

    def is_near_cube(self, poses: Sequence[int]) -> bool:
        """Cube-shaped but for small triangles twisted in their own slots (each tilted 27° and 4 mm proud)."""
        tw = self.twisted_triangles
        return all(int(pl) in self.home_placements or int(x) in tw for x, pl in zip(np.asarray(poses), self.pose_placement[np.asarray(poses)]))

    def twists_add_up(self, poses: Sequence[int]) -> bool:
        """The twist rule of cube-shaped and near-cube states: the corners' twists and the twisted triangles' turns
        add up to the solved puzzle's, mod 3 (the solver's shape walk confirms it; a triangle is an inner corner)."""
        return int(self.twist_step[np.asarray(poses)].sum() % 3) == self.home_twist

    @cached_property
    def triangle_twist_positions(self) -> np.ndarray:
        """Positions of the small triangles' home slots and of their twisted poses (where flat or twisted is read)."""
        flat = [int(self.pose_positions[x, 0]) for x in self.home_poses if self.pose_kind[x] == TRIANGLE]
        tw = [int(self.pose_positions[x, 0]) for x in self.twisted_triangles]
        return np.array(sorted(set(flat + tw)), dtype=np.int64)

    @cached_property
    def rotation_perms(self) -> np.ndarray:
        """(24, n_positions): position ``perm[g, p]`` is where the whole puzzle turned by cube rotation g takes
        position p (the rotations in ``cube_rotations`` order)."""
        key = {tuple(np.round(np.r_[c * 50, n * 1000]).astype(int)): i for i, (c, n) in enumerate(zip(self.centre, self.normal))}
        out = np.zeros((24, self.n_positions), dtype=np.int64)
        for g, m in enumerate(self.cube_rotations):
            for i, (c, n) in enumerate(zip(self.centre @ m.T, self.normal @ m.T)):
                out[g, i] = key[tuple(np.round(np.r_[c * 50, n * 1000]).astype(int))]
        return out

    def same_up_to_rotation(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Do two observations show the same puzzle, perhaps held another way (a whole-puzzle turn)?"""
        a, b = np.asarray(a), np.asarray(b)
        for perm in self.rotation_perms:
            turned = np.empty_like(a)
            turned[perm] = a
            if np.array_equal(turned, b):
                return True
        return False

    @cached_property
    def colour_actions(self) -> list[tuple[int, ...]]:
        """How each whole-puzzle rotation relabels the colours."""
        from scanner.core.colours import colour_action

        return [colour_action(g, self.colour_normals) for g in self.cube_rotations]

    @cached_property
    def colour_layouts(self) -> list:
        """One ``ColourLayout`` per class a scan can tell apart, the model's own first."""
        from scanner.core.colours import layout_classes

        return layout_classes(self.colour_actions, self.colour_normals)


@lru_cache(maxsize=1)
def load_layout(shared: Path | None = None) -> CurvyLayout:
    return CurvyLayout(json.loads(((shared or SHARED) / "curvy" / "layout.json").read_text(encoding="utf-8")))
