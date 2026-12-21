"""Where things are in a face-on photo of the Megaminx, and how one is cut into crops.

**What fixes the camera.** The photographed face's five corners (the dodecahedron's vertices round it): five
points in the face's plane. The locator finds them and the camera's pose follows (IPPE on all five).

**Face frame.** x right, y up as the face is seen from outside, z out of the face; the face plane is z = 0, its
centre the origin, in model units (inradius 1, so the corners are 0.764 from the centre). Keypoint t is at angle
90° - 72°·t: top first, then clockwise. The pentagon looks the same every fifth of a turn, so the locator only
finds the five points and they are put in *picture order* (the highest first, then clockwise). A photo held some
other way up is read in a frame turned by whole fifths, which ``position_of[face, turn]`` accounts for: which face
each photo shows, and which way up, is worked out from its stickers (pipeline.py).

**Face positions.** The rotations of the solid carry the 132 positions onto themselves, so every face, each of its
five ways up, shows the same 66 positions in its frame: its own 11 stickers (flat) and the 55 of its five
neighbours (at 63.4°). ``FaceGeometry`` lists them and, per face and turn, which of the puzzle's positions each is.

**Crops.** Each position is cut out as a square in its own sticker's plane (the camera's pose projects it), so a
sticker on a neighbouring face looks like a flat one, only blurrier.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from ..layout import MegaminxLayout, load_layout

#: Distance of a face's corners from its centre (inradius 1: edge 0.8981 / (2 sin 36°)).
CIRCUMRADIUS = 0.76393
#: The face's corners in its own frame (z = 0 is the face plane): top, then clockwise.
FACE_KEYPOINTS = np.array([[CIRCUMRADIUS * np.cos(np.radians(90 - 72 * t)), CIRCUMRADIUS * np.sin(np.radians(90 - 72 * t)), 0.0] for t in range(5)])
#: Side of every position crop, pixels.
CROP = 64
#: Side of the context picture (the whole face and some of its neighbours, small), pixels, and how much of the face plane it shows.
CONTEXT = 128
CONTEXT_HALF = 1.35
ASSUMED_FOV_DEG = 60.0
N_CLASSES = 13                  # colours 0-11, 12 hidden (a sticker is there but something is in front)
HIDDEN = 12


@dataclass(frozen=True)
class FaceGeometry:
    centre: np.ndarray        # (n, 3) face frame
    normal: np.ndarray        # (n, 3)
    u: np.ndarray             # (n, 3) crop's right, in the sticker plane
    w: np.ndarray             # (n, 3) crop's up
    half: np.ndarray          # (n,)   crop half-width, model units
    flat: np.ndarray          # (n,)   on the photographed face itself
    kind: np.ndarray          # (n,)   centre, edge or corner sticker
    #: (12, 5, n) puzzle position of face position j in the photo of face f read turned t fifths (its picture-order
    #: keypoints start at the face's corner t).
    position_of: np.ndarray

    @property
    def n(self) -> int:
        return len(self.centre)


def _key(c: np.ndarray, n: np.ndarray) -> tuple:
    return tuple(np.round(np.r_[c * 200, n * 1000]).astype(int).tolist())


def frame_rows(layout: MegaminxLayout, face: int, turn: int) -> np.ndarray:
    """(3, 3) rows right, up, normal of face ``face``'s frame turned so that its corner ``turn`` is at the top."""
    n = layout.face_normal[face]
    up = layout.face_vertices[face, turn] - n
    up = up / np.linalg.norm(up)
    return np.array([np.cross(up, n), up, n])


@lru_cache(maxsize=2)
def _face_geometry(layout_id: int) -> FaceGeometry:
    lay = _LAYOUTS[layout_id]

    def frame(f: int, t: int):
        sel = np.nonzero(lay.normal @ lay.face_normal[f] >= lay.face_min_cos)[0]
        r = frame_rows(lay, f, t)
        return sel, (lay.centre[sel] - lay.face_normal[f]) @ r.T, lay.normal[sel] @ r.T

    sel0, c0, n0 = frame(0, 0)
    # A fixed order: the face's own stickers first, then the neighbours', top to bottom, left to right.
    order = sorted(range(len(sel0)), key=lambda j: (n0[j, 2] < 0.999, -round(c0[j, 1], 3), round(c0[j, 0], 3)))
    sel0, centre, normal = sel0[order], c0[order], n0[order]
    keys = [_key(centre[j], normal[j]) for j in range(len(sel0))]
    position_of = np.zeros((12, 5, len(sel0)), dtype=np.int64)
    for f in range(12):
        for t in range(5):
            sel, c, nn = frame(f, t)
            where = {_key(c[j], nn[j]): int(sel[j]) for j in range(len(sel))}
            if len(where) != len(keys) or any(k not in where for k in keys):
                raise RuntimeError(f"face {lay.face_names[f]} turned {t} does not show the same positions as face U")
            position_of[f, t] = [where[k] for k in keys]
    u = np.empty_like(centre)
    w = np.empty_like(centre)
    half = np.empty(len(sel0))
    r0 = frame_rows(lay, 0, 0)
    for j, p in enumerate(sel0):
        nj = normal[j]
        # The crop's up: the picture's up projected into the sticker's plane (for a neighbour: towards or away from the face).
        y = np.array([0.0, 1.0, 0.0]) - nj * nj[1]
        if np.linalg.norm(y) < 1e-6:
            y = np.array([1.0, 0.0, 0.0]) - nj * nj[0]
        w[j] = y / np.linalg.norm(y)
        u[j] = np.cross(w[j], nj)
        poly = (lay.polygons[p] - lay.face_normal[0]) @ r0.T
        reach = np.linalg.norm(poly - poly.mean(0), axis=1).max()
        half[j] = float(np.clip(0.9 * reach + 0.03, 0.08, 0.3))
    flat = normal[:, 2] > 0.999
    return FaceGeometry(centre, normal, u, w, half, flat, lay.position_kind[sel0], position_of)


_LAYOUTS: dict[int, MegaminxLayout] = {}


def face_geometry(layout: MegaminxLayout | None = None) -> FaceGeometry:
    layout = layout or load_layout()
    _LAYOUTS[id(layout)] = layout
    return _face_geometry(id(layout))


# ---------------------------------------------------------------------------------------- keypoints

def picture_order(points: np.ndarray) -> np.ndarray:
    """Five keypoints in picture order: the one nearest straight up from their centre first, then clockwise."""
    p = np.asarray(points, dtype=np.float64)
    c = p.mean(0)
    ang = np.arctan2(p[:, 0] - c[0], -(p[:, 1] - c[1]))       # 0 = straight up, clockwise positive (y down)
    order = np.argsort(np.mod(ang + np.pi / 5, 2 * np.pi))     # starting from the one within 36° of up
    return p[order]


def keypoint_turn(face_order: np.ndarray) -> tuple[np.ndarray, int]:
    """Keypoints in the face's order (corner 0 first) -> picture order and the face corner it starts at."""
    q = np.asarray(face_order, dtype=np.float64)
    po = picture_order(q)
    t = int(np.argmin(np.linalg.norm(q - po[0], axis=1)))
    return np.roll(q, -t, axis=0), t


def quad_side(points: np.ndarray) -> float:
    """Mean distance between neighbouring keypoints, pixels (the face's edge)."""
    q = np.asarray(points, dtype=np.float64)
    return float(np.mean(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)))


# ---------------------------------------------------------------------------------------- the camera

def camera_matrix(width: int, height: int, fov_deg: float = ASSUMED_FOV_DEG) -> np.ndarray:
    f = (max(width, height) / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 3x3 homography taking points src (n, 2) to dst (n, 2), n >= 4, in the least-squares sense (h33 = 1),
    exactly as the browser computes it (web/src/local/cv.ts)."""
    A, b = [], []
    for (x, y), (u, v) in zip(np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)):
        A.append([x, y, 1, 0, 0, 0, -x * u, -y * u])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -x * v, -y * v])
        b.append(v)
    A, b = np.array(A), np.array(b)
    h = np.linalg.solve(A.T @ A, A.T @ b)
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


@dataclass(frozen=True)
class Pose:
    K: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray

    def project(self, points: np.ndarray) -> np.ndarray:
        pts, _ = cv2.projectPoints(np.asarray(points, dtype=np.float64).reshape(-1, 3), self.rvec, self.tvec, self.K, None)
        return pts.reshape(-1, 2)


def face_pose(keypoints: np.ndarray, width: int, height: int, fov_deg: float = ASSUMED_FOV_DEG) -> Pose:
    """The camera's pose from the face's five corners (pixels, in the frame's order): IPPE, the solution with the face
    in front of the camera and facing it; failing that a face-on guess, so a bad photo reads badly instead of
    stopping a scan."""
    K = camera_matrix(width, height, fov_deg)
    pts = np.asarray(keypoints, dtype=np.float64).reshape(5, 1, 2)
    best = None
    try:
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(FACE_KEYPOINTS, pts, K, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        ok, rvecs, tvecs, errs = False, (), (), None
    if ok and len(rvecs):
        for rv, tv, e in zip(rvecs, tvecs, np.ravel(errs) if errs is not None else [0.0] * len(rvecs)):
            R, _ = cv2.Rodrigues(rv)
            facing = (R @ np.array([0.0, 0.0, 1.0])) @ (-(tv.ravel())) > 0
            if not (facing and tv.ravel()[2] > 0):
                continue
            if best is None or float(e) < best[0]:
                best = (float(e), rv, tv)
    if best is None:
        q = pts.reshape(5, 2)
        c = q.mean(0)
        side = max(1.0, quad_side(q))
        z = K[0, 0] * (2 * CIRCUMRADIUS * np.sin(np.pi / 5)) / side
        up = q[0] - c
        roll = np.arctan2(up[0], -up[1]) if np.linalg.norm(up) > 1e-6 else 0.0
        R = np.array([[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
        rv, _ = cv2.Rodrigues(R)
        t = np.array([(c[0] - K[0, 2]) * z / K[0, 0], (c[1] - K[1, 2]) * z / K[1, 1], z])
        best = (0.0, rv, t)
    return Pose(K, np.asarray(best[1], dtype=np.float64).ravel(), np.asarray(best[2], dtype=np.float64).ravel())


# ------------------------------------------------------------------------------------------- crops

def _square(centre: np.ndarray, u: np.ndarray, w: np.ndarray, half: float) -> np.ndarray:
    return np.array([centre - half * u + half * w, centre + half * u + half * w, centre + half * u - half * w, centre - half * u - half * w])


def _pixel_square(size: int) -> np.ndarray:
    a, b = -0.5, size - 0.5
    return np.array([[a, a], [b, a], [b, b], [a, b]], dtype=np.float32)


def cut_crops(image: np.ndarray, keypoints: np.ndarray, geom: FaceGeometry, which: np.ndarray | None = None, size: int = CROP,
              context: int = CONTEXT, pose: Pose | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The crops (k, size, size, 3) of the face positions ``which`` (default all) and the context picture."""
    h, w = image.shape[:2]
    pose = pose or face_pose(keypoints, w, h)
    which = np.arange(geom.n) if which is None else np.asarray(which)
    dst = _pixel_square(size)
    corners = np.stack([_square(geom.centre[j], geom.u[j], geom.w[j], geom.half[j]) for j in which])
    src = pose.project(corners.reshape(-1, 3)).reshape(len(which), 4, 2).astype(np.float32)
    crops = np.empty((len(which), size, size, 3), dtype=image.dtype)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for k in range(len(which)):
        H = cv2.getPerspectiveTransform(dst, src[k])
        crops[k] = cv2.warpPerspective(image, H, (size, size), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    return crops, rectify(image, keypoints, context, CONTEXT_HALF)


def plane_homography(keypoints: np.ndarray, size: int, half: float) -> np.ndarray:
    """3x3 map from the pixels of a ``size`` square showing [-half, half]² of the face plane to the photo."""
    to_photo = homography(FACE_KEYPOINTS[:, :2], np.asarray(keypoints, dtype=np.float64))
    m = np.array([[2 * half / size, 0.0, -half + half / size], [0.0, -2 * half / size, half - half / size], [0.0, 0.0, 1.0]])
    return to_photo @ m


def rectify(image: np.ndarray, keypoints: np.ndarray, size: int = 448, half: float = 1.25) -> np.ndarray:
    """The face plane flattened, ``half`` model units from the centre to each border, in the keypoints' frame."""
    return cv2.warpPerspective(image, plane_homography(keypoints, size, half), (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
