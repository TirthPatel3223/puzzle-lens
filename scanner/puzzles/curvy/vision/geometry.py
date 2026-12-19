"""Where things are in a face-on photo of the Curvy Copter Plus, and how one is cut into crops.

**What fixes the camera.** A jumble can carry any corner, petal or triangle anywhere, so no sticker stays put.
The edge pieces do: each only ever spins about its own axis, so the midpoint of every cube edge (a point on
its edge piece's ridge, on that axis) never moves, whatever shape the puzzle is in. A face's four edge
midpoints are four points in the face's plane, the corners of a square turned 45° to the face; the locator
finds them and the camera's pose follows (IPPE).

**Face frame.** x right, y up as the face is seen from outside, z out of the face; the face plane is z = 0 and
the face spans [-1, 1]². The keypoints are top (0, 1), right (1, 0), bottom (0, -1) and left (-1, 0). The
square looks the same every quarter turn, so the locator only finds the four points, and they are put in
*picture order*: the highest in the picture first, then clockwise. A photo held some other way up is then read
in a frame turned by whole quarter turns, which ``position_of[face, turn]`` accounts for: which face each
photo shows, and which way up, is worked out from the stickers (pipeline.py).

**Face positions.** Every cube rotation carries the puzzle's 696 positions onto themselves, so every face,
in each of its four quarter turns, shows the same 160 positions in its frame (those within 53° of facing the
camera: 16 flat on the face, 144 tilted out by a jumble). ``FaceGeometry`` lists them and, per face and
quarter turn, which of the puzzle's positions each one is.

**Crops.** Each position is cut out as a square in its own sticker's plane (the camera's pose projects it),
so a tilted sticker looks like a flat one, and a sticker that is not in that plane looks out of place.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from ..layout import CurvyLayout, load_layout

#: The face's edge midpoints in its own frame (z = 0 is the face plane): top, right, bottom, left.
FACE_KEYPOINTS = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])
#: Side of every position crop, pixels.
CROP = 64
#: Side of the context picture (the whole face, small), pixels, and how much of the face plane it shows.
CONTEXT = 128
CONTEXT_HALF = 1.7
#: The lens assumed when nothing better is known: this field of view across the picture's longer side.
ASSUMED_FOV_DEG = 60.0
N_CLASSES = 8                   # colours 0-5, 6 empty, 7 hidden (a sticker is there but something is in front)
HIDDEN = 7


@dataclass(frozen=True)
class FaceGeometry:
    """The positions a face shows, in the face's frame, and which puzzle position each one is."""

    centre: np.ndarray        # (n, 3) face frame
    normal: np.ndarray        # (n, 3)
    u: np.ndarray             # (n, 3) crop's right, in the sticker plane
    w: np.ndarray             # (n, 3) crop's up
    half: np.ndarray          # (n,)   crop half-width, face units
    flat: np.ndarray          # (n,)   lies in the face plane, facing straight out
    kind: np.ndarray          # (n,)   the piece kind whose sticker can be there
    #: (6, 4, n) puzzle position of face position j in the photo of face f read turned by t quarter turns
    #: (its picture-order keypoints start at the face's keypoint t: top, right, bottom, left).
    position_of: np.ndarray

    @property
    def n(self) -> int:
        return len(self.centre)


def _key(c: np.ndarray, n: np.ndarray) -> tuple:
    return tuple(np.round(np.r_[c * 50, n * 1000]).astype(int).tolist())


def frame_rows(layout: CurvyLayout, face: int, turn: int) -> np.ndarray:
    """(3, 3) rows right, up, normal of face ``face``'s frame turned so that its keypoint ``turn`` is at the top."""
    n = layout.face_rows[face, 2]
    up = layout.face_keypoints[face, turn] - n
    up = up / np.linalg.norm(up)
    return np.array([np.cross(up, n), up, n])


@lru_cache(maxsize=2)
def _face_geometry(layout_id: int) -> FaceGeometry:
    lay = _LAYOUTS[layout_id]
    sel0 = np.nonzero(lay.normal @ lay.face_rows[0, 2] >= lay.face_min_cos - 1e-9)[0]
    r0 = frame_rows(lay, 0, 0)
    c0 = lay.centre[sel0] @ r0.T - np.array([0.0, 0.0, 1.0])
    n0 = lay.normal[sel0] @ r0.T
    # A fixed order: flat ones first, then by tilt, top to bottom, left to right.
    order = sorted(range(len(sel0)), key=lambda j: (n0[j, 2] < 0.999, -round(n0[j, 2], 3), -round(c0[j, 1], 3), round(c0[j, 0], 3)))
    sel0, centre, normal = sel0[order], c0[order], n0[order]
    keys = [_key(centre[j], normal[j]) for j in range(len(sel0))]
    position_of = np.zeros((6, 4, len(sel0)), dtype=np.int64)
    for f in range(6):
        sel = np.nonzero(lay.normal @ lay.face_rows[f, 2] >= lay.face_min_cos - 1e-9)[0]
        for t in range(4):
            r = frame_rows(lay, f, t)
            c = lay.centre[sel] @ r.T - np.array([0.0, 0.0, 1.0])
            nn = lay.normal[sel] @ r.T
            where = {_key(c[j], nn[j]): int(sel[j]) for j in range(len(sel))}
            if len(where) != len(keys) or any(k not in where for k in keys):
                raise RuntimeError(f"face {lay.face_names[f]} turned {t} does not show the same positions as face {lay.face_names[0]}")
            position_of[f, t] = [where[k] for k in keys]
    u = np.empty_like(centre)
    w = np.empty_like(centre)
    half = np.empty(len(sel0))
    for j, p in enumerate(sel0):
        nj = normal[j]
        x = np.array([1.0, 0.0, 0.0]) - nj * nj[0]
        if np.linalg.norm(x) < 1e-6:
            x = np.array([0.0, 1.0, 0.0]) - nj * nj[1]
        u[j] = x / np.linalg.norm(x)
        w[j] = np.cross(nj, u[j])
        poly = lay.polygons[p]
        reach = np.linalg.norm(poly - poly.mean(0), axis=1).max()
        # The sticker and a margin round it (long edge stickers are cut short, which is fine).
        half[j] = float(np.clip(0.85 * reach + 0.06, 0.16, 0.42))
    flat = normal[:, 2] > 0.999
    return FaceGeometry(centre, normal, u, w, half, flat, lay.position_kind[sel0], position_of)


_LAYOUTS: dict[int, CurvyLayout] = {}


def face_geometry(layout: CurvyLayout | None = None) -> FaceGeometry:
    layout = layout or load_layout()
    _LAYOUTS[id(layout)] = layout
    return _face_geometry(id(layout))


# ---------------------------------------------------------------------------------------- keypoints

def picture_order(points: np.ndarray) -> np.ndarray:
    """Four keypoints in picture order: the highest in the picture (smallest y) first, then clockwise."""
    p = np.asarray(points, dtype=np.float64)
    c = p.mean(0)
    ang = np.arctan2(p[:, 0] - c[0], -(p[:, 1] - c[1]))       # 0 = straight up, clockwise positive (y down)
    order = np.argsort(np.mod(ang + np.pi / 4, 2 * np.pi))     # starting from the one within 45° of up
    return p[order]


def keypoint_turn(face_order: np.ndarray) -> tuple[np.ndarray, int]:
    """Keypoints given in the face's order (top, right, bottom, left) -> picture order and the face keypoint it starts at."""
    q = np.asarray(face_order, dtype=np.float64)
    po = picture_order(q)
    t = int(np.argmin(np.linalg.norm(q - po[0], axis=1)))
    return np.roll(q, -t, axis=0), t


def quad_side(points: np.ndarray) -> float:
    """Mean distance between neighbouring keypoints, pixels (the face's side is √2 times it)."""
    q = np.asarray(points, dtype=np.float64)
    return float(np.mean(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)))


# ---------------------------------------------------------------------------------------- the camera

def camera_matrix(width: int, height: int, fov_deg: float = ASSUMED_FOV_DEG) -> np.ndarray:
    f = (max(width, height) / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Pose:
    """A camera looking at a face: project(points in the face frame) -> pixels."""

    K: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray

    def project(self, points: np.ndarray) -> np.ndarray:
        pts, _ = cv2.projectPoints(np.asarray(points, dtype=np.float64).reshape(-1, 3), self.rvec, self.tvec, self.K, None)
        return pts.reshape(-1, 2)


def face_pose(keypoints: np.ndarray, width: int, height: int, fov_deg: float = ASSUMED_FOV_DEG) -> Pose:
    """The camera's pose from the face's four edge midpoints (pixels, in the frame's order). IPPE first; if the points
    fit no plane seen by a camera (a locator mistake: two points on one spot), an iterative solve; and failing that a
    face-on guess from the points' centre, spacing and roll, so a bad photo reads badly instead of stopping a scan."""
    K = camera_matrix(width, height, fov_deg)
    pts = np.asarray(keypoints, dtype=np.float64).reshape(4, 1, 2)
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
        try:
            ok, rv, tv = cv2.solvePnP(FACE_KEYPOINTS, pts, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok and tv.ravel()[2] > 0:
                best = (0.0, rv, tv)
        except cv2.error:
            pass
    if best is None:
        q = pts.reshape(4, 2)
        c = q.mean(0)
        spacing = max(1.0, float(np.mean(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1))))
        z = K[0, 0] * np.sqrt(2.0) / spacing                     # neighbouring midpoints are √2 apart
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
    to_photo = cv2.getPerspectiveTransform(FACE_KEYPOINTS[:, :2].astype(np.float32), np.asarray(keypoints, dtype=np.float32))
    m = np.array([[2 * half / size, 0.0, -half + half / size], [0.0, -2 * half / size, half - half / size], [0.0, 0.0, 1.0]])
    return to_photo @ m


def rectify(image: np.ndarray, keypoints: np.ndarray, size: int = 448, half: float = 1.6) -> np.ndarray:
    """The face plane flattened, ``half`` face units from the centre to each border, in the keypoints' frame."""
    return cv2.warpPerspective(image, plane_homography(keypoints, size, half), (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


def flat_points(keypoints: np.ndarray, points: np.ndarray, width: int, height: int, size: int = 448, half: float = 1.6,
                pose: Pose | None = None) -> np.ndarray:
    """Where points of the face frame (3D) appear in ``rectify``'s picture (seen from the camera)."""
    pose = pose or face_pose(keypoints, width, height)
    px = pose.project(points)
    back = np.linalg.inv(plane_homography(keypoints, size, half))
    q = np.c_[px, np.ones(len(px))] @ back.T
    return q[:, :2] / q[:, 2:3]
