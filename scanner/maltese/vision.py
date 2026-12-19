"""Photos of a Maltese Gear Cube in, a decoded cube out.

A face is in face coordinates: x right, y up, the face [-1, 1]², tied to a photo by its four corners (a quad: top-left,
top-right, bottom-right, bottom-left as the picture shows them). It is read from 13 crops (4 corner stars, 4 gears, 4
edge halves, the centre), each turned so slots of one kind look alike. Six photos may come in any order and any way
up: every corner piece shows on three photos, and only one way of fitting them together makes all eight real pieces
(``find_arrangement``). The cube's colour layout is worked out with it (``find_colours``).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn as nn

from scanner.colours import PRIOR, ColourLayout
from scanner.vision import Context, HeatmapNet, Normalise, Vision, plane_map, prepare_photo, resnet18, warp

from .decode import DecodeResult, decode_probs
from .layout import FACE_NAMES, N_CELLS, N_COLOURS, N_GEARS, Layout, load_layout

FACE_CORNERS = np.array([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
CROP = CONTEXT = 96
CONTEXT_HALF = 1.25
#: Centre and half-width of each kind's crop at position 0 (the others are it turned clockwise).
CANON = {"star": ((-0.5, 0.5), 0.47), "gear": ((0.0, 0.44), 0.38), "edge": ((0.0, 0.86), 0.28), "centre": ((0.0, 0.0), 0.30)}
CROPS = (*(("star", p) for p in range(4)), *(("gear", p) for p in range(4)), *(("edge", p) for p in range(4)), ("centre", 0))
STAR, GEAR, EDGE, CENTRE = slice(0, 4), slice(4, 8), slice(8, 12), slice(12, 13)
TURN_PRIOR = 4.0
COLOUR_CANDIDATES = 3
DOUBT_NATS = 10.0


def _rot_cw(p: int) -> np.ndarray:
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][p % 4]
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def crop_to_face(kind: str, position: int, size: int = CROP) -> np.ndarray:
    """3x3 map from crop pixels to face coordinates."""
    (cx, cy), h = CANON[kind]
    return _rot_cw(position) @ np.array([[2 * h / size, 0.0, cx - h + h / size], [0.0, -2 * h / size, cy + h - h / size], [0.0, 0.0, 1.0]])


def face_to_photo(quad: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(FACE_CORNERS.astype(np.float32), np.asarray(quad, dtype=np.float32))


def picture_order(quad: np.ndarray) -> np.ndarray:
    """The quad from the corner that is top-left in the picture."""
    quad = np.asarray(quad, dtype=np.float64)
    return np.roll(quad, -int(np.argmin(quad[:, 0] + quad[:, 1])), axis=0)


def cut_crops(image: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 13 slot crops (13, 96, 96, 3) and the context picture of one face."""
    h = face_to_photo(quad)
    crops = np.stack([warp(image, h @ crop_to_face(kind, p), CROP) for kind, p in CROPS])
    return crops, warp(image, h @ plane_map(CONTEXT, CONTEXT_HALF), CONTEXT)


@lru_cache(maxsize=1)
def face_cells() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which of a face's 16 cells each crop reports: star (4,), edge (4, 2) left to right, centre (4,) TL TR BL BR."""
    layout = load_layout()
    pts = np.array(layout.geometry["cellPoints"], dtype=np.float64)
    grid = layout.grid

    def in_crop(kind: str, position: int, cell: int) -> np.ndarray:
        u, v, w = np.linalg.inv(crop_to_face(kind, position, 1)) @ np.array([pts[cell, 0], pts[cell, 1], 1.0])
        return np.array([u / w, v / w])

    corner = list(grid["cornerCells"])
    star = np.array([corner[int(np.argmin([np.linalg.norm(in_crop("star", p, c)) for c in corner]))] for p in range(4)])
    edge = np.empty((4, 2), dtype=np.int64)
    for p in range(4):
        pair = next(pr for pr in grid["edgeCells"] if all(np.abs(in_crop("edge", p, c)).max() < 0.5 for c in pr))
        edge[p] = sorted(pair, key=lambda c: in_crop("edge", p, c)[0])
    centre = np.empty(4, dtype=np.int64)
    for c in grid["centreCells"]:
        u, v = in_crop("centre", 0, c)
        centre[(1 if u > 0 else 0) + (2 if v > 0 else 0)] = c
    return star, edge, centre


@lru_cache(maxsize=1)
def _face_turns() -> tuple[np.ndarray, np.ndarray]:
    """cells (4, 16), gears (4, 4): a face seen turned k quarter turns counterclockwise and read as if upright gives
    ``read``; its labels in its own orientation are ``read[cells[k]]``."""
    geo = load_layout().geometry
    pts, hubs = np.array(geo["cellPoints"], dtype=np.float64), np.array(geo["gearPositions"], dtype=np.float64)
    cells, gears = np.empty((4, 16), dtype=np.int64), np.empty((4, 4), dtype=np.int64)
    for k in range(4):
        r = _rot_cw(-k)[:2, :2]
        cells[k] = [int(np.argmin(np.linalg.norm(pts - r @ pts[c], axis=1))) for c in range(16)]
        gears[k] = [int(np.argmin(np.linalg.norm(hubs - r @ hubs[g], axis=1))) for g in range(4)]
    return cells, gears


def turn_face(cells, gear_colour, gear_quarter, k: int):
    """Labels (or probabilities) of a face seen turned k quarter turns counterclockwise, in its own orientation."""
    c, g = _face_turns()
    k %= 4
    return np.asarray(cells)[c[k]], np.asarray(gear_colour)[g[k]], np.asarray(gear_quarter)[g[k]]


class SlotReader(nn.Module):
    """The 13 crops and the face -> logits per slot kind: a colour per star, a colour and quarter per gear, two colours
    per edge half, four for the centre."""
    HEADS = {"star": 6, "gear": 6 + 4, "edge": 2 * 6, "centre": 4 * 6}
    OUTPUTS = ("star", "gear_colour", "gear_quarter", "edge", "centre")

    def __init__(self, context: int = 64, hidden: int = 384) -> None:
        super().__init__()
        r = resnet18()
        self.norm = Normalise()
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.layer1, r.layer2, r.layer3, r.layer4)
        self.squeeze = nn.Sequential(nn.Conv2d(512, 96, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True))
        self.context = Context(context)
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.Linear(96 * 36 + context, hidden), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                                     nn.Linear(hidden, n)) for k, n in self.HEADS.items()})
        self.register_buffer("temperature", torch.ones(5))

    def forward(self, crops: torch.Tensor, context: torch.Tensor) -> dict[str, torch.Tensor]:
        b, n = crops.shape[:2]
        f = self.squeeze(self.trunk(self.norm(crops.flatten(0, 1)))).flatten(1).view(b, n, -1)
        f = torch.cat([f, self.context(self.norm(context)).unsqueeze(1).expand(b, n, -1)], -1)
        gear = self.heads["gear"](f[:, GEAR])
        return {"star": self.heads["star"](f[:, STAR]), "gear_colour": gear[..., :6], "gear_quarter": gear[..., 6:],
                "edge": self.heads["edge"](f[:, EDGE]).view(b, 4, 2, 6), "centre": self.heads["centre"](f[:, CENTRE]).view(b, 4, 6)}

    def probabilities(self, logits: dict) -> dict:
        return {k: (logits[k].float() / self.temperature[i]).softmax(-1) for i, k in enumerate(self.OUTPUTS)}


@dataclass
class FaceReading:
    """What one photo shows, in the photo's orientation: (16, 6), (4, 6), (4, 4) probabilities."""
    cells: np.ndarray
    gear_colour: np.ndarray
    gear_quarter: np.ndarray

    def turned(self, k: int) -> "FaceReading":
        return FaceReading(*turn_face(self.cells, self.gear_colour, self.gear_quarter, k))

    def coloured(self, colours: ColourLayout | None) -> "FaceReading":
        if colours is None or colours.is_default:
            return self
        return FaceReading(colours.model_columns(self.cells), colours.model_columns(self.gear_colour), self.gear_quarter)


@dataclass
class Arrangement:
    faces: tuple[int, ...]            # the face (FACE_NAMES) each photo shows; photo 0 is F
    turns: list[int]                  # quarter turns counterclockwise each photo's face appears turned
    score: float                      # log-likelihood of the best arrangement's cube
    runner_up: float                  # ... and of the best one that decodes to a different cube
    decode: DecodeResult | None = field(default=None, repr=False)

    @property
    def margin(self) -> float:
        return float(self.score - self.runner_up)


@dataclass
class ScanResult:
    decode: DecodeResult
    turns: list[int]
    readings: list[FaceReading]
    faces: tuple[int, ...]
    arrangement: Arrangement
    colours: ColourLayout
    alternatives: list[tuple[ColourLayout, float]]


class MalteseVision(Vision):
    key = "maltese"
    grow = 1.75

    def __init__(self, device: str | None = None) -> None:
        super().__init__(device)
        self.layout: Layout = load_layout()

    def make(self, name: str) -> nn.Module:
        return HeatmapNet(4) if name == "locator" else SlotReader()

    def locate(self, image: np.ndarray, passes: int = 2) -> tuple[np.ndarray, float]:
        quad, confidence = super().locate(image, passes)
        return picture_order(quad), confidence

    def read(self, image: np.ndarray, quad: np.ndarray, looks: int = 5) -> FaceReading:
        """Probabilities for the face inside ``quad``, averaged over ``looks`` slightly nudged cut-outs."""
        model = self.need("reader")
        cr, cx = self.batch(image, quad, cut_crops, looks, 640.0)
        p = {k: v.mean(0).cpu().numpy().astype(np.float64) for k, v in model.probabilities(self.run(model, cr, cx)).items()}
        star, edge, centre = face_cells()
        cells = np.zeros((16, N_COLOURS))
        cells[star] = p["star"]
        cells[edge.reshape(-1)] = p["edge"].reshape(-1, N_COLOURS)
        cells[centre] = p["centre"]
        return FaceReading(cells, p["gear_colour"], p["gear_quarter"])

    def assemble(self, readings: list[FaceReading], turns: list[int], faces: tuple[int, ...]):
        cell_p, gc_p, gq_p = np.zeros((N_CELLS, N_COLOURS)), np.zeros((N_GEARS, N_COLOURS)), np.zeros((N_GEARS, 4))
        for reading, k, f in zip(readings, turns, faces):
            r = reading.turned(k)
            cell_p[16 * f:16 * f + 16], gc_p[4 * f:4 * f + 4], gq_p[4 * f:4 * f + 4] = r.cells, r.gear_colour, r.gear_quarter
        return cell_p, gc_p, gq_p

    def find_colours(self, readings: list[FaceReading], candidates: int = 24):
        """The arrangement and the cube's colour layout: the model's own unless another is legal, clear, and better by
        its prior plus DOUBT_NATS. Returns (arrangement, layout, the closest other layouts with how much less likely)."""
        layouts = self.layout.colour_layouts
        usual = self.find_arrangement(readings, candidates)
        quick = sorted(((self._quick([r.coloured(c) for r in readings], 1)[0][2] - PRIOR[c.kind], c) for c in layouts[1:]),
                       key=lambda x: -x[0])
        tried = []
        for _, c in quick[:COLOUR_CANDIDATES]:
            a = self.find_arrangement(readings, candidates, colours=c)
            tried.append((a.score - PRIOR[c.kind], c, a))
        tried.sort(key=lambda x: -x[0])
        best_score, best_c, best = tried[0]
        if best.decode is not None and best.decode.legal and best.margin >= DOUBT_NATS and best_score >= usual.score + DOUBT_NATS:
            best.runner_up = max(best.runner_up, usual.score + PRIOR[best_c.kind])
            others = [(layouts[0], float(best_score - usual.score))] + [(c, float(best_score - s)) for s, c, _ in tried[1:]]
            return best, best_c, others[:COLOUR_CANDIDATES]
        return usual, layouts[0], [(c, float(usual.score - s)) for s, c, _ in tried]

    def find_arrangement(self, readings: list[FaceReading], candidates: int = 24, colours: ColourLayout | None = None) -> Arrangement:
        """Which face each photo shows and how it is turned: the ``candidates`` best by a quick slot-by-slot score are
        decoded in full, and the one whose cube best explains the photos wins."""
        readings = [r.coloured(colours) for r in readings]
        scored = []
        for faces, turns, _ in self._quick(readings, candidates):
            cell_p, gc_p, gq_p = self.assemble(readings, turns, faces)
            d = decode_probs(cell_p, gc_p, gq_p, self.layout)
            scored.append((self._loglik(d, cell_p, gc_p, gq_p), faces, turns, d))
        scored.sort(key=lambda s: -s[0])
        best = scored[0]
        key = best[3].observation
        runner = next((s[0] for s in scored[1:] if s[3].observation is None or key is None or s[3].observation != key), -np.inf)
        return Arrangement(best[1], best[2], float(best[0]), float(runner), best[3])

    def _loglik(self, d: DecodeResult, cell_p, gc_p, gq_p) -> float:
        if d.observation is None:
            return -np.inf
        held = self.layout.rotations[int(self.layout.group_inv[d.rotation])].apply(d.observation)
        eps = 1e-9
        ll = np.log(np.clip(cell_p[np.arange(N_CELLS), held.cells], eps, 1)).sum()
        ll += np.log(np.clip(gc_p[np.arange(N_GEARS), held.gear_colour], eps, 1)).sum()
        ll += np.log(np.clip(gq_p[np.arange(N_GEARS), held.gear_quarter], eps, 1)).sum()
        return float(ll) - (0.0 if d.legal else 1e3)

    def _quick(self, readings: list[FaceReading], top: int) -> list[tuple[tuple[int, ...], list[int], float]]:
        """The ``top`` arrangements by how well each slot spanning two or three faces can hold some real piece."""
        layout = self.layout
        logp = np.empty((24, 16, N_COLOURS))                  # photo * 4 + turn, cell, colour
        for p, reading in enumerate(readings):
            for k in range(4):
                logp[4 * p + k] = np.log(np.clip(reading.turned(k).cells, 1e-6, 1.0))
        tables = []
        for slot in [*layout.corners, *layout.radial]:
            slot_faces = sorted({c // 16 for c in slot.cells})
            if len(slot_faces) < 2:
                continue
            shape = (24,) * len(slot_faces)
            best = np.full(shape, -np.inf)
            for option in slot.options:
                v = np.zeros(shape)
                for cell, colour in zip(slot.cells, option.colours):
                    axis = slot_faces.index(cell // 16)
                    v = v + logp[:, cell % 16, colour].reshape([24 if i == axis else 1 for i in range(len(slot_faces))])
                best = np.maximum(best, v)
            tables.append((slot_faces, best))
        others = [f for f in range(6) if f != FACE_NAMES.index("F")]
        perms = np.array(list(itertools.permutations(range(1, 6))))
        turns = np.array(list(itertools.product(range(4), repeat=5)))
        a = np.zeros((len(perms), len(turns), 6), dtype=np.int64)
        for j, f in enumerate(others):
            a[:, :, f] = perms[:, None, j] * 4 + turns[None, :, j]
        a = a.reshape(-1, 6)
        score = np.zeros(len(a))
        for slot_faces, table in tables:
            score += table[tuple(a[:, f] for f in slot_faces)]
        top = min(top, len(score))
        order = np.argpartition(-score, top - 1)[:top]
        out = []
        for i in order[np.argsort(-score[order], kind="stable")]:
            faces_of, turn_of = [0] * 6, [0] * 6
            for f in range(6):
                faces_of[a[i, f] // 4], turn_of[a[i, f] // 4] = f, int(a[i, f] % 4)
            out.append((tuple(faces_of), turn_of, float(score[i])))
        return out

    def scan(self, images: list[np.ndarray], quads: list[np.ndarray], colours: ColourLayout | None = None) -> ScanResult:
        """Six photos in any order and any way up -> the legal cube they show (``colours``: the layout, if chosen)."""
        readings = [self.read(im, q) for im, q in zip(images, quads)]
        if colours is None:
            arrangement, colours, alternatives = self.find_colours(readings)
        else:
            arrangement = self.find_arrangement(readings, colours=colours)
            best, found, others = self.find_colours(readings)   # still offer the other layouts that fit
            offered = [(found, 0.0)] + list(others)
            alternatives = [(c, float(arrangement.score - (best.score - d))) for c, d in offered if c != colours]
            if not colours.is_default and all(not c.is_default for c, _ in alternatives):
                alternatives.insert(0, (self.layout.colour_layouts[0], 0.0))
            alternatives = alternatives[:COLOUR_CANDIDATES]
        return ScanResult(arrangement.decode, arrangement.turns, readings, arrangement.faces, arrangement, colours, alternatives)

    def flatten(self, image: np.ndarray, quad: np.ndarray, size: int = 384) -> np.ndarray:
        image, quad = prepare_photo(image, np.asarray(quad, dtype=np.float64), face_px=size)
        return warp(image, face_to_photo(quad) @ plane_map(size, 1.15), size)
