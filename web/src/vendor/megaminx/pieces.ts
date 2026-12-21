/**
 * The pieces: every cell the twelve cut planes n_f·x = CUT leave of the dodecahedron. All are convex.
 *
 * 62 pieces on the surface and a core inside, 132 stickers (11 on every face):
 *
 *  - centre   12   1 sticker (the pentagon): in the layer of one face only
 *  - edge     30   2 stickers (a trapezoid on each of two faces): in two adjacent layers
 *  - corner   20   3 stickers (a rhombus on each of three faces): in the three layers at a vertex
 *  - core      1   no sticker: in no layer, the solid middle
 *
 * A cell is named by the set of faces whose layer it lies in. Only singles, adjacent pairs and the
 * triples round a vertex are non-empty at the real cut depth; tests/megaminx/engine.test.ts proves it
 * by trying every set.
 */

import { type Plane, halfSpace } from './lib/planes';
import { type ConvexPolyhedron, polyhedronFromPlanes } from './lib/polyhedron';
import { type Vec3, dot } from './lib/vec';
import { CUT } from './config';
import { FACES, FACE_COUNT, SOLID_HALFSPACES, adjacent } from './geometry';

export type PieceKind = 'centre' | 'edge' | 'corner' | 'core';
export const PIECE_KINDS: readonly PieceKind[] = ['centre', 'edge', 'corner', 'core'];

export const COUNT: Readonly<Record<PieceKind, number>> = { centre: 12, edge: 30, corner: 20, core: 1 };

export interface Sticker {
  /** The face it lies on. */
  readonly face: number;
  /** Polygon on the face plane, counter-clockwise seen from outside. */
  readonly polygon: readonly Vec3[];
}

export interface Piece {
  readonly kind: PieceKind;
  /** The faces whose layers hold the piece, ascending. */
  readonly layers: readonly number[];
  readonly poly: ConvexPolyhedron;
  readonly stickers: readonly Sticker[];
  /** The centroid: a point well inside the piece that stands for it in turns. */
  readonly rep: Vec3;
}

/** The cell lying in the layers of `faces` and no other, or null when it has no volume. */
export function cellOf(faces: readonly number[], cut: number = CUT): ConvexPolyhedron | null {
  const planes: Plane[] = [];
  for (let f = 0; f < FACE_COUNT; f++) {
    if (faces.includes(f)) {
      planes.push(SOLID_HALFSPACES[f]); // the face itself bounds it from outside
      planes.push(halfSpace([-FACES[f].n[0], -FACES[f].n[1], -FACES[f].n[2]], -cut)); // beyond the cut
    } else {
      planes.push(halfSpace(FACES[f].n, cut));
    }
  }
  return polyhedronFromPlanes(planes, 1e-9);
}

/** Face-plane membership of a vertex: the faces whose outer plane it lies on. */
const onFace = (p: Vec3, f: number): boolean => Math.abs(dot(FACES[f].n, p) - 1) < 1e-7;

function build(): Piece[] {
  const sets: number[][] = [];
  for (let a = 0; a < FACE_COUNT; a++) sets.push([a]);
  for (let a = 0; a < FACE_COUNT; a++) for (let b = a + 1; b < FACE_COUNT; b++) if (adjacent(a, b)) sets.push([a, b]);
  for (let a = 0; a < FACE_COUNT; a++) {
    for (let b = a + 1; b < FACE_COUNT; b++) {
      for (let c = b + 1; c < FACE_COUNT; c++) if (adjacent(a, b) && adjacent(b, c) && adjacent(a, c)) sets.push([a, b, c]);
    }
  }
  sets.push([]);
  const pieces: Piece[] = [];
  for (const layers of sets) {
    const poly = cellOf(layers);
    if (!poly) continue;
    const stickers: Sticker[] = [];
    for (const f of poly.faces) {
      const face = FACES.findIndex((g) => Math.abs(dot(g.n, f.plane.n) - 1) < 1e-9 && Math.abs(f.plane.d - 1) < 1e-9);
      if (face >= 0) stickers.push({ face, polygon: f.verts.map((i) => poly.vertices[i]) });
    }
    const kind: PieceKind = layers.length === 0 ? 'core' : layers.length === 1 ? 'centre' : layers.length === 2 ? 'edge' : 'corner';
    pieces.push({ kind, layers, poly, stickers, rep: poly.centroid });
  }
  // Grouped by kind, in the order of PIECE_KINDS.
  return pieces.sort((a, b) => PIECE_KINDS.indexOf(a.kind) - PIECE_KINDS.indexOf(b.kind));
}

export const PIECES: readonly Piece[] = build();
export const PIECE_COUNT = PIECES.length;
export const STICKER_COUNT = PIECES.reduce((n, p) => n + p.stickers.length, 0);

export { onFace };
