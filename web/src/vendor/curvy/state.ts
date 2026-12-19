import { type Mat3, type Vec3, mat3Mul, mat3Transpose, mat3Vec } from '../puzzle/vec';
import { EXACT_TOL, OVERLAP_TOL } from './config';
import { APEX, COS_A, EDGE_AXIS, type EdgeName, FACE_NORMAL, type CubeFace, SIN_A, faceOf } from './geometry';
import { OrientationTable, rotation } from './orient';
import type { CurvyModel } from './pieces';

/** An exact turn: edge, signed angle (right-handed about the edge's outward axis) and its cos/sin. */
export interface Turn {
  readonly edge: EdgeName;
  readonly angle: number;
  readonly c: number;
  readonly s: number;
}

/** A jumble stop: an angle where this edge's turning part lines up with another edge's cut. */
export interface Stop extends Turn {
  /** Edges whose cut the turning part is aligned with at this angle. */
  readonly unlocks: readonly EdgeName[];
}

/** Partition of the pieces by an edge's cut cone. */
interface Partition {
  readonly moving: number[];
  readonly stationary: number[];
  /** Straddlers riding with the turn whose outside part reaches more than OVERLAP_TOL beyond the cut. */
  readonly deepMoving: number[];
  /** Straddlers staying put whose inside part reaches more than OVERLAP_TOL into the turning part. */
  readonly deepStationary: number[];
}

/**
 * State of a Curvy Copter: one interned orientation per piece. All turns are about axes through
 * the centre, so a piece's orientation fixes where it is; the piece's world transform is
 * orientation · home.
 *
 * Legality follows the physical puzzle:
 *   1. A turn is free when no piece crosses the edge's cut cone (the normal case: cuts aligned).
 *   2. Otherwise each crossing piece is assigned to a side (edge pieces stay anchored to their own
 *      axis, other pieces go with the side holding most of them), and the turn is swept in small
 *      steps: if any piece would push more than OVERLAP_TOL into another, the turn is blocked.
 *      So overhangs into empty space don't block, but real collisions do (bandaging).
 */
export class CurvyState {
  readonly orient: Int32Array;
  private readonly mats: Array<Mat3 | null>;

  constructor(
    readonly model: CurvyModel,
    orient?: Int32Array,
  ) {
    this.orient = orient ?? new Int32Array(model.pieces.length).fill(OrientationTable.IDENTITY);
    this.mats = new Array(model.pieces.length).fill(null);
  }

  static solved(model: CurvyModel): CurvyState {
    return new CurvyState(model);
  }

  clone(): CurvyState {
    return new CurvyState(this.model, this.orient.slice());
  }

  /** World transform of a piece (orientation · home). */
  matrix(i: number): Mat3 {
    let m = this.mats[i];
    if (!m) {
      m = mat3Mul(this.model.table.get(this.orient[i]), this.model.pieces[i].home);
      this.mats[i] = m;
    }
    return m;
  }

  private shapeOf(i: number) {
    return this.model.shapes[this.model.pieces[i].shape];
  }

  /**
   * Min and max of the cone signed distance over a piece's samples (negative = inside the cut).
   * The axis is moved into the piece's own frame instead of moving thousands of points.
   * `bail` returns early once both signs beyond `tol` are seen.
   */
  private coneRange(i: number, a: Vec3, extra: Mat3 | null, tol: number, bail: boolean): [number, number, number] {
    const shape = this.shapeOf(i);
    const s = shape.samples;
    const m = extra ? mat3Mul(extra, this.matrix(i)) : this.matrix(i);
    // Bounding sphere prefilter: the signed distance is 1-Lipschitz.
    const cw = mat3Vec(m, s.center);
    const cv = coneSdVec(cw, a);
    if (cv > s.radius + tol) return [cv - s.radius, cv + s.radius, 0];
    if (cv < -s.radius - tol) return [cv - s.radius, cv + s.radius, s.count];
    const la = mat3Vec(mat3Transpose(m), a); // axis in the piece's frame
    const ax = la[0];
    const ay = la[1];
    const az = la[2];
    const px = APEX * ax;
    const py = APEX * ay;
    const pz = APEX * az;
    const pts = s.pts;
    let lo = Infinity;
    let hi = -Infinity;
    let inside = 0;
    for (let k = 0; k < s.count; k++) {
      const dx = pts[3 * k] - px;
      const dy = pts[3 * k + 1] - py;
      const dz = pts[3 * k + 2] - pz;
      const along = dx * ax + dy * ay + dz * az;
      const perp = Math.sqrt(Math.max(0, dx * dx + dy * dy + dz * dz - along * along));
      const v = perp * COS_A - along * SIN_A;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      if (v < 0) inside++;
      if (bail && lo < -tol && hi > tol) return [lo, hi, inside];
    }
    return [lo, hi, inside];
  }

  /** Split the pieces by an edge's cut (without sweeping). */
  private partition(edge: EdgeName): Partition {
    const a = EDGE_AXIS[edge];
    const moving: number[] = [];
    const stationary: number[] = [];
    const deepMoving: number[] = [];
    const deepStationary: number[] = [];
    for (let i = 0; i < this.model.pieces.length; i++) {
      const [lo, hi, inside] = this.coneRange(i, a, null, EXACT_TOL, false);
      if (hi <= EXACT_TOL) {
        moving.push(i);
      } else if (lo >= -EXACT_TOL) {
        stationary.push(i);
      } else {
        // Straddler. Edge pieces are screwed to the core on their own axis and never ride along.
        const piece = this.model.pieces[i];
        const anchored = piece.kind === 'edge' && piece.slot !== edge;
        const rides = !anchored && inside > this.shapeOf(i).samples.count / 2;
        if (rides) {
          moving.push(i);
          if (hi > OVERLAP_TOL) deepMoving.push(i);
        } else {
          stationary.push(i);
          if (-lo > OVERLAP_TOL) deepStationary.push(i);
        }
      }
    }
    return { moving, stationary, deepMoving, deepStationary };
  }

  /** Pieces that turn with an edge (the highlight set), legal or not. */
  movingPieces(edge: EdgeName): number[] {
    return this.partition(edge).moving;
  }

  /** Apply a turn (it is taken to be legal). Returns the pieces that moved. */
  apply(t: Turn): number[] {
    const moving = this.partition(t.edge).moving;
    const table = this.model.table;
    const q = table.intern(rotation(EDGE_AXIS[t.edge], t.c, t.s));
    for (const i of moving) {
      this.orient[i] = table.mul(q, this.orient[i]);
      this.mats[i] = null;
    }
    return [...moving];
  }

  /** World normal of each of a piece's stickers. */
  stickerNormals(i: number): Vec3[] {
    const m = this.matrix(i);
    return this.model.pieces[i].stickers.map((s) => mat3Vec(m, FACE_NORMAL[s.face]));
  }

  /**
   * The puzzle is a cube: every sticker lies flat on a cube face. (Corners may be twisted, a corner
   * is symmetric; a twisted triangle or flipped petal is not flat, so it fails.)
   */
  isCubeShape(): boolean {
    for (let i = 0; i < this.model.pieces.length; i++) {
      for (const n of this.stickerNormals(i)) if (!faceOf(n)) return false;
    }
    return true;
  }

  /** Solved by colour: a cube with one colour per face (identical pieces may be swapped). */
  isColourSolved(): boolean {
    if (!this.isCubeShape()) return false;
    const faceColour = new Map<CubeFace, CubeFace>();
    for (let i = 0; i < this.model.pieces.length; i++) {
      const p = this.model.pieces[i];
      const normals = this.stickerNormals(i);
      for (let k = 0; k < p.stickers.length; k++) {
        const f = faceOf(normals[k])!;
        const prev = faceColour.get(f);
        if (prev && prev !== p.stickers[k].color) return false;
        faceColour.set(f, p.stickers[k].color);
      }
    }
    return true;
  }
}

function coneSdVec(p: Vec3, a: Vec3): number {
  const dx = p[0] - APEX * a[0];
  const dy = p[1] - APEX * a[1];
  const dz = p[2] - APEX * a[2];
  const along = dx * a[0] + dy * a[1] + dz * a[2];
  const perp = Math.sqrt(Math.max(0, dx * dx + dy * dy + dz * dz - along * along));
  return perp * COS_A - along * SIN_A;
}
