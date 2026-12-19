import layoutJson from '../../../shared/curvy/layout.json';
import { COLORS } from '../vendor/curvy/config';
import { FACES } from '../vendor/curvy/geometry';
import { type CurvyModel, buildModel } from '../vendor/curvy/pieces';
import { CurvyState } from '../vendor/curvy/state';
import { type Mat3, type Vec3, dot, mat3Mul, mat3Transpose } from '../vendor/puzzle/vec';
import type { CurvyLayoutJson } from './layout';

/**
 * What a Curvy Copter Plus shows, as the scanner, the decoder and the solver see it (see layout.ts for the
 * terms: poses, placements, positions, conflicts, faces). The tables come from shared/curvy/layout.json,
 * which `npm run export:shared` writes from the engine (it needs manifold for the sticker outlines, which
 * the app does not).
 *
 * A state is one pose per piece (68 numbers): the solver's state. The engine's CurvyState (one interned
 * orientation per piece) converts both ways: a piece's world matrix is its pose's rotation.
 */

export const LAYOUT = layoutJson as unknown as CurvyLayoutJson;
export const MODEL: CurvyModel = buildModel('plus');
export const EMPTY = LAYOUT.empty;
export const POSITION_COUNT = LAYOUT.positions.length;
export const PIECE_COUNT = LAYOUT.pieces.length;
export const COLOUR_NAMES = LAYOUT.colours.map((c) => c.name);
export const COLOUR_HEX: readonly string[] = FACES.map((f) => COLORS[f]);
export const colourName = (c: number): string => (c === EMPTY ? 'empty' : (COLOUR_NAMES[c] ?? 'unknown'));

export const poseMatrix = (x: number): Mat3 => LAYOUT.poses[x].rotation.map((v) => v / LAYOUT.denominator) as unknown as Mat3;

const matKey = (m: Mat3) => m.map((v) => Math.round(v * LAYOUT.denominator)).join(',');
const POSE_OF = new Map(LAYOUT.poses.map((p, x) => [`${p.kind}|${matKey(poseMatrix(x))}`, x]));

/** The pose every piece is in, or throws if one is in a pose the solver does not know. */
export function posesOf(state: CurvyState): number[] {
  return LAYOUT.pieces.map((p, i) => {
    const x = POSE_OF.get(`${p.kind}|${matKey(state.matrix(i))}`);
    if (x === undefined) throw new Error(`piece ${i} (${p.slot}) is in a pose the solver's tables do not list`);
    return x;
  });
}

/** The engine state for a pose per piece. */
export function stateFromPoses(poses: readonly number[], model: CurvyModel = MODEL): CurvyState {
  if (poses.length !== PIECE_COUNT) throw new Error(`need ${PIECE_COUNT} poses, got ${poses.length}`);
  const st = CurvyState.solved(model);
  poses.forEach((x, i) => {
    const p = LAYOUT.poses[x];
    if (!p || p.kind !== LAYOUT.pieces[i].kind) throw new Error(`pose ${x} is not a pose of piece ${i}'s kind`);
    st.orient[i] = model.table.intern(mat3Mul(poseMatrix(x), mat3Transpose(model.pieces[i].home)));
  });
  return new CurvyState(model, st.orient);
}

export const HOME_POSES: readonly number[] = LAYOUT.pieces.map((p) => p.homePose);

/** What a state shows: per position, the colour of the sticker there or EMPTY. */
export function observe(poses: readonly number[]): Uint8Array {
  const out = new Uint8Array(POSITION_COUNT).fill(EMPTY);
  poses.forEach((x, i) => LAYOUT.poses[x].positions.forEach((p, k) => (out[p] = LAYOUT.pieces[i].colours[k])));
  return out;
}

/** Every piece in a home placement (in any twist): the cube shape. */
export function isCubeShape(poses: readonly number[]): boolean {
  const homes = new Set(HOME_POSES.map((x) => LAYOUT.poses[x].placement));
  return poses.every((x) => homes.has(LAYOUT.poses[x].placement));
}

export interface FaceView {
  readonly face: string;
  readonly normal: Vec3;
  readonly right: Vec3;
  readonly up: Vec3;
  /** Model points of the face's edge midpoints: top, right, bottom, left. */
  readonly keypoints: readonly Vec3[];
}

export const FACE_VIEWS: readonly FaceView[] = LAYOUT.faces as unknown as FaceView[];
export const FACE_MIN_COS = LAYOUT.faceMinCos;

/** Positions a face's photo reads (normal within FACE_MIN_COS of the face's). */
export const facePositions = (face: number): number[] =>
  LAYOUT.positions.flatMap((p, i) => (dot(p.normal as Vec3, FACE_VIEWS[face].normal) >= FACE_MIN_COS ? [i] : []));
