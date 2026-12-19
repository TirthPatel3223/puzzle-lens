import { COLOUR_HEX, FACE_VIEWS, HOME_POSES, LAYOUT } from '../../curvy/model';
import { type Vec3, dot } from '../../vendor/puzzle/vec';
import { type PuzzleLook, type Rng, type SceneSpec, type Setting, chance, clamp, gauss, puzzleLook, rotateAbout, sceneAround, uni } from '../common/random';

/**
 * What one synthetic photo of the Curvy Copter Plus looks like: a state, and a camera roughly face-on to one
 * cube face, rolled any way (mostly close to square with the picture) and tilted a little. All plain numbers
 * drawn from a seeded stream; scene.ts only applies them.
 *
 * States come from a pool the solver's legality oracle made (tools/curvy_states.py: cube-shaped, jumbled and
 * nearly solved), handed to the page by tools/gen_dataset.py. Some are *rearranged*: pieces of one kind swap
 * poses and corners and edges turn in their places. Those states are physical (no two pieces overlap) but
 * mostly unreachable, which is the point: every position shows every colour independently of its
 * neighbours, so the reader learns to look, not to guess from the rest of the puzzle.
 */

export type StateKind = 'cube' | 'jumbled' | 'near' | 'twisted' | 'solved' | 'rearranged-cube' | 'rearranged-jumbled' | 'rearranged-near' | 'rearranged-twisted';
const POOL_KINDS = ['cube', 'jumbled', 'near', 'twisted'] as const;

/** White's colour index (U D F B R L: white yellow green blue red orange). */
export const WHITE = 0;

export interface StatePool {
  readonly count: number;
  readonly poses: Uint16Array;
  readonly kinds: Uint8Array;
}

/** A pool from tools/curvy_states.py's file: count x 68 uint16 poses, then count uint8 kinds. */
export function readPool(bytes: Uint8Array): StatePool {
  const n = LAYOUT.pieces.length;
  const count = Math.floor(bytes.length / (2 * n + 1));
  if (count * (2 * n + 1) !== bytes.length) throw new Error('the state pool file has the wrong size');
  const poses = new Uint16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + count * n * 2));
  const kinds = bytes.slice(count * n * 2);
  return { count, poses, kinds };
}

const PLACEMENT_POSES = LAYOUT.placements.map((p) => p.poses);

/** Pieces of one kind trade poses at random; every piece may also turn in its placement (a twist or flip). */
function rearrange(rng: Rng, poses: number[]): number[] {
  const out = poses.slice();
  for (let k = 0; k < LAYOUT.kinds.length; k++) {
    const pieces = LAYOUT.pieces.flatMap((p, i) => (p.kind === k ? [i] : []));
    const taken = pieces.map((i) => out[i]);
    for (let j = taken.length - 1; j > 0; j--) {
      const r = Math.floor(rng() * (j + 1));
      [taken[j], taken[r]] = [taken[r], taken[j]];
    }
    pieces.forEach((i, j) => {
      const same = PLACEMENT_POSES[LAYOUT.poses[taken[j]].placement];
      out[i] = same[Math.floor(rng() * same.length)];
    });
  }
  return out;
}

export function randomState(rng: Rng, pool: StatePool | null): { poses: number[]; kind: StateKind } {
  if (!pool || chance(rng, 0.03)) return { poses: HOME_POSES.slice(), kind: 'solved' };
  const n = LAYOUT.pieces.length;
  const k = Math.floor(rng() * pool.count);
  const poses = Array.from(pool.poses.subarray(k * n, (k + 1) * n));
  const base = POOL_KINDS[pool.kinds[k]] ?? 'jumbled';
  if (chance(rng, 0.35)) return { poses: rearrange(rng, poses), kind: `rearranged-${base}` as StateKind };
  return { poses, kind: base };
}

export interface CurvySpec extends SceneSpec, PuzzleLook {
  readonly seed: number;
  readonly stateKind: StateKind;
  /** The face photographed (index into FACE_VIEWS: U D F B R L). */
  readonly face: number;
  readonly framing: { readonly tiltDeg: number; readonly rollDeg: number; readonly fill: number; readonly distance: number };
}

export interface CurvyOptions {
  readonly face?: number;
  readonly setting?: Setting;
  /** The puzzle's own look and the camera's tone curve, shared by the shots of a scan. */
  readonly look?: PuzzleLook & Partial<Pick<SceneSpec, 'toneMapping' | 'skin'>>;
}

const CUBE_NORMALS: readonly Vec3[] = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

/** Points on the puzzle's outside: every occupied sticker's outline and the core frame's corners. */
function outline(poses: readonly number[]): Vec3[] {
  const out: Vec3[] = [];
  for (const x of poses) for (const p of LAYOUT.poses[x].positions) for (const q of LAYOUT.positions[p].polygon) out.push(q as Vec3);
  return out;
}

export function curvySpec(seed: number, rng: Rng, kind: StateKind, poses: readonly number[], options: CurvyOptions = {}): CurvySpec {
  const drawnFace = Math.floor(rng() * 6);
  const face = options.face ?? drawnFace;
  const view = FACE_VIEWS[face];
  const toward = view.normal;
  // Mostly close to square with the picture (any of the four ways up), sometimes anyhow.
  const square = chance(rng, 0.65);
  const rollDeg = square ? 90 * Math.floor(rng() * 4) + clamp(gauss(rng) * 7, -25, 25) : uni(rng, 0, 360);
  const up = rotateAbout(view.up, toward, (rollDeg * Math.PI) / 180);
  const pts = outline(poses);
  const extent = Math.max(1.75, ...pts.map((p) => Math.hypot(p[0], p[1], p[2])));
  const support = (n: Vec3) => Math.max(1, ...pts.map((p) => -dot(n, p)));
  const sides = CUBE_NORMALS.filter((n) => Math.abs(dot(n, toward)) < 0.5);
  const { scene, framing } = sceneAround(rng, {
    toward,
    up,
    extent,
    subject: 1.3,
    support,
    restOn: sides,
    sides,
    setting: options.setting,
    toneMapping: options.look?.toneMapping,
    skin: options.look?.skin,
    maxTiltDeg: 20,
  });
  const look = options.look ?? puzzleLook(rng, COLOUR_HEX, WHITE);
  return { ...scene, stickers: look.stickers, stickerLook: look.stickerLook, body: look.body, seed, stateKind: kind, face, framing: { ...framing, rollDeg } };
}
