import { FACES, FACE_COUNT } from '../../vendor/megaminx/geometry';
import { type Vec3, dot } from '../../vendor/megaminx/lib/vec';
import { scrambleMoves } from '../../vendor/megaminx/scramble';
import { MegaminxState } from '../../vendor/megaminx/state';
import { COLOUR_HEX, FACE_VIEWS, LAYOUT, WHITE, poseFor } from '../../megaminx/model';
import { type PuzzleLook, type Rng, type SceneSpec, type Setting, chance, clamp, gauss, puzzleLook, rotateAbout, sceneAround, shuffled, uni } from '../common/random';

/**
 * What one synthetic photo of the Megaminx looks like: a state, and a camera roughly face-on to one of the twelve
 * faces, rolled any way (often with a corner of the face straight up or down) and tilted a little. All plain
 * numbers drawn from a seeded stream; scene.ts only applies them.
 *
 * States are scrambles, nearly solved puzzles, and *rearranged* ones: every edge and corner in a random slot of
 * its kind, turned any way. Most of those cannot be reached by turning faces, which is the point: every position
 * shows every colour independently of its neighbours, so the reader learns to look, not to guess.
 */

export type StateKind = 'scramble' | 'rearranged' | 'near-solved' | 'solved';

/** The pose (rotation group element) of every piece: 62 numbers, the engine's state without its core. */
export type Poses = number[];

export function posesOf(state: MegaminxState): Poses {
  return LAYOUT.pieces.map((_, i) => state.poseIndex(i));
}

/** Any edge in any edge slot and any corner in any corner slot, each turned any of its ways; centres stay. */
export function rearranged(rng: Rng): Poses {
  const poses: Poses = LAYOUT.pieces.map(() => 0);
  for (const kind of [1, 2]) {
    const pieces = LAYOUT.pieces.flatMap((p, i) => (p.kind === kind ? [i] : []));
    const slots = shuffled(rng, pieces.length).map((j) => pieces[j]);
    const turns = kind === 1 ? 2 : 3;
    pieces.forEach((piece, j) => {
      poses[piece] = poseFor(piece, slots[j], Math.floor(rng() * turns));
    });
  }
  return poses;
}

export function randomState(rng: Rng): { poses: Poses; kind: StateKind } {
  const r = rng();
  if (r < 0.03) return { poses: LAYOUT.pieces.map(() => 0), kind: 'solved' };
  if (r < 0.38) return { poses: rearranged(rng), kind: 'rearranged' };
  const s = MegaminxState.solved();
  if (r < 0.9) {
    // From a few turns to fully mixed (the simulator's scramble is 70 turns; 30 already mixes it).
    const n = chance(rng, 0.25) ? 1 + Math.floor(rng() * 12) : 12 + Math.floor(rng() * 70);
    for (const m of scrambleMoves(rng, Math.ceil(n / 10)).slice(0, n)) s.apply(m);
    return { poses: posesOf(s), kind: 'scramble' };
  }
  for (const m of scrambleMoves(rng, 1).slice(0, 1 + Math.floor(rng() * 3))) s.apply(m);
  return { poses: posesOf(s), kind: 'near-solved' };
}

export interface MegaminxSpec extends SceneSpec, PuzzleLook {
  readonly seed: number;
  readonly stateKind: StateKind | 'scan';
  /** The face photographed (index into FACE_VIEWS). */
  readonly face: number;
  /** Stickerless (coloured plastic, a thin black line between pieces) rather than stickers on black plastic. */
  readonly stickerless: boolean;
  readonly framing: { readonly tiltDeg: number; readonly rollDeg: number; readonly fill: number; readonly distance: number };
}

export interface MegaminxOptions {
  readonly face?: number;
  readonly setting?: Setting;
  /** The puzzle's own look and the camera's tone curve, shared by the shots of a scan. */
  readonly look?: PuzzleLook & Partial<Pick<SceneSpec, 'toneMapping' | 'skin'>> & { stickerless: boolean };
}

/** The dodecahedron's twenty corners. */
const VERTICES: Vec3[] = (() => {
  const out: Vec3[] = [];
  for (const f of LAYOUT.faces) for (const v of f.vertices) if (!out.some((w) => Math.hypot(w[0] - v[0], w[1] - v[1], w[2] - v[2]) < 1e-4)) out.push(v);
  return out;
})();

export function megaminxLook(rng: Rng): PuzzleLook & { stickerless: boolean } {
  return { ...puzzleLook(rng, COLOUR_HEX, WHITE), stickerless: chance(rng, 0.3) };
}

export function megaminxSpec(seed: number, rng: Rng, kind: MegaminxSpec['stateKind'], options: MegaminxOptions = {}): MegaminxSpec {
  const drawnFace = Math.floor(rng() * FACE_COUNT);
  const face = options.face ?? drawnFace;
  const view = FACE_VIEWS[face];
  const toward = view.normal;
  // Often a corner of the face straight up (or down), as people hold it; otherwise any way.
  const square = chance(rng, 0.5);
  const rollDeg = square ? 36 * Math.floor(rng() * 10) + clamp(gauss(rng) * 7, -20, 20) : uni(rng, 0, 360);
  const v0 = view.vertices[0];
  const up0: Vec3 = [v0[0] - toward[0], v0[1] - toward[1], v0[2] - toward[2]];
  const len = Math.hypot(...up0);
  const up = rotateAbout([up0[0] / len, up0[1] / len, up0[2] / len], toward, (rollDeg * Math.PI) / 180);
  const support = (n: Vec3) => Math.max(...VERTICES.map((p) => -dot(n, p)));
  // Round the side: the five faces next to this one (it may rest on them, or be held by them).
  const sides = FACES.map((f) => f.n).filter((n) => Math.abs(dot(n, toward)) < 0.5);
  const { scene, framing } = sceneAround(rng, {
    toward,
    up,
    extent: 1.3,
    subject: 1.32,
    support,
    restOn: sides,
    sides,
    setting: options.setting,
    toneMapping: options.look?.toneMapping,
    skin: options.look?.skin,
    maxTiltDeg: 20,
  });
  const look = options.look ?? megaminxLook(rng);
  return {
    ...scene,
    stickers: look.stickers,
    stickerLook: look.stickerLook,
    body: look.body,
    stickerless: look.stickerless,
    seed,
    stateKind: kind,
    face,
    framing: { ...framing, rollDeg },
  };
}
