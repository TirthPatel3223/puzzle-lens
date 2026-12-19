import { COLOUR_HEX, COLOUR_NAMES, EMPTY, FACE_MIN_COS, FACE_VIEWS, LAYOUT, MODEL, observe, posesOf } from '../../curvy/model';
import { type EdgeName } from '../../vendor/curvy/geometry';
import { type AppliedTurn, type Notated, formatTurn, invertTurn, resolveTurn } from '../../vendor/curvy/notation';
import { generateCurvyScramble } from '../../vendor/curvy/scramble';
import { CurvyState } from '../../vendor/curvy/state';
import { type Vec3, dot } from '../../vendor/puzzle/vec';
import type { ViewPreset } from '../../vendor/render/scene';
import { Palette } from '../palette';
import type { SolutionMove } from './api';

/**
 * The Curvy Copter Plus as the app talks about it: colours, faces, the notation in words, practice scrambles,
 * each face's drawing, and the views of the 3D model.
 *
 * Frame. Everything is in the fixed frame of the core, the solver's and the 3D simulator's: the 12 edge pieces
 * never leave their slots, so they say where everything is, whatever shape the puzzle is in.
 */

export { COLOUR_HEX, COLOUR_NAMES, EMPTY };
/** Text colour that reads on each colour (white yellow green blue red orange). */
export const COLOUR_INK: readonly string[] = ['#1a202c', '#1a202c', '#ffffff', '#ffffff', '#ffffff', '#1a202c'];
export const PALETTE = new Palette(COLOUR_HEX, COLOUR_NAMES, COLOUR_INK);

export const colourWord = (c: number): string => (c === EMPTY ? 'no sticker' : c >= 0 && c < 6 ? PALETTE.nameOf(c) : '?');
/** Face i (U D F B R L) by its solved colour as the cube in hand shows it. */
export const faceName = (i: number): string => `${PALETTE.nameOf(i)} face`;

/** The colours of the edge piece in a slot (it never leaves it): "white-green". */
const EDGE_COLOURS: Readonly<Record<string, readonly number[]>> = Object.fromEntries(
  LAYOUT.pieces.filter((p) => LAYOUT.kinds[p.kind].name === 'edge').map((p) => [p.slot, p.colours]),
);
export const edgeWords = (edge: string): string => `the ${(EDGE_COLOURS[edge] ?? []).map((c) => PALETTE.nameOf(c)).join('-')} edge`;

/** A solution move from the server as the engine's exact turn. */
export function appliedTurn(m: SolutionMove): AppliedTurn {
  const stop = m.token.endsWith('+') || m.token.endsWith('-');
  const angle = (m.angle * Math.PI) / 180;
  const dir: 1 | -1 = stop ? (m.token.endsWith('+') ? 1 : -1) : angle < 0 ? 1 : -1;
  return { edge: m.edge as EdgeName, kind: stop ? 'stop' : 'half', dir, angle, c: m.cos, s: m.sin };
}

export const moveToken = (t: Notated): string => formatTurn(t);

/** A move in words: "The white-green edge (UF): a half turn" / "… clockwise to its next stop (70.5°)". */
export function describeMove(t: AppliedTurn): string {
  const deg = Math.abs((t.angle * 180) / Math.PI);
  const what = `${edgeWords(t.edge)} (${t.edge})`;
  const text = t.kind === 'half'
    ? `Turn ${what} half a turn (180°)`
    : `Turn ${what} ${t.dir > 0 ? 'clockwise' : 'anticlockwise'} to its next stop (${deg.toFixed(1)}°), seen from outside, looking at the edge`;
  return PALETTE.say(text[0].toUpperCase() + text.slice(1));
}

export function linesOf(tokens: readonly string[], per = 8): string[] {
  const lines: string[] = [];
  for (let i = 0; i < tokens.length; i += per) lines.push(tokens.slice(i, i + per).join(' '));
  return lines;
}

/**
 * A practice scramble a person can follow by hand: half turns, a few of the combos and triangle splits that
 * come back flush, then (for a jumbled one) the shape shift and some free jumbling moves.
 */
export function practiceScramble(rng: () => number, jumbled = true): { turns: AppliedTurn[]; truth: CurvyState; poses: number[] } {
  const s = generateCurvyScramble(MODEL, rng, jumbled
    ? { halfTurns: 14, comboRounds: 2, splitRounds: 1, jumbles: 0, shapeShifts: 1, freeJumbles: 4 }
    : { halfTurns: 16, comboRounds: 3, splitRounds: 2, jumbles: 0, shapeShifts: 0, freeJumbles: 0 });
  return { turns: s.turns, truth: s.state, poses: posesOf(s.state) };
}

export const undoTurns = (turns: readonly AppliedTurn[]): AppliedTurn[] => [...turns].reverse().map(invertTurn);

export function stateAfter(turns: readonly AppliedTurn[], from: CurvyState): CurvyState {
  const s = from.clone();
  for (const t of turns) s.apply(t, false);
  return s;
}

/**
 * Replay a solution on this page's engine: every move must be what its token resolves to there (the same exact
 * angle), and the end must have one colour per face. Returns null if it does, or what went wrong.
 */
export function replayProblem(turns: readonly AppliedTurn[], from: CurvyState): string | null {
  const s = from.clone();
  for (let k = 0; k < turns.length; k++) {
    const t = turns[k];
    const r = resolveTurn(s, t);
    if (!r.ok) return `move ${k + 1} (${formatTurn(t)}) is blocked on the 3D model`;
    if (Math.abs(r.turn.angle - t.angle) > 1e-6) return `move ${k + 1} (${formatTurn(t)}) turns by another angle on the 3D model`;
    s.apply(t, false);
  }
  return s.isColourSolved() ? null : 'the 3D model does not end solved';
}

export const observePoses = (poses: readonly number[]): number[] => Array.from(observe(poses));

export function countDifferences(a: readonly number[], b: readonly number[]): number {
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
}

// ------------------------------------------------------------------------------------------ faces

export interface FacePosition {
  readonly position: number;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly flat: boolean;
  readonly outline: readonly (readonly [number, number])[];
}

const inFrame = (f: (typeof FACE_VIEWS)[number], p: Vec3): Vec3 => [dot(p, f.right), dot(p, f.up), dot(p, f.normal) - 1];

/** Per face (U D F B R L): the 160 positions its photo reads, as a straight-on drawing shows them, back to front. */
export const FACE_POSITIONS: readonly (readonly FacePosition[])[] = FACE_VIEWS.map((f) =>
  LAYOUT.positions
    .map((p, i) => ({ p, i }))
    .filter(({ p }) => dot(p.normal, f.normal) >= FACE_MIN_COS)
    .map(({ p, i }) => {
      const [x, y, z] = inFrame(f, p.centre);
      return { position: i, x, y, z, flat: dot(p.normal, f.normal) > 0.999, outline: p.polygon.map((v) => inFrame(f, v).slice(0, 2) as [number, number]) };
    })
    .sort((a, b) => a.z - b.z),
);

// ------------------------------------------------------------------------------------------ views

const IDENTITY_ROWS: ViewPreset['rows'] = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

/** The simulator's views (white on top, green in front), and one straight at each face. */
export const MODEL_VIEWS: Readonly<Record<string, ViewPreset>> = {
  corner: { rows: IDENTITY_ROWS, azimuth: 45, elevation: 28 },
  face: { rows: IDENTITY_ROWS, azimuth: 0, elevation: 0 },
  edge: { rows: IDENTITY_ROWS, azimuth: 0, elevation: 45 },
  ...Object.fromEntries(FACE_VIEWS.map((f, i) => [`face-${i}`, { rows: [[...f.right], [...f.up], [...f.normal]], azimuth: -14, elevation: 16 } as ViewPreset])),
};

export { CurvyState, LAYOUT, MODEL };
