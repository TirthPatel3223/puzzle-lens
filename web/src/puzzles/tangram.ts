import meshUrl from '../../../shared/meshes/tangram-cube-extreme.bin?url';
import type { Decoded, Driver, Solution } from '../app';
import { puzzleApi } from '../api';
import { Palette } from '../palette';
import { CUT_S, FACE_COLORS } from '../vendor/tangram/config';
import { createModel, moveAngle } from '../vendor/tangram/model';
import { type Move, formatMove } from '../vendor/tangram/moves';
import { FACE_IDS, FACE_NORMALS } from '../vendor/tangram/pieces';
import { PuzzleState } from '../vendor/tangram/state';
import { type Vec3, add, cross, dot, normalize, scale, sub } from '../vendor/puzzle/vec';
import type { ViewPreset } from '../vendor/render/scene';
import { GLOSSY, type Tween, turnTween } from '../view3d';
import { NOT_YET, type PositionDecode, type PositionScan, positionDecoded, positionReading } from './common';

/**
 * The Tangram Cube Extreme. Everything is in the core's frame (the solver's and the 3D simulator's): one
 * orientation per piece (45), and one value per sticker position (120: a colour, or 6 for none).
 */

const MODEL = createModel('extreme', CUT_S);
const api = puzzleApi('tangram-cube-extreme');
const palette = new Palette(FACE_IDS.map((f) => FACE_COLORS[f]), ['orange', 'red', 'yellow', 'white', 'green', 'blue']);
const NORMALS = FACE_IDS.map((f) => FACE_NORMALS[f]);
const T: Vec3 = [1, 1, 1];
/** Every face has one turning corner (T or B) and its photo is turned to put it at the bottom-right. */
const end = (n: Vec3) => (dot(n, T) > 0 ? 'T' : 'B');
const faceUp = (n: Vec3): Vec3 => {
  const w = sub(end(n) === 'T' ? T : scale(T, -1), n);
  return cross(n, scale(add(w, cross(n, w)), 0.5));
};

interface TangramDecode extends PositionDecode {
  readonly orient: number[] | null;
}

function stateOf(orient: readonly number[]): PuzzleState {
  const s = PuzzleState.solved(MODEL);
  s.orient.set(orient);
  return s;
}

const matrices = (s: PuzzleState) => MODEL.pieces.map((_, i) => s.pieceMatrix(i));

function decoded(d: TangramDecode): Decoded {
  return {
    ...positionDecoded(d, d.orient && matrices(stateOf(d.orient))),
    verdict: d.legal ? { kind: 'good', text: 'Yes: every piece is there once, and moves can reach this state.' } : { kind: 'bad', text: NOT_YET },
    solvable: d.legal && !!d.orient,
    text: d.orient?.join(' ') ?? '',
    solverInput: { orient: d.orient },
  };
}

const decode = async (values: readonly number[]) => decoded(await api.post<TangramDecode>('decode', { observation: values }));

const WHERE: Record<string, string> = {
  U: 'the orange-yellow-green corner (T)',
  D: 'the red-white-blue corner (B)',
  F: 'the edge with the orange-white middle piece',
  R: 'the edge with the yellow-blue middle piece',
  L: 'the edge with the red-green middle piece',
};

function describe(m: Move): string {
  if (m.axis === 'F' || m.axis === 'R' || m.axis === 'L') return `Flip ${WHERE[m.axis]} half a turn (180°)`;
  const n = Math.abs(m.amount);
  return `Turn ${WHERE[m.axis]} ${n === 1 ? 'one step (60°)' : `${n} steps (${60 * n}°)`} ${m.amount > 0 ? 'clockwise' : 'counterclockwise'}, seen from that corner`;
}

const ROWS: ViewPreset['rows'] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]];

export const tangram: Driver = {
  id: 'tangram-cube-extreme',
  title: 'Tangram Cube Extreme',
  api,
  palette,
  mesh: meshUrl,
  badge: 1.75,
  look: {
    ...GLOSSY,
    body: { color: '#141416', roughness: 0.5, metalness: 0, clearcoat: 0.2, clearcoatRoughness: 0.45 },
    sticker: { roughness: 0.42, metalness: 0, clearcoat: 0.25, clearcoatRoughness: 0.3 },
  },
  faces: NORMALS.map((normal) => ({ normal, up: faceUp(normal) })),
  views: {
    corner: { rows: ROWS, azimuth: 45, elevation: 28 },
    face: { rows: ROWS, azimuth: 0, elevation: 0 },
    edge: { rows: [[0, -1, 0], [0, 0, 1], [-1, 0, 0]], azimuth: 0, elevation: 45 },
  },
  viewTitles: { corner: 'The orange-yellow-green turning corner towards you, green on top', face: 'The orange face straight on, green on top', edge: 'The L flip edge towards you' },
  photos: {
    instructions: `<ol class="steps-list">
      <li><b>One photo of each face, straight on</b>, whatever shape the puzzle is in: square the camera to the face's flat stickers.</li>
      <li><b>Pieces that stick out are fine.</b> A piece a 60° turn has tilted out is seen at an angle in two photos; do not photograph corner-on.</li>
      <li><b>Any order, any way up.</b> Each face's turning corner (a corner piece that only twists in place) tells which way up it is.</li>
      <li><b>Even light</b>, no strong glare, and fingers off the face.</li></ol>`,
    markCorner: 2,
    markTitle: "The face's turning corner",
    maxUnsure: 6,
    signature: (c) => c.reading?.labels,
    sameAs: (c, taken) => {
      const l = c.reading?.labels;
      return l ? taken.findIndex((t) => Array.isArray(t) && t.filter((v, i) => v === l[i]).length >= 26) : -1;
    },
  },
  legend: '<span><i class="lg lg--diamond"></i>sticker turned out of the face</span>',
  doubt: 0.85,
  fromScan(scan) {
    const s = scan as PositionScan<TangramDecode>;
    return {
      reading: positionReading(s, (f) => `${palette.nameOf(f)} face (${FACE_IDS[f]}) · ${end(NORMALS[f])} corner`, 'Sticker turned out of this face'),
      decoded: decoded(s.decode),
    };
  },
  decode,
  typed: {
    title: 'Or type the moves',
    note: "Moves from solved in the 3D simulator's notation (U D: 60° steps at the turning corners; F R L: flips), to check that state or solve it.",
    placeholder: "U2 F D' R U L …",
    async load(text) {
      const r = await api.post<{ observation: number[] }>('from-moves', { moves: text });
      return { reading: { values: r.observation, cards: [] }, decoded: await decode(r.observation) };
    },
  },
  async solve(d) {
    const r = await api.post<{ moves: { axis: Move['axis']; amount: number; token: string }[]; turns: number; steps: number; seconds: number }>('solve', d.solverInput);
    const s = stateOf((d.solverInput as { orient: number[] }).orient);
    const sol: Solution = { tokens: [], words: [], frames: [matrices(s)], moving: [], solved: false, summary: '', ms: [], tweens: [] };
    for (const m of r.moves) {
      (sol.moving as number[][]).push(s.movingPieces(m));
      const def = MODEL.axes[m.axis];
      (sol.tweens as Tween[]).push(turnTween(def.rotAxis, moveAngle(def, m.amount)));
      (sol.ms as number[]).push(616);
      s.apply(m);
      (sol.frames as unknown[]).push(matrices(s));
      (sol.tokens as string[]).push(formatMove(m));
      (sol.words as string[]).push(describe(m));
    }
    return { ...sol, solved: s.isSolved(), summary: `${r.turns} moves (${r.steps} steps of 60° or flips), found in ${r.seconds.toFixed(1)} s and checked on the scanner's model and this 3D model.` };
  },
  hold: () => ({
    html: `<p><b>The orange-yellow-green corner up</b>, whatever shape the puzzle is in. The moves are named by pieces that never leave their place:</p>
      <ul class="steps-list"><li><b>U</b>: ${WHERE.U}; <b>D</b>: ${WHERE.D}. One step is 60° clockwise seen from that corner; ′ is counterclockwise; U2 is two steps.</li>
      <li><b>F</b>, <b>R</b>, <b>L</b>: ${WHERE.F}, ${WHERE.R}, ${WHERE.L}. A flip turns that edge's slab half a turn.</li></ul>`,
    view: 'corner',
    badges: (
      [['U', [1, 1, 1]], ['D', [-1, -1, -1]], ['F', [1, -1, 0]], ['R', [0, 1, -1]], ['L', [-1, 0, 1]]] as const
    ).map(([text, at]) => ({ text, at: scale(normalize(at), 1.9) })),
  }),
};
