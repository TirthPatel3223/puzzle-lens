import * as THREE from 'three';
import meshUrl from '../../../shared/meshes/maltese-gear-cube.bin?url';
import type { Decoded, Driver, Mark, Solution } from '../app';
import { puzzleApi } from '../api';
import { type ColoursInfo, Palette } from '../palette';
import { COLORS } from '../vendor/maltese/config';
import { FACES, FACE_NORMAL, type Face } from '../vendor/maltese/geometry';
import { CUBE_GROUP, PIECES } from '../vendor/maltese/model';
import { GEAR_SPIN_PER_QUARTER, QUARTER, RING_RATIO } from '../vendor/maltese/moves';
import { normalizeAmount } from '../vendor/maltese/notation';
import { MalteseState } from '../vendor/maltese/state';
import { scale } from '../vendor/puzzle/vec';
import { GLOSSY } from '../view3d';
import type { ViewPreset } from '../vendor/render/scene';
import { NOT_YET, numbers } from './common';

/**
 * The Maltese Gear Cube. Each face is a 4×4 grid of cells (stars at the corners, the centre's four cells, two
 * cells of each edge) and 4 gears; the values are 96 cell colours, 24 gear colours and 24 gear quarter turns,
 * faces in FACES order (U D F B L R). A scan is in the frame it was photographed in (photo 1 is F); the solver
 * holds the cube its own way (blue up, yellow in front, purple left): its U, L, F are the engine's B, R, D.
 */

const api = puzzleApi('maltese-gear-cube');
const NAMES = ['white', 'yellow', 'green', 'blue', 'red', 'purple'];
const palette = new Palette(FACES.map((f) => COLORS[f]), NAMES);

interface Observation {
  cells: number[];
  gearColour: number[];
  gearQuarter: number[];
}

interface MalteseDecode {
  readonly observation: Observation | null;
  readonly rotation: number;
  readonly slot: number[] | null;
  readonly ori: number[] | null;
  readonly state144: number[] | null;
  readonly legal: boolean;
  readonly problems: { message: string; cells: number[]; gears: number[] }[];
  readonly corrections: { kind: 'cell' | 'gearColour' | 'gearQuarter'; index: number }[];
  readonly cellConfidence: number[];
  readonly gearConfidence: number[];
}

interface MalteseScan {
  readonly seconds: number;
  readonly observation: Observation | null;
  readonly decode: MalteseDecode;
  readonly colours: ColoursInfo;
  readonly alternatives: ColoursInfo[];
  readonly arrangement: { readonly doubtful: boolean };
  readonly reading: Record<'cells' | 'cellProb' | 'gearColour' | 'gearColourProb' | 'gearQuarter' | 'gearQuarterProb', number[]>;
  readonly faces: { shot: number; name: string; face: Face; solvedColour: string; holdPosition: string; flat: string }[];
}

const flat = (o: Observation) => [...o.cells, ...o.gearColour, ...o.gearQuarter];
const GEAR = 96;
const QUARTER_AT = 120;
const matrices = (s: MalteseState) => PIECES.map((p) => s.matrix(p.id));

function decoded(d: MalteseDecode): Decoded {
  const offset = { cell: 0, gearColour: GEAR, gearQuarter: QUARTER_AT };
  return {
    verdict: d.legal ? { kind: 'good', text: 'Yes: every piece is there once, and moves can reach this arrangement.' } : { kind: 'bad', text: NOT_YET },
    solvable: d.legal && !!d.state144,
    problems: d.problems.map((p) => ({ message: p.message, values: [...p.cells, ...p.gears.flatMap((g) => [GEAR + g, QUARTER_AT + g])] })),
    changed: d.corrections.map((c) => offset[c.kind] + c.index),
    confidence: [...d.cellConfidence, ...d.gearConfidence, ...d.gearConfidence],
    // The decoder's poses are in the solver's frame; shown as the cube was held.
    matrices: d.slot && d.ori ? matrices(MalteseState.fromPoses(d.slot, d.ori).rotated(CUBE_GROUP.inv(d.rotation))) : null,
    text: d.state144?.join(' ') ?? '',
    solverInput: { state144: d.state144, slot: d.slot, ori: d.ori },
  };
}

async function decode(v: readonly number[]): Promise<Decoded> {
  return decoded(await api.post<MalteseDecode>('decode', { cells: v.slice(0, GEAR), gearColour: v.slice(GEAR, QUARTER_AT), gearQuarter: v.slice(QUARTER_AT) }));
}

/** Where each cell and gear is on a flattened photo (face units: x right, y up, the photo shows ±1.15). */
const S = 0.43, E = 0.93, P = 0.085, C = 0.07;
const CELL_AT: Record<number, [number, number]> = {
  0: [-S, S], 3: [S, S], 12: [-S, -S], 15: [S, -S], 1: [-P, E], 2: [P, E], 13: [-P, -E], 14: [P, -E],
  4: [-E, P], 8: [-E, -P], 7: [E, P], 11: [E, -P], 5: [-C, C], 6: [C, C], 9: [-C, -C], 10: [C, -C],
};
const GEAR_OUT: [number, number][] = [[0, 1], [1, 0], [0, -1], [-1, 0]];
const fx = (x: number) => (x + 1.15) / 2.3;
const fy = (y: number) => (1.15 - y) / 2.3;

function faceMarks(f: number, read: MalteseScan['reading']): Mark[] {
  const marks: Mark[] = [];
  for (let c = 0; c < 16; c++) {
    const [x, y] = CELL_AT[c];
    const i = 16 * f + c;
    const star = [0, 3, 12, 15].includes(c);
    const centre = [5, 6, 9, 10].includes(c);
    marks.push({ i, x: fx(x), y: fy(y), r: star ? 0.048 : 0.023, label: star ? 'Corner star' : centre ? 'Centre' : 'Edge sticker', read: read.cells[i], readProb: read.cellProb[i] });
  }
  for (let p = 0; p < 4; p++) {
    const g = 4 * f + p;
    const [ox, oy] = GEAR_OUT[p];
    marks.push({
      i: GEAR + g, q: QUARTER_AT + g, x: fx(ox * 0.42), y: fy(oy * 0.42), r: 0.043, label: 'Gear', read: read.gearColour[g], readProb: Math.min(read.gearColourProb[g], read.gearQuarterProb[g]),
      // Its long teeth point at the cube edge when flush; each quarter turns them counterclockwise.
      dir: (q) => {
        let [x, y] = GEAR_OUT[p];
        for (let k = 0; k < (q & 3); k++) [x, y] = [-y, x];
        return [x, y];
      },
    });
  }
  return marks;
}

const SOLVER_FACE: Record<string, Face> = { U: 'B', L: 'R', F: 'D' };
const SOLVER_WORDS: Record<string, string> = { U: 'Top (blue) face', L: 'Left (purple) face', F: 'Front (yellow) face' };
const ROWS: ViewPreset['rows'] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const SOLVER_ROWS: ViewPreset['rows'] = [[-1, 0, 0], [0, 0, -1], [0, -1, 0]];

/** The real mechanism: the face turns, its ring follows at half the angle, and the ring's gears spin 270° per quarter. */
function tween(s: MalteseState, face: Face, amount: number) {
  const inLayer = new Set(s.movingParts(face).layer);
  const axis = new THREE.Vector3(...FACE_NORMAL[face]);
  const Z = new THREE.Vector3(0, 0, 1);
  const spin = new THREE.Quaternion();
  return (piece: number, t: number, from: THREE.Quaternion, out: THREE.Quaternion) => {
    const angle = QUARTER * amount * t;
    out.setFromAxisAngle(axis, inLayer.has(piece) ? angle : angle * RING_RATIO).multiply(from);
    if (!inLayer.has(piece) && PIECES[piece].kind === 'gear') out.multiply(spin.setFromAxisAngle(Z, (Math.PI / 2) * GEAR_SPIN_PER_QUARTER * amount * t));
  };
}

export const maltese: Driver = {
  id: 'maltese-gear-cube',
  title: 'Maltese Gear Cube',
  api,
  palette,
  mesh: meshUrl,
  badge: 1.62,
  // As the 3D simulator: the stickers sit 0.05 mm above the plastic (an offset stops them flickering), and only
  // the plastic of the layer about to turn is tinted (its ring fainter), so the colours stay true.
  look: { ...GLOSSY, sticker: { ...GLOSSY.sticker, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }, lit: { colour: '#3b82f6', strong: 0.42, faint: 0.16, stickers: false } },
  faces: FACES.map((f) => ({ normal: FACE_NORMAL[f] })),
  views: { corner: { rows: ROWS, azimuth: 45, elevation: 28 }, face: { rows: ROWS, azimuth: 0, elevation: 0 }, edge: { rows: ROWS, azimuth: 0, elevation: 45 } },
  viewTitles: { corner: 'The top-front-right corner towards you', face: 'Straight at the front', edge: 'The top-front edge towards you' },
  photos: {
    instructions: `<ol class="steps-list">
      <li><b>One photo of each face</b>, square-on, the face filling most of the picture with its edges in view.</li>
      <li><b>Any order, any way up.</b> The cube can rest on a table or be held; keep fingers off the face's edges.</li>
      <li><b>Even light.</b> Avoid strong glare on the stickers.</li></ol>`,
    markCorner: 0,
    markTitle: "The face's top-left corner as the photo shows it",
    maxUnsure: 4,
    signature: (c) => c.reading?.cellTurns?.[0],
    // The same face, held any way up: 13 of its 16 cells read the same in one of its four turns.
    sameAs: (c, taken) =>
      taken.findIndex((t) => Array.isArray(t) && (c.reading?.cellTurns ?? []).some((cells) => cells.filter((v, i) => v === t[i]).length >= 13)),
  },
  legend: '<span><i class="lg lg--arrow"></i>gear: long teeth point here</span>',
  doubt: 0.9,
  fromScan(scan) {
    const s = scan as MalteseScan;
    const values = s.observation ? flat(s.observation) : [...s.reading.cells, ...s.reading.gearColour, ...s.reading.gearQuarter];
    const cards = s.faces.map((p) => {
      const f = FACES.indexOf(p.face);
      return { title: `Photo ${p.shot + 1}`, file: p.name, photo: p.flat, face: f, marks: faceMarks(f, s.reading),
        chip: { text: `${p.solvedColour} face · ${p.holdPosition} when solving`, colour: NAMES.indexOf(p.solvedColour) } };
    });
    return {
      reading: { values, cards, scan: { seconds: s.seconds, colours: s.colours, alternatives: s.alternatives, doubtful: s.arrangement.doubtful } },
      decoded: decoded(s.decode),
    };
  },
  decode,
  typed: {
    title: 'Or paste a 144 array',
    note: "The solver's array (96 stickers, 24 gear colours, 24 gear turns), to check it on the 3D model or solve it.",
    placeholder: '4 4 4 0 3 4 2 1 …',
    async load(text) {
      const d = await api.post<MalteseDecode>('from-array', { state144: numbers(text, 144, 'The array') });
      return { reading: { values: d.observation ? flat(d.observation) : [], cards: [] }, decoded: decoded(d) };
    },
  },
  async solve(d) {
    const input = d.solverInput as { state144: number[]; slot: number[]; ori: number[] };
    const r = await api.post<{ word: string; engineMoves: { face: Face; amount: number }[]; quarterTurns: number; faceTurns: number; seconds: number }>('solve', { state144: input.state144 });
    const s = MalteseState.fromPoses(input.slot, input.ori);
    const tokens = r.word.split(/\s+/).filter(Boolean);
    const tweens: ReturnType<typeof tween>[] = [];
    const sol: Solution = { tokens, words: [], frames: [matrices(s)], moving: [], faint: [], solved: false, summary: '', ms: [], tweens };
    tokens.forEach((tok, k) => {
      const m = { face: r.engineMoves[k].face, amount: normalizeAmount(r.engineMoves[k].amount) };
      if (SOLVER_FACE[tok[0]] !== m.face) throw new Error('The solution could not be put on the 3D model (the move names disagree).');
      const { layer, ring } = s.movingParts(m.face);
      (sol.moving as number[][]).push([...layer, ...ring]);
      (sol.faint as number[][]).push(ring);
      // A quarter turn takes 450 ms; longer moves a little longer (as the simulator).
      (sol.ms as number[]).push(450 * (0.7 + 0.3 * Math.abs(m.amount)));
      tweens.push(tween(s, m.face, m.amount));
      s.apply(m);
      (sol.frames as unknown[]).push(matrices(s));
      const n = parseInt(tok.replace(/\D/g, '') || '1', 10);
      (sol.words as string[]).push(`${SOLVER_WORDS[tok[0]]}: ${n === 1 ? 'a quarter turn' : `${n} quarter turns`} ${tok.includes("'") ? 'counterclockwise' : 'clockwise'}`);
    });
    return { ...sol, solved: s.isSolved(), summary: `${r.quarterTurns} quarter turns (${r.faceTurns} face turns), found in ${r.seconds.toFixed(1)} s and checked on the solver's model and this 3D model.` };
  },
  hold: () => ({
    html: '<p><b>Blue on top, yellow in front, purple on the left</b> (the white-green-red corner at the back, bottom, right). U, L, F turn the top, left and front faces; a number repeats the quarter turn, ′ means counterclockwise.</p>',
    view: 'solver',
    views: {
      solver: { rows: SOLVER_ROWS, azimuth: -34, elevation: 26 },
      corner: { rows: SOLVER_ROWS, azimuth: 45, elevation: 28 },
      face: { rows: SOLVER_ROWS, azimuth: 0, elevation: 0 },
      edge: { rows: SOLVER_ROWS, azimuth: 0, elevation: 45 },
    },
    badges: (['U', 'L', 'F'] as const).map((l) => ({ text: l, at: scale(FACE_NORMAL[SOLVER_FACE[l]], 1.62), title: SOLVER_WORDS[l] })),
  }),
};
