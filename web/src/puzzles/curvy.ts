import { denominator, faces, kinds, pieces, poses } from '../../../shared/curvy/layout.json';
import meshUrl from '../../../shared/meshes/curvy-copter-plus.bin?url';
import type { Decoded, Driver, Solution } from '../app';
import { puzzleApi } from '../api';
import { Palette } from '../palette';
import { COLORS } from '../vendor/curvy/config';
import { EDGE_AXIS, type EdgeName, FACES, FACE_NORMAL } from '../vendor/curvy/geometry';
import { type AppliedTurn, formatTurn } from '../vendor/curvy/notation';
import { buildModel } from '../vendor/curvy/pieces';
import { CurvyState } from '../vendor/curvy/state';
import { type Mat3, type Vec3, add, mat3Mul, mat3Transpose, normalize, scale } from '../vendor/puzzle/vec';
import type { ViewPreset } from '../vendor/render/scene';
import { GLOSSY, type Tween, turnTween } from '../view3d';
import { NOT_YET, type PositionDecode, type PositionScan, numbers, positionDecoded, positionReading } from './common';

/**
 * The Curvy Copter Plus. Everything is in the core's frame: the 12 edge pieces never leave their slots, so they
 * say where everything is, whatever shape the puzzle is in. A state is one pose per piece (68 numbers, the
 * solver's numbering in shared/curvy/layout.json); an observation one value per sticker position (696).
 */

const MODEL = buildModel('plus');
const api = puzzleApi('curvy-copter-plus');
const palette = new Palette(FACES.map((f) => COLORS[f]), ['white', 'yellow', 'green', 'blue', 'red', 'orange']);

interface CurvyDecode extends PositionDecode {
  readonly poses: number[] | null;
  readonly cubeShape: boolean;
  readonly checked: string;
}

/** The engine state for a pose per piece: a piece's world matrix is its pose's rotation. */
function stateOf(p: readonly number[]): CurvyState {
  const s = CurvyState.solved(MODEL);
  p.forEach((x, i) => {
    const r = poses[x].rotation.map((v) => v / denominator) as unknown as Mat3;
    s.orient[i] = MODEL.table.intern(mat3Mul(r, mat3Transpose(MODEL.pieces[i].home)));
  });
  return new CurvyState(MODEL, s.orient);
}

const matrices = (s: CurvyState) => MODEL.pieces.map((_, i) => s.matrix(i));

function decoded(d: CurvyDecode): Decoded {
  const sure = d.legal && (d.cubeShape || d.checked === 'shape walk');
  return {
    ...positionDecoded(d, d.poses && matrices(stateOf(d.poses))),
    verdict: sure
      ? { kind: 'good', text: d.cubeShape ? 'Yes: every piece is there once, flush in the cube shape, and the corners’ twists add up.' : 'Yes: every piece is there once, and the solver found the way back to the cube shape.' }
      : d.legal
        ? { kind: 'note', text: 'Every piece fits, with nothing overlapping. The puzzle is jumbled, so whether moves can reach this shape is checked by the solver.' }
        : { kind: 'bad', text: NOT_YET },
    solvable: d.legal && !!d.poses,
    text: d.poses?.join(' ') ?? '',
    solverInput: { poses: d.poses },
  };
}

const decode = async (values: readonly number[]) => decoded(await api.post<CurvyDecode>('decode', { observation: values }));

/** The colours of the edge piece in a slot (it never leaves it): "the white-green edge". */
const EDGE_COLOURS = Object.fromEntries(pieces.filter((p) => kinds[p.kind].name === 'edge').map((p) => [p.slot, p.colours]));
const edgeWords = (edge: string) => `the ${(EDGE_COLOURS[edge] ?? []).map((c) => palette.names[c]).join('-')} edge (${edge})`;

function describe(t: AppliedTurn): string {
  if (t.kind === 'half') return `Turn ${edgeWords(t.edge)} half a turn (180°)`;
  return `Turn ${edgeWords(t.edge)} ${t.dir > 0 ? 'clockwise' : 'anticlockwise'} to its next stop (${Math.abs((t.angle * 180) / Math.PI).toFixed(1)}°), looking at the edge from outside`;
}

const ROWS: ViewPreset['rows'] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

export const curvy: Driver = {
  id: 'curvy-copter-plus',
  title: 'Curvy Copter Plus',
  api,
  palette,
  mesh: meshUrl,
  badge: 1.9,
  look: { ...GLOSSY, core: { color: '#0b0b0d', roughness: 0.6, metalness: 0 } },
  faces: faces.map((f) => ({ normal: f.normal as unknown as Vec3, up: f.up as unknown as Vec3 })),
  views: { corner: { rows: ROWS, azimuth: 45, elevation: 28 }, face: { rows: ROWS, azimuth: 0, elevation: 0 }, edge: { rows: ROWS, azimuth: 0, elevation: 45 } },
  viewTitles: { corner: 'White on top, green and red towards you', face: 'The green face straight on, white on top', edge: 'The white-green edge towards you' },
  photos: {
    instructions: `<ol class="steps-list">
      <li><b>One photo of each face, straight on</b>, whatever shape the puzzle is in. Square the camera to the face as its four edge pieces frame it: they stay where they are, even jumbled.</li>
      <li><b>Pieces that stick out are fine.</b> A sticker a jumble has tilted out of a face is read at an angle.</li>
      <li><b>Any order, any way up.</b> The scanner works out which face each photo shows from the edges' colours.</li>
      <li><b>Even light</b>, no strong glare, and fingers off the face.</li></ol>`,
    markCorner: 0,
    markTitle: 'The top edge midpoint',
    maxUnsure: 12,
    signature: (c) => c.reading?.labels,
    sameAs: (c, taken) => {
      const l = c.reading?.labels;
      return l ? taken.findIndex((t) => Array.isArray(t) && t.length === l.length && t.filter((v, i) => v === l[i]).length >= 150) : -1;
    },
  },
  legend: '<span><i class="lg lg--diamond"></i>sticker tilted out of the face</span>',
  doubt: 0.85,
  fromScan(scan) {
    const s = scan as PositionScan<CurvyDecode>;
    return { reading: positionReading(s, (f) => `${palette.names[f]} face (${FACES[f]})`, 'Sticker tilted out of this face by a jumble'), decoded: decoded(s.decode) };
  },
  decode,
  typed: {
    title: 'Or paste a state',
    note: 'The pose of every piece: 68 numbers in the solver’s numbering (Check gives them with “Copy the state”), to check that state or solve it.',
    placeholder: pieces.map((p) => p.homePose).join(' '),
    async load(text) {
      const r = await api.post<{ observation: number[] }>('from-poses', { poses: numbers(text, pieces.length, 'A state') });
      return { reading: { values: r.observation, cards: [] }, decoded: await decode(r.observation) };
    },
  },
  async solve(d) {
    const p = (d.solverInput as { poses: number[] }).poses;
    const r = await api.post<{ moves: { token: string; edge: string; angle: number; cos: number; sin: number }[]; turns: number; shapeMoves: number; seconds: number }>('solve', { poses: p });
    const s = stateOf(p);
    const sol: Solution = { tokens: [], words: [], frames: [matrices(s)], moving: [], solved: false, summary: '', ms: [], tweens: [] };
    for (const m of r.moves) {
      const stop = m.token.endsWith('+') || m.token.endsWith('-');
      const angle = (m.angle * Math.PI) / 180;
      const t: AppliedTurn = { edge: m.edge as EdgeName, kind: stop ? 'stop' : 'half', dir: stop ? (m.token.endsWith('+') ? 1 : -1) : angle < 0 ? 1 : -1, angle, c: m.cos, s: m.sin };
      (sol.moving as number[][]).push(s.movingPieces(t.edge));
      (sol.tweens as Tween[]).push(turnTween(EDGE_AXIS[t.edge], t.angle));
      // A half turn takes 660 ms; a turn to a jumble stop is quicker (as the simulator).
      (sol.ms as number[]).push(660 * (0.45 + 0.55 * Math.min(1, Math.abs(angle) / Math.PI)));
      s.apply(t);
      (sol.frames as unknown[]).push(matrices(s));
      (sol.tokens as string[]).push(formatTurn(t));
      (sol.words as string[]).push(describe(t));
    }
    const shape = r.shapeMoves ? ` (the first ${r.shapeMoves} bring it back to the cube shape)` : '';
    return { ...sol, solved: s.isColourSolved(), summary: `${r.turns} moves${shape}, found in ${r.seconds.toFixed(1)} s and checked on the solver's legality oracle.` };
  },
  hold: () => ({
    html: `<p><b>White on top, green in front</b>, with the edges where the model has them (they never leave their places). Each move turns one edge, named by the two faces it lies between:</p>
      <ul class="steps-list"><li><b>UF</b>: turn that edge half a turn (180°).</li>
      <li><b>UF+</b> / <b>UF-</b>: turn it clockwise / anticlockwise, looking at the edge from outside, to its next stop (70.5° or 109.5°). These jumble the puzzle and bring it back.</li></ul>`,
    view: 'corner',
    badges: (['UF', 'UR', 'UB', 'UL', 'FR', 'FL', 'BR', 'BL', 'DF', 'DR', 'DB', 'DL'] as const).map((e) => ({
      text: e,
      at: scale(normalize(add(FACE_NORMAL[e[0] as 'U'], FACE_NORMAL[e[1] as 'U'])), 2.05),
    })),
  }),
};
