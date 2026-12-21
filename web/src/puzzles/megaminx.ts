import layout from '../../../shared/megaminx/layout.json';
import meshUrl from '../../../shared/meshes/megaminx.bin?url';
import type { Decoded, Driver, Solution } from '../app';
import { puzzleApi } from '../api';
import { Palette } from '../palette';
import { FACE_COLORS } from '../vendor/megaminx/config';
import { FACES, GROUP, MUL, inLayer, moveAngle, moveElement } from '../vendor/megaminx/geometry';
import { type Mat3, type Vec3, dot, mat3Vec, normalize, scale, sub } from '../vendor/megaminx/lib/vec';
import { PIECES } from '../vendor/megaminx/pieces';
import type { ViewPreset } from '../vendor/render/scene';
import { GLOSSY, type Tween, turnTween } from '../view3d';
import { NOT_YET, type PositionDecode, type PositionScan, numbers, positionDecoded, positionReading } from './common';

/**
 * The Megaminx. Its centres never move, so everything is in their frame (the engine's: U up, F in front). A state is
 * one colour (face index 0-11) per sticker position (132, the engine's sticker order, which is also the solver's):
 * the values the person checks. Twelve photos, one per face; the colour scheme comes from the centres.
 */

const api = puzzleApi('megaminx');
const NAMES = layout.colours.map((c) => c.name);
const palette = new Palette(FACE_COLORS.slice(), NAMES);
const FACE_NAMES = layout.faces.map((f) => f.name);
const N_PIECES = layout.pieces.length;

interface MegaminxDecode extends PositionDecode {
  readonly slots: { piece: number[]; ori: number[] } | null;
}

// ------------------------------------------------------------------------------------------ poses

/** PLACE[piece]: "slot:ori" -> the rotation of the solid (GROUP index) that puts the piece there turned that way. */
const PLACE: Map<string, number>[] = (() => {
  const P = layout.positions;
  const find = (c: Vec3, n: Vec3) => P.findIndex((x) => Math.hypot(x.centre[0] - c[0], x.centre[1] - c[1], x.centre[2] - c[2]) < 2e-4 && dot(x.normal as unknown as Vec3, n) > 0.9999);
  const slotOf = P.map((p) => p.piece);
  return layout.pieces.map((piece) => {
    const out = new Map<string, number>();
    const n = piece.positions.length;
    GROUP.forEach((m, g) => {
      const to = piece.positions.map((p) => find(mat3Vec(m, P[p].centre as unknown as Vec3), mat3Vec(m, P[p].normal as unknown as Vec3)));
      const slot = slotOf[to[0]], target = layout.pieces[slot].positions, ori = target.indexOf(to[0]);
      if (to.every((q, k) => target[(k + ori) % n] === q) && !out.has(`${slot}:${ori}`)) out.set(`${slot}:${ori}`, g);
    });
    return out;
  });
})();

/** The pose (GROUP index) of every piece of a decoded state (the core, last in the meshes, is never turned). */
export function posesOf(slots: { piece: number[]; ori: number[] }): number[] {
  const poses = new Array<number>(N_PIECES).fill(0);
  slots.piece.forEach((p, s) => (poses[p] = PLACE[p].get(`${s}:${slots.ori[s]}`) ?? 0));
  return poses;
}

const matrices = (poses: readonly number[]): Mat3[] => poses.map((g) => GROUP[g]);

/** Turn face ``face`` by ``k`` fifths (clockwise from outside) on a pose list; returns the pieces it carried. */
export function turn(poses: number[], face: number, k: number): number[] {
  const g = moveElement({ face, k });
  const moving: number[] = [];
  poses.forEach((x, i) => {
    if (!inLayer(mat3Vec(GROUP[x], PIECES[i].rep), face)) return;
    poses[i] = MUL[g * GROUP.length + x];
    moving.push(i);
  });
  return moving;
}

const solvedPoses = (poses: readonly number[]) => poses.every((g, i) => PIECES[i].kind === 'centre' || g === 0);

// ------------------------------------------------------------------------------------------ the driver

function decoded(d: MegaminxDecode): Decoded {
  return {
    ...positionDecoded(d, d.slots && matrices(posesOf(d.slots))),
    verdict: d.legal ? { kind: 'good', text: 'Yes: every piece is there once, and turning the faces can reach this state.' } : { kind: 'bad', text: NOT_YET },
    solvable: d.legal && !!d.slots,
    text: d.observation?.join(' ') ?? '',
    solverInput: { observation: d.observation },
  };
}

const decode = async (values: readonly number[]) => decoded(await api.post<MegaminxDecode>('decode', { observation: values }));

// in the model's colours: the page says them in the puzzle's (Palette.say)
const faceWords = (f: number) => `the ${NAMES[f]} face (${FACE_NAMES[f]})`;
const describe = (face: number, k: number) =>
  `Turn ${faceWords(face)} ${Math.abs(k) === 1 ? 'one fifth (72°)' : 'two fifths (144°)'} ${k > 0 ? 'clockwise' : 'counterclockwise'}, looking at it`;
const token = (face: number, k: number) => FACE_NAMES[face] + (Math.abs(k) === 2 ? '2' : '') + (k < 0 ? "'" : '');

/** A face's up, as its photo is shown: towards its corner 0 (layout.json). */
const faceUp = (f: number): Vec3 => normalize(sub(layout.faces[f].vertices[0] as unknown as Vec3, layout.faces[f].normal as unknown as Vec3));

const ROWS: ViewPreset['rows'] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

export const megaminx: Driver = {
  id: 'megaminx',
  title: 'Megaminx',
  api,
  palette,
  mesh: meshUrl,
  badge: 1.6,
  look: GLOSSY,
  empty: 99,
  faceBadge: (f) => FACE_NAMES[f],
  hidden: 12,
  faces: FACES.map((f, i) => ({ normal: f.n, up: faceUp(i) })),
  views: {
    corner: { rows: ROWS, azimuth: 36, elevation: 26 },
    face: { rows: ROWS, azimuth: 0, elevation: 27 },
    edge: { rows: ROWS, azimuth: 36, elevation: 0 },
  },
  viewTitles: { corner: 'White on top, green and red towards you', face: 'The green face straight on, white on top', edge: 'The green-red edge towards you' },
  photos: {
    instructions: `<ol class="steps-list">
      <li><b>Twelve photos, one of each face, straight on</b>: hold the camera square to the face, the whole puzzle in view. Its five neighbours are read at an angle too.</li>
      <li><b>Any order, any way up.</b> The centres never move, so the scanner works out which face each photo shows, and your puzzle's colour scheme, from them.</li>
      <li><b>Even light</b>, no strong glare, and fingers off the face.</li></ol>`,
    markCorner: 0,
    markTitle: 'A corner of the face',
    maxUnsure: 12,
    count: 12,
    faceScale: 2.2,
    // The photographed face's own eleven stickers (the reader's first eleven positions), in any order: one face's
    // stickers seen again however the puzzle is turned.
    signature: (c) => c.reading?.labels && [...c.reading.labels.slice(0, 11)].sort((a, b) => a - b).join(','),
    sameAs: (c, taken) => {
      const l = c.reading?.labels;
      if (!l) return -1;
      const sig = [...l.slice(0, 11)].sort((a, b) => a - b).join(',');
      return taken.findIndex((t) => t === sig);
    },
  },
  legend: '<span><i class="lg lg--diamond"></i>sticker of a neighbouring face</span>',
  doubt: 0.85,
  fromScan(scan) {
    const s = scan as PositionScan<MegaminxDecode>;
    // Each card shows its own face's eleven stickers (each sticker is then on exactly one card).
    const own = { ...s, photos: s.photos.map((p) => ({ ...p, positions: p.positions.filter((q) => q.flat) })) };
    const reading = positionReading(own, (f) => `${palette.nameOf(f)} face (${FACE_NAMES[f]})`, 'Sticker of a neighbouring face');
    // every place holds a sticker: no "none" choice
    const cards = reading.cards.map((c) => ({ ...c, marks: c.marks.map((m) => ({ ...m, empty: false, label: 'Sticker' })) }));
    return { reading: { ...reading, cards }, decoded: decoded(s.decode) };
  },
  decode,
  typed: {
    title: 'Or type the moves',
    note: 'Face turns from solved (U F R BR BL L D DR DBR B DBL DL; R is a fifth clockwise, R′ counterclockwise, R2 two fifths), or the 132 colours Check gives with “Copy the state”.',
    placeholder: "R U2 F' BL DR2 …",
    async load(text) {
      const nums = text.trim().split(/[\s,]+/);
      if (nums.length === layout.positions.length && nums.every((x) => /^\d+$/.test(x))) {
        const values = numbers(text, layout.positions.length, 'A state');
        return { reading: { values, cards: [] }, decoded: await decode(values) };
      }
      const r = await api.post<{ observation: number[] }>('from-moves', { moves: text });
      return { reading: { values: r.observation, cards: [] }, decoded: await decode(r.observation) };
    },
  },
  async solve(d) {
    const input = d.solverInput as { observation: number[] };
    const dec = await api.post<MegaminxDecode>('decode', { observation: input.observation });
    if (!dec.slots) throw new Error('This state cannot be solved: some piece is not real.');
    const r = await api.post<{ moves: { face: string; amount: number }[]; turns: number; fifths: number; seconds: number }>('solve', input);
    const poses = posesOf(dec.slots);
    const sol: Solution = { tokens: [], words: [], frames: [matrices(poses)], moving: [], solved: false, summary: '', ms: [], tweens: [] };
    for (const m of r.moves) {
      const face = FACE_NAMES.indexOf(m.face);
      (sol.tweens as Tween[]).push(turnTween(FACES[face].n, moveAngle({ face, k: m.amount })));
      (sol.moving as number[][]).push(turn(poses, face, m.amount));
      (sol.ms as number[]).push(Math.abs(m.amount) === 2 ? 520 : 380);
      (sol.frames as unknown[]).push(matrices(poses));
      (sol.tokens as string[]).push(token(face, m.amount));
      (sol.words as string[]).push(describe(face, m.amount));
    }
    return { ...sol, solved: solvedPoses(poses), summary: `${r.turns} face turns (${r.fifths} fifths), found in ${r.seconds.toFixed(1)} s and checked on the solver's tables and this 3D model.` };
  },
  hold: () => ({
    html: `<p><b>White on top, green in front</b> (the centres never move, so the puzzle is always held this way). Each move turns one face, named by where it is:</p>
      <ul class="steps-list"><li><b>U</b> top, <b>F</b> front, <b>R</b> right, <b>L</b> left, <b>BR</b> and <b>BL</b> back right and back left; <b>D</b> bottom, and <b>DR</b>, <b>DL</b>, <b>DBR</b>, <b>DBL</b>, <b>B</b> round the bottom.</li>
      <li><b>R</b> turns that face a fifth (72°) clockwise as you look at it; <b>R′</b> counterclockwise; <b>R2</b> two fifths.</li></ul>`,
    view: 'corner',
    badges: FACES.map((f) => ({ text: f.name, at: scale(f.n, 1.62) })),
  }),
};
