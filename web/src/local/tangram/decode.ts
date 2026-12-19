/**
 * From what the Tangram Cube Extreme shows to a legal state of its 45 pieces (scanner/tangram/decode.py; core frame).
 * The best arrangement is a linear assignment of pieces to cells (Hungarian algorithm). Reachability is tested exactly
 * with the move group's stabiliser chain; if the best arrangement is unreachable, the cheapest single changes (a piece
 * turned in its cell, two pieces swapped), then pairs of them, are tried until one is reachable.
 */
import chainJson from '../../../../shared/tangram/chain.json';
import { assignMax } from '../hungarian';
import { range } from '../util';
import { EMPTY, N_COLOURS, type TangramLayout, loadLayout } from './layout';

const SURE = 1 - 1e-9;
export const MAX_REPAIR_NATS = 8.0;
const REPAIR_SINGLES = 1500, REPAIR_PAIRS = 60;
const IMPOSSIBLE = 1e6;
const K = N_COLOURS + 1;

export interface Problem { code: string; message: string; positions: number[] }
export interface Correction { position: number; read: number; decoded: number; probability: number }

export interface TangramDecode {
  orient: number[] | null;
  observation: number[] | null;
  legal: boolean;
  problems: Problem[];
  corrections: Correction[];
  confidence: number[];
  loglik: number;
  repairs: string[];
}

export const decodeJson = (d: TangramDecode) => ({
  orient: d.orient, observation: d.observation, legal: d.legal, problems: d.problems,
  corrections: d.corrections.map((c) => ({ ...c, probability: Math.round(c.probability * 1e6) / 1e6 })),
  confidence: d.confidence.map((x) => Math.round(x * 1e4) / 1e4), loglik: Math.round(d.loglik * 1e3) / 1e3, repairs: d.repairs,
});

/** Placements as flat arrays (pieces × cells assignment), and the reachability test. */
export class Tables {
  readonly piece: number[] = [];
  readonly ori: number[] = [];
  readonly cell: number[] = [];
  readonly pos: number[][] = [];
  readonly col: number[][] = [];
  readonly index = new Map<string, number>();
  readonly movable: number[];
  readonly cells: number[];
  /** Placements of movable pieces and their (row * n + column) in the piece-by-cell matrix. */
  readonly assignPlacements: number[] = [];
  readonly assignRc: number[] = [];
  readonly byCell = new Map<string, number[]>();

  constructor(readonly layout: TangramLayout) {
    const pl = layout.placements.flatMap((d) => [...d.values()]);
    pl.forEach((p, j) => {
      this.piece.push(p.piece);
      this.ori.push(p.ori);
      this.cell.push(p.cell);
      this.pos.push(p.positions);
      this.col.push(layout.pieceColours[p.piece]);
      this.index.set(`${p.piece},${p.ori}`, j);
      const k = `${p.piece},${p.cell}`;
      if (!this.byCell.has(k)) this.byCell.set(k, []);
      this.byCell.get(k)!.push(p.ori);
    });
    this.movable = range(layout.nPieces).filter((i) => i !== layout.core);
    const coreCell = layout.placements[layout.core].get(layout.groupIdentity)!.cell;
    this.cells = range(layout.nCells).filter((c) => c !== coreCell);
    const row = new Map(this.movable.map((p, i) => [p, i]));
    const colOf = new Map(this.cells.map((c, j) => [c, j]));
    pl.forEach((p, j) => {
      if (p.piece === layout.core) return;
      this.assignPlacements.push(j);
      this.assignRc.push(row.get(p.piece)! * this.cells.length + colOf.get(p.cell)!);
    });
  }

  at(piece: number, ori: number): number {
    return this.index.get(`${piece},${ori}`)!;
  }

  /** Can moves reach this arrangement (core fixed)? False too when a piece is somewhere it never goes. */
  reachable(orient: readonly number[]): boolean {
    const lay = this.layout;
    if (orient.some((o, i) => !lay.placements[i].has(o))) return false;
    return inGroup(lay.stickerHomes, lay.stickerPositions(orient));
  }
}

let chain: { base: number[]; levels: Map<number, Int32Array>[] } | null = null;
function getChain() {
  if (!chain) {
    const levels = chainJson.base.map(() => new Map<number, Int32Array>());
    chainJson.level.forEach((lv, i) => levels[lv].set(chainJson.beta[i], Int32Array.from(chainJson.rep[i])));
    chain = { base: chainJson.base, levels };
  }
  return chain;
}

/** Does a move sequence send every sticker's home position to where the sticker is now? Sifted through the chain. */
function inGroup(points: readonly number[], images: readonly number[]): boolean {
  const { base, levels } = getChain();
  const where = new Map(points.map((p, j) => [p, j]));
  let h = images.slice();
  for (let i = 0; i < base.length; i++) {
    const u = levels[i].get(h[where.get(base[i])!]);
    if (!u) return false;
    const uInv = new Int32Array(u.length);
    u.forEach((x, k) => (uInv[x] = k));
    h = h.map((x) => uInv[x]);
  }
  return h.every((x, k) => x === points[k]);
}

const tablesCache = new WeakMap<TangramLayout, Tables>();
export function tables(layout: TangramLayout = loadLayout()): Tables {
  let t = tablesCache.get(layout);
  if (!t) tablesCache.set(layout, (t = new Tables(layout)));
  return t;
}

/** Evidence for every placement: sum over its stickers of log P(colour) - log P(empty). logp is (positions, 7). */
export function placementScores(t: Tables, logp: Float64Array): Float64Array {
  const out = new Float64Array(t.pos.length);
  t.pos.forEach((ps, j) => {
    let s = 0;
    ps.forEach((p, k) => (s += logp[p * K + t.col[j][k]] - logp[p * K + EMPTY]));
    out[j] = s;
  });
  return out;
}

/** The best arrangement (ignoring reachability): orientation per piece. */
function assign(t: Tables, score: Float64Array): number[] {
  const n = t.movable.length;
  const best = new Float64Array(n * n).fill(-IMPOSSIBLE);
  const arg = new Int32Array(n * n).fill(-1);
  t.assignPlacements.forEach((j, i) => {
    const rc = t.assignRc[i];
    if (arg[rc] < 0 || score[j] > best[rc]) {
      best[rc] = score[j];
      arg[rc] = j;
    }
  });
  const cols = assignMax(best, n);
  const orient = t.layout.solvedOrient;
  for (let r = 0; r < n; r++) {
    const j = arg[r * n + cols[r]];
    if (j >= 0) orient[t.movable[r]] = t.ori[j];
  }
  return orient;
}

const total = (t: Tables, score: Float64Array, orient: readonly number[]) => orient.reduce((s, o, i) => s + score[t.at(i, o)], 0);

export function pieceName(layout: TangramLayout, piece: number): string {
  const cols = layout.pieceColours[piece];
  return cols.length ? cols.map((c) => layout.colourNames[c]).join('-') + ' piece' : 'core';
}

type Change = [number, [number, number][], string];

/** Single changes to an arrangement that keep it physical, cheapest first. */
function changes(t: Tables, score: Float64Array, orient: readonly number[]): Change[] {
  const lay = t.layout;
  const cell = lay.cellOf(orient);
  const cur = orient.map((o, i) => score[t.at(i, o)]);
  const out: Change[] = [];
  for (const i of t.movable)
    for (const o of t.byCell.get(`${i},${cell[i]}`) ?? [])
      if (o !== orient[i]) out.push([cur[i] - score[t.at(i, o)], [[i, o]], `the ${pieceName(lay, i)} turned in its place`]);
  for (const a of t.movable)
    for (const b of t.movable) {
      if (b <= a) continue;
      const oa = t.byCell.get(`${a},${cell[b]}`), ob = t.byCell.get(`${b},${cell[a]}`);
      if (!oa || !ob) continue;
      for (const x of oa)
        for (const y of ob)
          out.push([cur[a] + cur[b] - score[t.at(a, x)] - score[t.at(b, y)], [[a, x], [b, y]], `the ${pieceName(lay, a)} and the ${pieceName(lay, b)} swapped`]);
    }
  return out.map((c, i) => [c, i] as const).sort((p, q) => p[0][0] - q[0][0] || p[1] - q[1]).map((p) => p[0]);
}

function repair(t: Tables, score: Float64Array, orient: readonly number[]): [number[], number, string[]] | null {
  const ch = changes(t, score, orient);
  for (const [cost, c, words] of ch.slice(0, REPAIR_SINGLES)) {
    const o = orient.slice();
    for (const [i, x] of c) o[i] = x;
    if (t.reachable(o)) return [o, cost, [words]];
  }
  const top = ch.slice(0, REPAIR_PAIRS);
  const pairs: [number, Change, Change][] = [];
  for (let a = 0; a < top.length; a++)
    for (let b = a + 1; b < top.length; b++) {
      const pa = new Set(top[a][1].map(([i]) => i));
      if (top[b][1].some(([i]) => pa.has(i))) continue;
      pairs.push([top[a][0] + top[b][0], top[a], top[b]]);
    }
  pairs.sort((p, q) => p[0] - q[0]);
  for (const [cost, a, b] of pairs) {
    const o = orient.slice();
    for (const [i, x] of [...a[1], ...b[1]]) o[i] = x;
    if (t.reachable(o)) return [o, cost, [a[2], b[2]]];
  }
  return null;
}

const positionsChanged = (lay: TangramLayout, a: number[], b: number[]) => {
  const oa = lay.observe(a), ob = lay.observe(b);
  return range(lay.nPositions).filter((p) => oa[p] !== ob[p]);
};

/** The most likely legal state under per-position log-probabilities logp (120 × 7): colours 0-5, empty. */
export function decodeLogp(logp: Float64Array, layout: TangramLayout = loadLayout(), maxRepair = MAX_REPAIR_NATS): TangramDecode {
  const t = tables(layout);
  if (logp.length !== layout.nPositions * K) throw new Error(`need (${layout.nPositions}, ${K}) log-probabilities`);
  const score = placementScores(t, logp);
  let base = 0;
  for (let p = 0; p < layout.nPositions; p++) base += logp[p * K + EMPTY];
  let orient = assign(t, score);
  const problems: Problem[] = [];
  let repairs: string[] = [];
  let legal = t.reachable(orient);
  if (!legal) {
    const fixed = repair(t, score, orient);
    if (fixed) {
      const [o2, cost, words] = fixed;
      if (cost <= maxRepair) {
        orient = o2;
        legal = true;
        repairs = words;
      } else
        problems.push({ code: 'unreachable', message: `Every piece is there, but moves cannot reach this arrangement. The closest reachable one needs ${words.join(' and ')}; check the marked stickers.`, positions: positionsChanged(layout, orient, o2) });
    } else problems.push({ code: 'unreachable', message: 'Every piece is there, but moves cannot reach this arrangement.', positions: [] });
  }
  const obs = layout.observe(orient);
  const conf = obs.map((v, p) => Math.exp(logp[p * K + v]));
  const corrections: Correction[] = [];
  for (let p = 0; p < layout.nPositions; p++) {
    let r = 0;
    for (let k = 1; k < K; k++) if (logp[p * K + k] > logp[p * K + r]) r = k;
    if (r !== obs[p]) corrections.push({ position: p, read: r, decoded: obs[p], probability: conf[p] });
  }
  return { orient, observation: obs, legal, problems, corrections, confidence: conf, loglik: base + total(t, score, orient), repairs };
}

/** The most likely arrangement ignoring reachability, and its log-likelihood. */
export function assignLogp(logp: Float64Array, layout: TangramLayout = loadLayout()): [number[], number] {
  const t = tables(layout);
  const score = placementScores(t, logp);
  const orient = assign(t, score);
  let base = 0;
  for (let p = 0; p < layout.nPositions; p++) base += logp[p * K + EMPTY];
  return [orient, base + total(t, score, orient)];
}

export const reachable = (orient: readonly number[], layout: TangramLayout = loadLayout()) => tables(layout).reachable(orient);

export function exactLogp(observation: readonly number[], layout: TangramLayout): Float64Array {
  const logp = new Float64Array(layout.nPositions * K).fill(Math.log((1 - SURE) / N_COLOURS));
  observation.forEach((v, p) => (logp[p * K + v] = Math.log(SURE)));
  return logp;
}

/** A hand-edited observation (120 values): legal exactly when it is a reachable state as given. */
export function decodeExact(obs: readonly number[], layout: TangramLayout = loadLayout()): TangramDecode {
  if (obs.length !== layout.nPositions || obs.some((v) => v < 0 || v > EMPTY || !Number.isInteger(v)))
    throw new Error(`an observation is ${layout.nPositions} values, colours 0-5 or ${EMPTY} for empty`);
  const d = decodeLogp(exactLogp(obs, layout), layout, 0);
  const problems: Problem[] = [];
  const names = layout.colourNames;
  for (let c = 0; c < N_COLOURS; c++) {
    const where = range(obs.length).filter((p) => obs[p] === c);
    if (where.length !== 11) problems.push({ code: 'colour-count', message: `There are ${where.length} ${names[c]} stickers; a Tangram Cube Extreme has 11 of each colour.`, positions: where.length > 11 ? where : [] });
  }
  const same = d.observation!.every((v, p) => v === obs[p]);
  if (!same) {
    const wrong = range(obs.length).filter((p) => d.observation![p] !== obs[p]);
    problems.push({ code: 'no-piece', message: `${wrong.length} position${wrong.length !== 1 ? 's' : ''} cannot be what is marked: no arrangement of the real pieces shows that (a sticker where nothing can be, a gap where a sticker must be, or colours no piece has together).`, positions: wrong });
  } else if (!d.legal) problems.push(...(d.problems.length ? d.problems : [{ code: 'unreachable', message: 'Every piece is there, but moves cannot reach this arrangement.', positions: [] }]));
  const legal = !problems.length && d.legal && same;
  return { orient: d.orient, observation: d.observation, legal, problems, corrections: [], confidence: new Array(layout.nPositions).fill(1), loglik: d.loglik, repairs: [] };
}
