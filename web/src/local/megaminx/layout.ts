/**
 * The Megaminx (scanner/megaminx/layout.py and decode.py), from shared/megaminx/layout.json (exported from the 3D
 * engine). An observation is one colour per position (132): the face index 0-11 whose colour the sticker there has, in
 * the model's scheme. A state is, per slot, the piece standing in it and how it is turned: ``ori`` o puts the piece's
 * sticker k at the slot's position (k + o) mod n (both counter-clockwise from outside).
 *
 * Face turns move edges and corners by 5-cycles (even) and keep the edges' flips (mod 2) and the corners' twists
 * (mod 3), so a state can be reached exactly when both permutations are even and both sums are 0.
 */
import { assignMax } from '../hungarian';
import { range } from '../util';

export const N_COLOURS = 12;
export const CENTRE = 0, EDGE = 1, CORNER = 2;

export interface Problem { code: string; message: string; positions: number[] }
export interface State { piece: number[]; ori: number[] }

export interface MegaminxDecode {
  observation: number[] | null;
  state: State | null;
  legal: boolean;
  loglik: number;
  problems: Problem[];
  corrections: { position: number; read: number; decided: number }[];
  confidence: number[];
}

export function parity(perm: readonly number[]): number {
  const seen = new Array(perm.length).fill(false);
  let odd = 0;
  for (let i = 0; i < perm.length; i++) {
    if (seen[i]) continue;
    let j = i, n = 0;
    while (!seen[j]) {
      seen[j] = true;
      j = perm[j];
      n++;
    }
    odd ^= (n - 1) & 1;
  }
  return odd;
}

export class MegaminxLayout {
  readonly colourNames: string[];
  readonly colourHex: string[];
  readonly nPositions: number;
  readonly centre: number[][];
  readonly normal: number[][];
  readonly polygons: number[][][];
  readonly positionFace: number[];
  readonly positionKind: number[];
  readonly nPieces: number;
  readonly pieceKind: number[];
  readonly slotPositions: number[][];
  readonly pieceColours: number[][];
  readonly faceNames: string[];
  readonly faceNormal: number[][];
  readonly faceVertices: number[][][];
  readonly faceNeighbours: number[][];
  readonly faceMinCos: number;
  readonly moveNames: string[];
  readonly movePerm: number[][];
  readonly faceCentre: number[];
  readonly solved: number[];
  private readonly key = new Map<string, [number, number]>();

  constructor(raw: any) {
    this.colourNames = raw.colours.map((c: any) => c.name);
    this.colourHex = raw.colours.map((c: any) => c.hex);
    const pos = raw.positions;
    this.nPositions = pos.length;
    this.centre = pos.map((p: any) => p.centre);
    this.normal = pos.map((p: any) => p.normal);
    this.polygons = pos.map((p: any) => p.polygon);
    this.positionFace = pos.map((p: any) => p.face);
    this.positionKind = pos.map((p: any) => p.kind);
    this.nPieces = raw.pieces.length;
    this.pieceKind = raw.pieces.map((p: any) => p.kind);
    this.slotPositions = raw.pieces.map((p: any) => p.positions);
    this.pieceColours = this.slotPositions.map((s) => s.map((p) => this.positionFace[p]));
    this.faceNames = raw.faces.map((f: any) => f.name);
    this.faceNormal = raw.faces.map((f: any) => f.normal);
    this.faceVertices = raw.faces.map((f: any) => f.vertices);
    this.faceNeighbours = raw.faces.map((f: any) => f.neighbours);
    this.faceMinCos = raw.faceMinCos;
    this.moveNames = raw.moves.map((m: any) => m.name);
    this.movePerm = raw.moves.map((m: any) => m.perm);
    this.faceCentre = range(12).map((f) => range(this.nPositions).find((p) => this.positionKind[p] === CENTRE && this.positionFace[p] === f)!);
    this.solved = this.positionFace.slice();
    this.pieceColours.forEach((col, i) => {
      const n = col.length;
      for (let o = 0; o < n; o++) {
        const shown = new Array(n);
        for (let k = 0; k < n; k++) shown[(k + o) % n] = col[k];
        this.key.set(`${this.pieceKind[i]}:${shown.join(',')}`, [i, o]);
      }
    });
  }

  observe(s: State): number[] {
    const out = new Array<number>(this.nPositions);
    for (let slot = 0; slot < this.nPieces; slot++) {
      const pos = this.slotPositions[slot], col = this.pieceColours[s.piece[slot]], n = pos.length;
      for (let k = 0; k < n; k++) out[pos[(k + s.ori[slot]) % n]] = col[k];
    }
    return out;
  }

  /** The observation after a word of move indices (moveNames). */
  apply(obs: readonly number[], word: readonly number[]): number[] {
    let cur = obs.slice();
    for (const m of word) {
      const next = new Array<number>(cur.length);
      this.movePerm[m].forEach((q, p) => (next[q] = cur[p]));
      cur = next;
    }
    return cur;
  }

  private names = (col: readonly number[]) => col.map((c) => this.colourNames[c] ?? '?').join('-');

  stateOf(obs: readonly number[]): { state: State | null; problems: Problem[] } {
    const piece = new Array<number>(this.nPieces).fill(-1), ori = new Array<number>(this.nPieces).fill(0);
    const problems: Problem[] = [];
    for (let slot = 0; slot < this.nPieces; slot++) {
      const pos = this.slotPositions[slot];
      const hit = this.key.get(`${this.pieceKind[slot]}:${pos.map((p) => obs[p]).join(',')}`);
      if (!hit) {
        const kind = this.pieceKind[slot];
        problems.push({
          code: 'piece', positions: pos.slice(),
          message: kind === CENTRE
            ? `The ${this.faceNames[this.positionFace[pos[0]]]} centre shows ${this.colourNames[obs[pos[0]]]}: a centre never moves.`
            : `No ${kind === EDGE ? 'edge' : 'corner'} has the colours ${this.names(pos.map((p) => obs[p]))}.`,
        });
        continue;
      }
      [piece[slot], ori[slot]] = hit;
    }
    if (problems.length) return { state: null, problems };
    for (const [kind, name] of [[EDGE, 'edge'], [CORNER, 'corner']] as const) {
      const slots = range(this.nPieces).filter((s) => this.pieceKind[s] === kind);
      const where = new Map<number, number[]>();
      for (const s of slots) where.set(piece[s], [...(where.get(piece[s]) ?? []), s]);
      for (const [p, w] of where) if (w.length > 1) problems.push({ code: 'twice', message: `The ${this.names(this.pieceColours[p])} ${name} is there ${w.length} times.`, positions: w.flatMap((s) => this.slotPositions[s]) });
      for (const p of slots) if (!where.has(p)) problems.push({ code: 'missing', message: `The ${this.names(this.pieceColours[p])} ${name} is missing.`, positions: [] });
    }
    return problems.length ? { state: null, problems } : { state: { piece, ori }, problems: [] };
  }

  reachableProblems(s: State): Problem[] {
    const out: Problem[] = [];
    for (const [kind, name, n] of [[EDGE, 'edge', 2], [CORNER, 'corner', 3]] as const) {
      const slots = range(this.nPieces).filter((x) => this.pieceKind[x] === kind);
      const index = new Map(slots.map((x, k) => [x, k]));
      if (parity(slots.map((x) => index.get(s.piece[x])!))) out.push({ code: `${name}-parity`, message: `Two ${name}s are swapped: no turns of the faces swap just two ${name}s.`, positions: [] });
      if (slots.reduce((t, x) => t + s.ori[x], 0) % n)
        out.push({ code: `${name}-twist`, message: `${n === 2 ? 'One edge is flipped' : 'One corner is twisted'} in its place: the ${name}s' ${n === 2 ? 'flips' : 'twists'} do not add up.`, positions: [] });
    }
    return out;
  }
}

let cached: Promise<MegaminxLayout> | null = null;
export const loadLayout = () => (cached ??= import('../../../../shared/megaminx/layout.json').then((m) => new MegaminxLayout(m.default)));

// ------------------------------------------------------------------------------------------ decoding

/** For pieces and slots of one kind: score[(i * S + s) * n + o] of piece i in slot s turned o. */
function placements(lay: MegaminxLayout, kind: number, logp: Float64Array) {
  const slots = range(lay.nPieces).filter((s) => lay.pieceKind[s] === kind);
  const n = kind === EDGE ? 2 : 3, S = slots.length;
  const score = new Float64Array(S * S * n);
  for (let i = 0; i < S; i++) {
    const col = lay.pieceColours[slots[i]];
    for (let s = 0; s < S; s++) {
      const pos = lay.slotPositions[slots[s]];
      for (let o = 0; o < n; o++) {
        let t = 0;
        for (let k = 0; k < n; k++) t += logp[pos[(k + o) % n] * N_COLOURS + col[k]];
        score[(i * S + s) * n + o] = t;
      }
    }
  }
  return { slots, n, S, score };
}

/** The cheapest change that makes the permutation even and the turns add up (decode.py ``_fix``). */
function fix(score: Float64Array, S: number, n: number, pieceAt: number[], oriAt: number[]): [number[], number[]] {
  const sc = (i: number, s: number, o: number) => score[(i * S + s) * n + o];
  const cur = range(S).map((s) => sc(pieceAt[s], s, oriAt[s]));
  const turnFix = (pAt: number[], oAt: number[], need: number, skip: number[] = []): [number, [number, number][]] => {
    if (need % n === 0) return [0, []];
    const delta = (s: number, d: number) => (skip.includes(s) ? -Infinity : sc(pAt[s], s, (oAt[s] + d) % n) - sc(pAt[s], s, oAt[s]));
    const d1 = need % n;
    let s1 = 0;
    for (let s = 1; s < S; s++) if (delta(s, d1) > delta(s1, d1)) s1 = s;
    let best: [number, [number, number][]] = [delta(s1, d1), [[s1, d1]]];
    if (n === 3) {
      const d2 = (2 * need) % n;
      const order = range(S).sort((a, b) => delta(b, d2) - delta(a, d2));
      const g = delta(order[0], d2) + delta(order[1], d2);
      if (g > best[0]) best = [g, [[order[0], d2], [order[1], d2]]];
    }
    return best;
  };
  const turned = (oAt: number[], turns: [number, number][]) => {
    const o = oAt.slice();
    for (const [s, d] of turns) o[s] = (o[s] + d) % n;
    return o;
  };
  const need = (((-oriAt.reduce((a, b) => a + b, 0)) % n) + n) % n;
  if (!parity(pieceAt)) return [pieceAt, turned(oriAt, turnFix(pieceAt, oriAt, need)[1])];
  let best: [number, number[], number[]] = [-Infinity, pieceAt, oriAt];
  for (let a = 0; a < S; a++)
    for (let b = a + 1; b < S; b++) {
      const pa = pieceAt[a], pb = pieceAt[b];
      for (let oa = 0; oa < n; oa++)
        for (let ob = 0; ob < n; ob++) {
          let g = sc(pb, a, oa) + sc(pa, b, ob) - cur[a] - cur[b];
          if (g <= best[0]) continue;
          const left = ((need - (oa - oriAt[a]) - (ob - oriAt[b])) % n + 2 * n) % n;
          const p2 = pieceAt.slice(), o2 = oriAt.slice();
          p2[a] = pb;
          p2[b] = pa;
          o2[a] = oa;
          o2[b] = ob;
          let turns: [number, number][] = [];
          if (left) {
            const [tg, t] = turnFix(p2, o2, left, [a, b]);
            g += tg;
            turns = t;
          }
          if (g > best[0]) best = [g, p2, turned(o2, turns)];
        }
    }
  return [best[1], best[2]];
}

/** (132 x 12) log-probabilities over the model's colours -> the most likely reachable state. */
export function decodeLogp(logp: Float64Array, lay: MegaminxLayout): MegaminxDecode {
  const piece = range(lay.nPieces), ori = new Array<number>(lay.nPieces).fill(0);
  for (const kind of [EDGE, CORNER]) {
    const { slots, n, S, score } = placements(lay, kind, logp);
    const best = new Float64Array(S * S), bestO = new Int32Array(S * S);
    for (let i = 0; i < S; i++)
      for (let s = 0; s < S; s++) {
        let o = 0;
        for (let k = 1; k < n; k++) if (score[(i * S + s) * n + k] > score[(i * S + s) * n + o]) o = k;
        best[i * S + s] = score[(i * S + s) * n + o];
        bestO[i * S + s] = o;
      }
    const pick = assignMax(best, S);                       // pick[i]: the slot of piece i
    const pieceAt = new Array<number>(S), oriAt = new Array<number>(S);
    pick.forEach((s, i) => {
      pieceAt[s] = i;
      oriAt[s] = bestO[i * S + s];
    });
    const [p, o] = fix(score, S, n, pieceAt, oriAt);
    slots.forEach((slot, s) => {
      piece[slot] = slots[p[s]];
      ori[slot] = o[s];
    });
  }
  const state = { piece, ori };
  const obs = lay.observe(state);
  const confidence: number[] = [], corrections: MegaminxDecode['corrections'] = [];
  let loglik = 0;
  for (let p = 0; p < lay.nPositions; p++) {
    let m = -Infinity, read = 0;
    for (let c = 0; c < N_COLOURS; c++) if (logp[p * N_COLOURS + c] > m) (m = logp[p * N_COLOURS + c]), (read = c);
    let z = 0;
    for (let c = 0; c < N_COLOURS; c++) z += Math.exp(logp[p * N_COLOURS + c] - m);
    confidence.push(Math.exp(logp[p * N_COLOURS + obs[p]] - m) / z);
    loglik += logp[p * N_COLOURS + obs[p]];
    if (read !== obs[p]) corrections.push({ position: p, read, decided: obs[p] });
  }
  return { observation: obs, state, legal: lay.reachableProblems(state).length === 0, loglik, problems: [], corrections, confidence };
}

/** An observation as given (the person's edits): its state and whether moves reach it, or what is wrong. */
export function decodeExact(obs: readonly number[], lay: MegaminxLayout): MegaminxDecode {
  const { state, problems } = lay.stateOf(obs);
  const ones = new Array<number>(lay.nPositions).fill(1);
  if (!state) return { observation: obs.slice(), state: null, legal: false, loglik: -Infinity, problems, corrections: [], confidence: ones };
  const r = lay.reachableProblems(state);
  return { observation: obs.slice(), state, legal: !r.length, loglik: 0, problems: r, corrections: [], confidence: ones };
}

export const decodeJson = (d: MegaminxDecode) => ({
  observation: d.observation, slots: d.state, legal: d.legal, loglik: Number.isFinite(d.loglik) ? Math.round(d.loglik * 1000) / 1000 : null,
  problems: d.problems, corrections: d.corrections, confidence: d.confidence.map((x) => Math.round(x * 1e4) / 1e4),
});
