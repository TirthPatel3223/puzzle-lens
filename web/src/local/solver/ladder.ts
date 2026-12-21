/**
 * The subgroup-ladder solver in the browser (scanner/ladder.py ``Ladder.solve``), from the tables tools/export_solver.py
 * (branch slim-app) writes (web/public/solver/<puzzle>/solver.json and solver.bin).
 *
 * A visible state is read as labelled pieces; each rung puts some features of the pieces right, either from an exact
 * table (each state's distance by its rank: any move whose child is exactly its cost closer is on a cheapest path) or
 * with a Q* search guided by its network. The macros' moves are joined and simplified, and the caller replays the
 * word on the puzzle's own tables before it is trusted.
 */
import { type QvNet, type RungMoves, type RungSearch, SearchTimeout, solveRung, stepInto } from './qsearch';

export class NotSolvable extends Error {}

// ------------------------------------------------------------------------------------------ the files

type Typed = Int8Array | Uint8Array | Int16Array | Int32Array | Float64Array;
const DTYPES: Record<string, new (b: ArrayBuffer, o: number, n: number) => Typed> = {
  int8: Int8Array, uint8: Uint8Array, int16: Int16Array, int32: Int32Array, float64: Float64Array,
};

/** The arrays of solver.bin by name. */
export class Blobs {
  constructor(private readonly index: Record<string, { offset: number; dtype: string; shape: number[] }>, private readonly buf: ArrayBuffer) {}

  shape(name: string): number[] {
    return this.index[name].shape;
  }

  get<T extends Typed>(name: string): T {
    const b = this.index[name];
    if (!b) throw new Error(`solver.bin has no ${name}`);
    const T = DTYPES[b.dtype];
    const n = b.shape.reduce((x, y) => x * y, 1);
    return new T(this.buf, b.offset, n) as T;
  }
}

// ------------------------------------------------------------------------------------------ words

/** Free reduction of words, runs of one move reduced modulo its order, and turns merged across commuting moves. */
export class WordAlgebra {
  readonly inverse: number[];
  private readonly order: number[];
  private readonly base: number[];
  private readonly sign: number[];
  private readonly commutes: number[][];

  constructor(j: { inverse: number[]; order: number[]; base: number[]; sign: number[]; commutes: number[][] }) {
    ({ inverse: this.inverse, order: this.order, base: this.base, sign: this.sign, commutes: this.commutes } = j);
  }

  private expand(runs: [number, number][]): number[] {
    const out: number[] = [];
    for (const [b, e] of runs) {
      const k = this.order[b];
      if (e <= k - e) for (let i = 0; i < e; i++) out.push(b);
      else for (let i = 0; i < k - e; i++) out.push(this.inverse[b]);
    }
    return out;
  }

  reduce(word: readonly number[]): number[] {
    const runs: [number, number][] = [];
    for (const m of word) {
      const b = this.base[m];
      const s = this.inverse[b] === b ? 1 : this.sign[m];
      if (runs.length && runs[runs.length - 1][0] === b) runs[runs.length - 1][1] += s;
      else runs.push([b, s]);
      while (runs.length) {
        const last = runs[runs.length - 1];
        const e = ((last[1] % this.order[last[0]]) + this.order[last[0]]) % this.order[last[0]];
        if (e === 0) {
          runs.pop();
          if (runs.length >= 2 && runs[runs.length - 1][0] === runs[runs.length - 2][0]) {
            runs[runs.length - 2][1] += runs[runs.length - 1][1];
            runs.pop();
            continue;
          }
        } else last[1] = e;
        break;
      }
    }
    return this.expand(runs);
  }

  /** ``reduce``, and merge a turn into an earlier one of its move when everything between commutes with it. */
  simplify(word: readonly number[]): number[] {
    const runs: [number, number][] = [];
    for (const m of this.reduce(word)) {
      const b = this.base[m];
      const s = this.inverse[b] === b ? 1 : this.sign[m];
      let j = runs.length - 1;
      while (j >= 0 && runs[j][0] !== b && this.commutes[runs[j][0]][b]) j--;
      if (j >= 0 && runs[j][0] === b) {
        runs[j][1] = (((runs[j][1] + s) % this.order[b]) + this.order[b]) % this.order[b];
        if (runs[j][1] === 0) runs.splice(j, 1);
      } else runs.push([b, ((s % this.order[b]) + this.order[b]) % this.order[b]]);
    }
    return this.reduce(this.expand(runs));
  }

  /** The reduced word as (base move, signed exponent) runs: U U U' L' -> [(U, 1), (L, -1)]. */
  runs(word: readonly number[]): [number, number][] {
    const out: [number, number][] = [];
    for (const m of this.reduce(word)) {
      const b = this.base[m], s = this.sign[m];
      if (out.length && out[out.length - 1][0] === b) out[out.length - 1][1] += s;
      else out.push([b, s]);
    }
    return out;
  }
}

// ------------------------------------------------------------------------------------------ rungs

/** An exact table: the distance of each state by its rank (255: not a state of the table). */
class Table {
  private readonly dist: Uint8Array;
  private readonly rankOf: (v: Uint8Array) => number;

  constructor(r: RungMoves, t: any, blobs: Blobs) {
    this.dist = blobs.get<Uint8Array>(t.dist);
    const { S, C } = r;
    if (t.rank === 'keys') {
      const keys = blobs.get<Float64Array>(t.keys), mult: number[] = t.mult;
      this.rankOf = (v) => {
        let k = 0;
        for (let s = 0; s < S; s++) k += v[s] * mult[s];
        let lo = 0, hi = keys.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (keys[mid] < k) lo = mid + 1;
          else hi = mid;
        }
        return keys[lo] === k ? lo : -1;
      };
    } else if (t.rank === 'sparse') {
      // A coset rung: all but k slots hold one bulk class; the key lists the others (slot order) and their classes.
      const keys = blobs.get<Float64Array>(t.keys), bulk: number = t.bulk, k: number = t.k, base = S * C;
      this.rankOf = (v) => {
        let key = 0, i = 0, p = 1;
        for (let s = 0; s < S; s++) {
          if (v[s] === bulk) continue;
          if (i === k) return -1;
          key += (s * C + v[s]) * p;
          p *= base;
          i++;
        }
        if (i !== k) return -1;
        let lo = 0, hi = keys.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (keys[mid] < key) lo = mid + 1;
          else hi = mid;
        }
        return keys[lo] === key ? lo : -1;
      };
    } else if (t.rank === 'bits') {
      const bit = blobs.get<Uint8Array>(t.bit);
      this.rankOf = (v) => {
        let k = 0;
        for (let s = 0; s < S; s++) {
          const b = bit[s * C + v[s]];
          if (b > 1) return -1;
          if (s < S - 1) k += b * 2 ** s;
        }
        return k;
      };
    } else if (t.rank === 'perm') {
      const piece = blobs.get<Uint8Array>(t.piece), ori = blobs.get<Uint8Array>(t.ori), K: number = t.k;
      const fact = [1];
      for (let i = 1; i <= S; i++) fact.push(fact[i - 1] * i);
      this.rankOf = (v) => {
        let lehmer = 0, twist = 0;
        for (let i = 0; i < S; i++) {
          const p = piece[i * C + v[i]];
          let c = 0;
          for (let j = i + 1; j < S; j++) if (piece[j * C + v[j]] < p) c++;
          lehmer += c * fact[S - 1 - i];
          if (i < S - 1) twist += ori[i * C + v[i]] * K ** i;
        }
        return lehmer * K ** (S - 1) + twist;
      };
    } else throw new Error(`unknown table rank ${t.rank}`);
  }

  distance(v: Uint8Array): number {
    const k = this.rankOf(v);
    return k < 0 || k >= this.dist.length ? 255 : this.dist[k];
  }

  /** The cheapest macros from ``start`` to the goal. */
  walk(r: RungMoves, start: Uint8Array): number[] {
    let cur = Uint8Array.from(start), d = this.distance(cur);
    if (d === 255) throw new NotSolvable('the state is outside its table');
    const kid = new Uint8Array(r.S), out: number[] = [];
    while (d > 0) {
      let next = -1;
      for (let a = 0; a < r.A && next < 0; a++) {
        stepInto(r, cur, 0, a, kid, 0);
        if (this.distance(kid) === d - r.costs[a]) next = a;
      }
      if (next < 0) throw new Error('the table has no move one step closer');
      stepInto(r, cur, 0, next, kid, 0);
      cur.set(kid);
      d -= r.costs[next];
      out.push(next);
    }
    for (let s = 0; s < r.S; s++) if (cur[s] !== r.goal[s]) throw new Error('a table walk did not end at the goal');
    return out;
  }
}

export interface QnetInfo { onnx: { fp32: string; int8: string }; width: number; rerank: number; weight: number; recheck: number | null }

class Rung implements RungMoves {
  readonly name: string;
  readonly S: number;
  readonly C: number;
  readonly A: number;
  readonly goal: Uint8Array;
  readonly costs: Float32Array;
  readonly src: Int16Array;
  readonly lut: Uint8Array;
  readonly words: number[][];
  private readonly first: number[];
  private readonly cls: Int16Array;
  readonly table: Table | null;
  readonly q: QnetInfo | null;

  constructor(j: any, blobs: Blobs) {
    this.name = j.name;
    this.S = j.S;
    this.C = j.C;
    this.A = j.A;
    this.goal = Uint8Array.from(j.goal);
    this.costs = Float32Array.from(j.costs);
    this.src = blobs.get<Int16Array>(j.src);
    this.lut = blobs.get<Uint8Array>(j.lut);
    this.words = j.words;
    this.first = j.first;
    this.cls = blobs.get<Int16Array>(j.cls);
    this.table = j.mode === 'table' ? new Table(this, j.table, blobs) : null;
    this.q = j.mode === 'q' ? j.q : null;
  }

  /** The rung's feature vector of a labelled state. */
  project(lab: Int16Array): Uint8Array {
    const n = lab.length, out = new Uint8Array(this.S);
    for (let s = 0; s < this.S; s++) {
      const c = this.cls[s * n + lab[this.first[s]]];
      if (c < 0) throw new NotSolvable(`rung ${this.name}: a piece is where it can never be`);
      out[s] = c;
    }
    return out;
  }
}

// ------------------------------------------------------------------------------------------ the ladder

export interface LadderOptions {
  /** The network of a learned rung (made on first use). */
  net(rung: string, info: QnetInfo): Promise<QvNet>;
  /** A performance.now() time by which each learned rung must have an answer. */
  deadline?: () => number;
  progress?: (rung: string, index: number, total: number) => void;
}

export class Ladder {
  readonly names: string[];
  readonly goal: Uint8Array;
  readonly inverse: number[];
  readonly alg: WordAlgebra;
  readonly rungs: Rung[];
  private readonly idx: Int16Array;
  private readonly add: Int16Array;
  private readonly modulus: number[];
  private readonly n: number;
  private readonly gens: Int16Array;
  private readonly coord: number[];
  private readonly residue: number[];
  private readonly counter: number[];
  private readonly orbits: { pieces: number[][]; keys: Map<string, number[]>[] }[];

  constructor(j: any, blobs: Blobs) {
    this.names = j.puzzle.names;
    this.goal = Uint8Array.from(j.puzzle.goal);
    this.inverse = j.puzzle.inverse;
    this.idx = blobs.get<Int16Array>(j.puzzle.idx);
    this.add = blobs.get<Int16Array>(j.puzzle.add);
    this.modulus = j.puzzle.modulus;
    this.n = j.model.n;
    this.gens = blobs.get<Int16Array>(j.model.gens);
    this.coord = j.model.coord;
    this.residue = j.model.residue;
    this.counter = j.model.counter;
    this.alg = new WordAlgebra(j.algebra);
    this.orbits = j.decode.map((o: { pieces: number[][]; slots: [number[], number[]][][] }) => ({
      pieces: o.pieces, keys: o.slots.map((entries) => new Map(entries.map(([k, row]) => [k.join(','), row]))),
    }));
    this.rungs = j.rungs.map((r: any) => new Rung(r, blobs));
  }

  /** A state after a word, on the puzzle's own tables: next[i] = (s[idx[m, i]] + add[m, i]) % modulus[i]. */
  apply(state: ArrayLike<number>, word: readonly number[]): Uint8Array {
    const D = this.goal.length;
    let s = Uint8Array.from(state);
    for (const m of word) {
      const t = new Uint8Array(D);
      for (let i = 0; i < D; i++) t[i] = (s[this.idx[m * D + i]] + this.add[m * D + i]) % this.modulus[i];
      s = t;
    }
    return s;
  }

  isGoal(state: ArrayLike<number>): boolean {
    return this.goal.every((g, i) => state[i] === g);
  }

  /** A labelled state consistent with a visible one (look-alike pieces get the first candidate). */
  decode(state: ArrayLike<number>): Int16Array {
    const n = this.n;
    const colour = new Int16Array(n);
    for (let i = 0; i < n; i++) colour[i] = this.counter[i] ? Number(state[this.coord[i]] === this.residue[i]) : state[this.coord[i]];
    const lab = Int16Array.from({ length: n }, (_, i) => i);
    this.orbits.forEach((orb, o) => {
      orb.pieces.forEach((pts, b) => {
        const k = pts.map((p) => colour[p]).join(',');
        const row = orb.keys[b].get(k);
        if (!row) throw new NotSolvable(`slot ${b} of orbit ${o} shows a pattern no piece can show: (${k})`);
        pts.forEach((p, t) => (lab[p] = row[t]));
      });
    });
    return lab;
  }

  private applyLab(lab: Int16Array, word: readonly number[]): Int16Array {
    const n = this.n;
    for (const m of word) {
      const next = new Int16Array(n);
      for (let i = 0; i < n; i++) next[i] = lab[this.gens[m * n + i]];
      lab = next;
    }
    return lab;
  }

  /** A visible state -> the simplified word and the cost spent per rung. */
  async solve(state: ArrayLike<number>, opts: LadderOptions): Promise<{ word: number[]; perRung: number[] }> {
    let lab = this.decode(state);
    const moves: number[] = [], perRung: number[] = [];
    for (const [i, r] of this.rungs.entries()) {
      opts.progress?.(r.name, i, this.rungs.length);
      const vec = r.project(lab);
      let acts: number[];
      if (r.table) acts = r.table.walk(r, vec);
      else {
        const q = r.q!;
        const search: RungSearch = { width: q.width, rerank: q.rerank, weight: q.weight, recheck: q.recheck, deadline: opts.deadline?.() };
        let found;
        try {
          found = await solveRung(await opts.net(r.name, q), r, vec, search);
        } catch (err) {
          if (err instanceof SearchTimeout) throw new NotSolvable(`rung ${r.name}: the search ran out of time`);
          throw err;
        }
        if (!found) throw new NotSolvable(`rung ${r.name}: the search found no solution`);
        acts = found.actions;
      }
      let cost = 0;
      for (const a of acts) {
        lab = this.applyLab(lab, r.words[a]);
        moves.push(...r.words[a]);
        cost += r.costs[a];
      }
      perRung.push(cost);
    }
    return { word: this.alg.simplify(this.alg.reduce(moves)), perRung };
  }
}

/** solver.json and solver.bin. */
export interface SolverFiles { head: any; blobs: Blobs }

export function readSolver(head: any, bin: ArrayBuffer): SolverFiles {
  if (head.format !== 'puzzle-lens-solver/1') throw new Error(`unknown solver format ${head.format}`);
  return { head, blobs: new Blobs(head.blobs, bin) };
}
