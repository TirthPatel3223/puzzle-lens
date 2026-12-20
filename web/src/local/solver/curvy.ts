/**
 * The Curvy Copter Plus's shape stage in the browser, from Cube_Solving_Pipeline's tools/browser_solver
 * (curvy_oracle.mjs and masked_search.mjs, ports of puzzles/curvy/oracle.py and core/qmasked.py):
 *
 * - the legality oracle: which turn each of the 36 move tokens makes in a state (-1 where it is blocked), and the
 *   state after a turn, with the same answers as the server's (scanner/curvy/solver.py ``Oracle``), computed sparsely
 *   (a state occupies 68 of 696 poses). Tables: curvy_oracle.json (header) and curvy_oracle.bin.
 * - the masked Q* search to the cube shape: one network pass per beam state gives V and every token's Q; blocked
 *   tokens are skipped; children are deduplicated by an order-free hash of the occupied poses (look-alike pieces in
 *   either order are one state); V re-ranks them and the best ``width`` stay. Every move costs 1.
 *
 * A state is an Int16Array of 68 pose ids (piece i is at pose state[i]).
 */
import type { QvNet } from './qsearch';

const BIG = 1 << 20;

interface Blob { offset: number; dtype: string; length: number }

function view(buf: ArrayBuffer, blob: Blob) {
  const T = ({ int32: Int32Array, uint32: Uint32Array, int16: Int16Array } as const)[blob.dtype as 'int32' | 'uint32' | 'int16'];
  if (!T) throw new Error(`unknown dtype ${blob.dtype}`);
  return new T(buf, blob.offset, blob.length);
}

export class CurvyOracle {
  readonly X: number;
  readonly P: number;
  readonly T: number;
  readonly NAX: number;
  readonly NTOK: number;
  readonly TA: number;
  readonly U: number;
  readonly D: number;
  readonly W: number;
  private readonly unlockPtr: Int32Array;
  private readonly unlockCol: Int32Array;
  private readonly bits: Uint32Array;
  private readonly dest: Int16Array;
  private readonly turnOf: Int32Array;
  private readonly rank: Int32Array;
  private readonly half: Int32Array;
  private readonly colTurn: Int32Array;
  private readonly deep: Int32Array;
  private readonly homePose: Uint8Array;
  readonly turnInverse: Int32Array;
  private readonly occ: Uint32Array;
  private readonly cnt: Uint8Array;
  private readonly unlTurn: Uint8Array;

  constructor(header: any, bin: ArrayBuffer) {
    if (header.format !== 'curvy-oracle/1') throw new Error(`unknown oracle format ${header.format}`);
    const own = bin.slice(0);                     // offsets in the file are 8-byte aligned
    this.X = header.n_poses;
    this.P = header.n_pieces;
    this.T = header.n_turns;
    this.NAX = header.NAX;
    this.NTOK = header.NTOK;
    this.TA = header.TA;
    this.U = header.U;
    this.D = header.D;
    this.W = header.words;
    this.unlockPtr = view(own, header.blobs.unlock_ptr) as Int32Array;
    this.unlockCol = view(own, header.blobs.unlock_col) as Int32Array;
    this.bits = view(own, header.blobs.collide_bits) as Uint32Array;
    this.dest = view(own, header.blobs.dest) as Int16Array;
    this.turnOf = Int32Array.from(header.turn_of.flat());              // (NAX, TA)
    this.rank = Int32Array.from(header.rank.flat(2));                  // (NAX, 2, TA)
    this.half = Int32Array.from(header.half);
    this.colTurn = Int32Array.from(header.col_turn.flat());            // (NAX, U)
    this.deep = Int32Array.from(header.deep_idx.flat());               // (NAX, D), X: none
    this.homePose = Uint8Array.from(header.home_pose);
    this.turnInverse = Int32Array.from(header.turn_inverse);
    this.occ = new Uint32Array(this.W);
    this.cnt = new Uint8Array(this.NAX * 4 * this.U);
    this.unlTurn = new Uint8Array(this.NAX * this.TA);
    if (this.deep.length !== this.NAX * this.D || this.rank.length !== this.NAX * 2 * this.TA) throw new Error('bad oracle header');
  }

  isHomeShape(state: ArrayLike<number>): boolean {
    for (let i = 0; i < this.P; i++) if (!this.homePose[state[i]]) return false;
    return true;
  }

  /** The state after turn ``turn`` (-1: no move); a piece that does not turn keeps its pose. */
  apply(state: ArrayLike<number>, turn: number, out = new Int16Array(this.P)): Int16Array {
    if (turn < 0) {
      out.set(state);
      return out;
    }
    for (let i = 0; i < this.P; i++) {
      const d = this.dest[state[i] * this.T + turn];
      if (d < 0) throw new Error('a turn takes a piece to a pose outside the tables');
      out[i] = d;
    }
    return out;
  }

  /** Does straddler-set column (a, s, tl, d) collide with an occupied pose, for any occupied deep straddler s? */
  private hits(a: number, tl: number, d: number): boolean {
    const { D, TA, W, X, occ, bits, deep } = this;
    for (let s = 0; s < D; s++) {
      const p = deep[a * D + s];
      if (p >= X || !((occ[p >>> 5] >>> (p & 31)) & 1)) continue;
      const base = ((((a * D + s) * TA + tl) * 2) + d) * W;
      for (let w = 0; w < W; w++) if (bits[base + w] & occ[w]) return true;
    }
    return false;
  }

  /** The turn each token (axis * 3 + 0 ``+``, 1 ``-``, 2 half turn) makes, -1 where it is blocked. */
  resolve(state: ArrayLike<number>, out = new Int16Array(this.NTOK)): Int16Array {
    const { NAX, TA, U, P, occ, cnt, unlTurn, unlockPtr, unlockCol } = this;
    occ.fill(0);
    for (let i = 0; i < P; i++) {
      const p = state[i];
      occ[p >>> 5] |= 1 << (p & 31);
    }
    cnt.fill(0);
    for (let i = 0; i < P; i++) {
      const p = state[i];
      for (let e = unlockPtr[p]; e < unlockPtr[p + 1]; e++) cnt[unlockCol[e]] = 1;
    }
    unlTurn.fill(0);
    for (let a = 0; a < NAX; a++) {
      const b = a * 4 * U;
      for (let u = 0; u < U; u++) {
        if (cnt[b + u] && !cnt[b + U + u] && (cnt[b + 2 * U + u] || cnt[b + 3 * U + u])) {
          const t = this.colTurn[a * U + u];
          if (t >= 0) unlTurn[a * TA + t] = 1;
        }
      }
    }
    for (let a = 0; a < NAX; a++) {
      for (let d = 0; d < 2; d++) {
        let best = BIG, tl = 0;
        for (let t = 0; t < TA; t++) {
          if (!unlTurn[a * TA + t]) continue;
          const r = this.rank[(a * 2 + d) * TA + t];
          if (r < best) {
            best = r;
            tl = t;
          }
        }
        out[a * 3 + d] = best < BIG && !this.hits(a, tl, d) ? this.turnOf[a * TA + tl] : -1;
      }
      const h = this.half[a];
      out[a * 3 + 2] = !this.hits(a, h, 0) || !this.hits(a, h, 1) ? this.turnOf[a * TA + h] : -1;
    }
    return out;
  }

  /** Play turns with every one checked: the end state and the index of the first blocked turn (-1 if none). */
  replay(state: ArrayLike<number>, word: readonly number[]): [Int16Array, number] {
    let s: Int16Array = Int16Array.from(state);
    const tok = new Int16Array(this.NTOK);
    for (let k = 0; k < word.length; k++) {
      if (!this.resolve(s, tok).includes(word[k])) return [s, k];
      s = this.apply(s, word[k]);
    }
    return [s, -1];
  }
}

// ------------------------------------------------------------------------------------------ the masked search

function mulberry32(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
}

/** An order-free hash of a state's occupied poses (exact as a number: < 2^53). */
export function makeHasher(nPoses: number): (state: Int16Array) => number {
  const r = mulberry32(1234567);
  const h1 = new Uint32Array(nPoses), h2 = new Uint32Array(nPoses);
  for (let i = 0; i < nPoses; i++) {
    h1[i] = r();
    h2[i] = r() & 0x1fffff;
  }
  return (state) => {
    let a = 0, b = 0;
    for (let i = 0; i < state.length; i++) {
      a = (a + h1[state[i]]) >>> 0;
      b = (b + h2[state[i]]) & 0x1fffff;
    }
    return b * 4294967296 + a;
  };
}

/** Indices of the k smallest of vals (any order), by partial sort. */
function smallestK(vals: Float32Array, idx: Int32Array, k: number): Int32Array {
  if (k >= idx.length) return idx;
  let lo = 0, hi = idx.length - 1;
  while (lo < hi) {
    const piv = vals[idx[(lo + hi) >>> 1]];
    let i = lo, j = hi;
    while (i <= j) {
      while (vals[idx[i]] < piv) i++;
      while (vals[idx[j]] > piv) j--;
      if (i <= j) {
        const t = idx[i];
        idx[i] = idx[j];
        idx[j] = t;
        i++;
        j--;
      }
    }
    if (k - 1 <= j) hi = j;
    else if (k - 1 >= i) lo = i;
    else break;
  }
  return idx.subarray(0, k);
}

/** Many states as the network's input: n * P int32. */
function stack(states: Int16Array[], P: number): Int32Array {
  const x = new Int32Array(states.length * P);
  states.forEach((s, i) => x.set(s, i * P));
  return x;
}

export interface ShapeOptions { width?: number; rerank?: number; maxSteps?: number; deadline?: number; hasher?: (s: Int16Array) => number }

/** The masked Q* search to the cube shape: the turns, or null. */
export async function maskedSearch(net: QvNet, oracle: CurvyOracle, start0: ArrayLike<number>, opts: ShapeOptions = {}): Promise<number[] | null> {
  const { width = 2000, rerank = 4, maxSteps = 40, deadline = Infinity } = opts;
  const P = oracle.P, NT = oracle.NTOK, C = 1 + NT;
  const hash = opts.hasher ?? makeHasher(oracle.X);
  const start = Int16Array.from(start0);
  if (oracle.isHomeShape(start)) return [];
  let beam: Int16Array[] = [start];
  const visited = new Set([hash(start)]);
  const parents: Int32Array[] = [], made: Int32Array[] = [];
  const path = (row: number, last: number) => {
    const out = [last];
    for (let s = parents.length - 1; s >= 0; s--) {
      out.push(made[s][row]);
      row = parents[s][row];
    }
    return out.reverse();
  };
  const tok = new Int16Array(NT);
  for (let step = 0; step < maxSteps; step++) {
    if (performance.now() > deadline) break;
    const n = beam.length;
    const moves = new Int16Array(n * NT);
    for (let i = 0; i < n; i++) moves.set(oracle.resolve(beam[i], tok), i * NT);
    const qv = await net.run(stack(beam, P), n, P);
    const f = new Float32Array(n * NT).fill(Infinity);
    let finite = 0;
    for (let i = 0; i < n; i++) {
      for (let t = 0; t < NT; t++) {
        if (moves[i * NT + t] < 0) continue;
        f[i * NT + t] = Math.max(qv[i * C + 1 + t], 1) - 1;
        finite++;
      }
    }
    const k = Math.min(finite, width * Math.max(1, rerank) + (width >>> 2));
    if (k === 0) break;
    let idx = new Int32Array(finite);
    for (let j = 0, c = 0; j < f.length; j++) if (f[j] !== Infinity) idx[c++] = j;
    idx = Int32Array.from(smallestK(f, idx, k)).sort((a, b) => f[a] - f[b] || a - b);
    const kids: Int16Array[] = [], rows: number[] = [], mv: number[] = [], fk: number[] = [];
    const seen = new Set<number>();
    for (const j of idx) {
      const row = (j / NT) | 0, turn = moves[j];
      const child = oracle.apply(beam[row], turn);
      if (oracle.isHomeShape(child)) return path(row, turn);
      const h = hash(child);
      if (visited.has(h) || seen.has(h)) continue;
      seen.add(h);
      kids.push(child);
      rows.push(row);
      mv.push(turn);
      fk.push(f[j]);
    }
    if (kids.length === 0) break;
    let keep: Int32Array;
    const all = () => Int32Array.from(kids.keys());
    if (rerank > 1 && kids.length > width) {
      const out = await net.run(stack(kids, P), kids.length, P);
      const v = new Float32Array(kids.length);
      for (let i = 0; i < kids.length; i++) v[i] = Math.max(out[i * C], 0);
      keep = Int32Array.from(smallestK(v, all(), width));
    } else if (kids.length > width) keep = Int32Array.from(smallestK(Float32Array.from(fk), all(), width));
    else keep = all();
    beam = Array.from(keep, (i) => kids[i]);
    parents.push(Int32Array.from(keep, (i) => rows[i]));
    made.push(Int32Array.from(keep, (i) => mv[i]));
    for (const s of beam) visited.add(hash(s));
  }
  return null;
}

export interface ShapeWalkOptions extends ShapeOptions { restarts?: number; wide?: number; seed?: number }

/**
 * The shape stage as the pipeline's browser solver runs it: the search at ``width``; if it fails, again from a few
 * random legal restarts (1 to 3 random legal moves first), and last at ``wide``. The turns to the cube shape, or null.
 */
export async function shapeWalk(net: QvNet, oracle: CurvyOracle, start0: ArrayLike<number>, opts: ShapeWalkOptions = {}): Promise<number[] | null> {
  const { width = 2000, rerank = 4, restarts = 3, wide = 25000, maxSteps = 40, seed = 1, deadline = Infinity } = opts;
  const hasher = opts.hasher ?? makeHasher(oracle.X);
  const rand = mulberry32(seed);
  const start = Int16Array.from(start0);
  let res = await maskedSearch(net, oracle, start, { width, rerank, maxSteps, hasher, deadline });
  if (res) return res;
  const tok = new Int16Array(oracle.NTOK);
  for (let r = 1; r <= restarts; r++) {
    let s: Int16Array = start;
    const pre: number[] = [];
    const len = 1 + (rand() % 3);
    for (let i = 0; i < len; i++) {
      const legal = Array.from(oracle.resolve(s, tok)).filter((t) => t >= 0);
      if (!legal.length) break;
      const m = legal[rand() % legal.length];
      pre.push(m);
      s = oracle.apply(s, m);
    }
    res = await maskedSearch(net, oracle, s, { width, rerank, maxSteps, hasher, deadline });
    if (res) return pre.concat(res);
  }
  if (wide <= width) return null;
  return maskedSearch(net, oracle, start, { width: wide, rerank, maxSteps, hasher, deadline });
}
