/**
 * Q* beam search for one learned ladder rung, from Cube_Solving_Pipeline's tools/browser_solver/qsearch.mjs (a port
 * of core/qrung.py ``q_beam_search``), with the same answers.
 *
 * The rung's network gives, in one pass per beam state, V (cost to go) and Q(s, a) for every macro a. Each step makes
 * only the best width * rerank children by Q, drops duplicates and states seen before, re-ranks them by V (one more
 * pass) and keeps ``width``. A state is a Uint8Array of S feature classes; child[s] = lut[a][s][parent[src[a][s]]].
 */

/** A rung's network: n states (n * S int32 classes) -> n * (1 + A) floats (V, then Q per macro). */
export interface QvNet {
  run(states: Int32Array, n: number, S: number): Promise<Float32Array>;
}

export interface RungMoves {
  readonly S: number;
  readonly C: number;
  readonly A: number;
  readonly goal: Uint8Array;
  readonly costs: Float32Array;
  readonly src: Int16Array;            // (A, S)
  readonly lut: Uint8Array;            // (A, S, C)
}

export function stepInto(r: RungMoves, parent: Uint8Array, po: number, a: number, out: Uint8Array, o: number): void {
  const S = r.S, C = r.C, src = r.src, lut = r.lut, base = a * S;
  for (let s = 0; s < S; s++) out[o + s] = lut[(base + s) * C + parent[po + src[base + s]]];
}

export function isGoalAt(r: RungMoves, states: Uint8Array, o: number): boolean {
  for (let s = 0; s < r.S; s++) if (states[o + s] !== r.goal[s]) return false;
  return true;
}

/** A string key per state (fine for a few thousand states per step). */
function key(states: Uint8Array, o: number, S: number): string {
  let k = '';
  for (let s = 0; s < S; s++) k += String.fromCharCode(48 + states[o + s]);
  return k;
}

/** Indices of the k smallest values of f, in increasing order of f; Infinity is never chosen. */
function smallestK(f: Float32Array, k: number): number[] {
  const idx: number[] = [];
  for (let i = 0; i < f.length; i++) if (f[i] !== Infinity) idx.push(i);
  if (idx.length <= k) return idx.sort((a, b) => f[a] - f[b]);
  const vals = Float32Array.from(idx, (i) => f[i]);
  let lo = 0, hi = vals.length - 1;
  const target = k - 1;
  while (lo < hi) {
    const pivot = vals[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (vals[i] < pivot) i++;
      while (vals[j] > pivot) j--;
      if (i <= j) {
        const t = vals[i];
        vals[i] = vals[j];
        vals[j] = t;
        i++;
        j--;
      }
    }
    if (target <= j) hi = j;
    else if (target >= i) lo = i;
    else break;
  }
  const thr = vals[target];
  const below = idx.filter((i) => f[i] < thr);
  const at = idx.filter((i) => f[i] === thr).slice(0, k - below.length);
  return below.concat(at).sort((a, b) => f[a] - f[b]);
}

export class SearchTimeout extends Error {}

export interface QOptions {
  width?: number;
  rerank?: number;
  weight?: number;
  maxSteps?: number;
  /** A performance.now() time: past it a search with no solution throws SearchTimeout (one with a solution stops). */
  deadline?: number;
}

export interface QResult { actions: number[]; cost: number; valued: number }

/** Search from ``start`` to the rung's goal. Null when the beam runs out. */
export async function qSearch(net: QvNet, r: RungMoves, start: Uint8Array, opts: QOptions = {}): Promise<QResult | null> {
  const width = opts.width ?? 1024, rerank = opts.rerank ?? 4, weight = opts.weight ?? 0.3;
  const maxSteps = opts.maxSteps ?? 200, deadline = opts.deadline ?? Infinity;
  const { S, A, costs } = r;
  if (isGoalAt(r, start, 0)) return { actions: [], cost: 0, valued: 0 };
  let minCost = Infinity;
  for (const c of costs) minCost = Math.min(minCost, c);
  let beam = Uint8Array.from(start), g = new Float32Array([0]), b = 1;
  const visited = new Set([key(beam, 0, S)]);
  const parents: Int32Array[] = [], acts: Int32Array[] = [];
  let bestCost = Infinity, bestPath: [number, number, number] | null = null, valued = 0;
  for (let step = 0; step < maxSteps; step++) {
    if (performance.now() > deadline) {
      if (bestPath) break;
      throw new SearchTimeout('timeout');
    }
    const out = await net.run(Int32Array.from(beam.subarray(0, b * S)), b, S);
    valued += b;
    const f = new Float32Array(b * A);
    for (let i = 0; i < b; i++) {
      for (let a = 0; a < A; a++) {
        const kg = g[i] + costs[a];
        if (kg >= bestCost) {
          f[i * A + a] = Infinity;
          continue;
        }
        const q = Math.max(out[i * (A + 1) + 1 + a], costs[a]);
        f[i * A + a] = weight * kg + Math.max(q - costs[a], 0);
      }
    }
    const sel = smallestK(f, width * Math.max(1, rerank) + (width >> 2));
    if (sel.length === 0) break;
    // the chosen children; goal states are recorded, duplicates keep the cheapest, states seen before are dropped
    const kids = new Uint8Array(sel.length * S);
    const kg: number[] = [], kp: number[] = [], ka: number[] = [], kf: number[] = [];
    const seen = new Map<string, number>();
    let m = 0;
    for (const j of sel) {
      const p = Math.floor(j / A), a = j - p * A;
      stepInto(r, beam, p * S, a, kids, m * S);
      const c = g[p] + costs[a];
      if (isGoalAt(r, kids, m * S)) {
        if (c < bestCost) {
          bestCost = c;
          bestPath = [step, p, a];
        }
        continue;
      }
      const k = key(kids, m * S, S);
      if (visited.has(k)) continue;
      const prev = seen.get(k);
      if (prev !== undefined) {
        if (c < kg[prev]) {
          kg[prev] = c;
          kp[prev] = p;
          ka[prev] = a;
          kf[prev] = f[j];
        }
        continue;
      }
      seen.set(k, m);
      kg.push(c);
      kp.push(p);
      ka.push(a);
      kf.push(f[j]);
      m++;
    }
    if (m === 0) break;
    const score = Float32Array.from(kf);
    if (rerank > 1 && m > width) {
      const vout = await net.run(Int32Array.from(kids.subarray(0, m * S)), m, S);
      valued += m;
      for (let i = 0; i < m; i++) score[i] = weight * kg[i] + Math.max(vout[i * (A + 1)], 0);
    }
    const keep = m > width ? smallestK(score, width) : [...Array(m).keys()];
    b = keep.length;
    const nb = new Uint8Array(b * S), ng = new Float32Array(b), np = new Int32Array(b), na = new Int32Array(b);
    keep.forEach((i, row) => {
      nb.set(kids.subarray(i * S, i * S + S), row * S);
      ng[row] = kg[i];
      np[row] = kp[i];
      na[row] = ka[i];
      visited.add(key(kids, i * S, S));
    });
    beam = nb;
    g = ng;
    parents.push(np);
    acts.push(na);
    let gmin = Infinity;
    for (let i = 0; i < b; i++) gmin = Math.min(gmin, g[i]);
    if (bestPath && gmin + minCost >= bestCost) break;
  }
  if (!bestPath) return null;
  let [step, idx] = bestPath;
  const path = [bestPath[2]];
  for (let t = step - 1; t >= 0; t--) {
    path.push(acts[t][idx]);
    idx = parents[t][idx];
  }
  path.reverse();
  return { actions: path, cost: bestCost, valued };
}

export interface RungSearch extends QOptions {
  /** Search again with a 4x longer shortlist when the solution costs more than this times V(start) (null: never). */
  recheck?: number | null;
}

/**
 * A learned rung as the server's solver runs it (core/qrung.py ``QRung.solve``): the search at ``width``, and at
 * 4x ``width`` if that finds nothing; a solution costing more than ``recheck`` times the network's V(start) is
 * searched once more with a 4x longer shortlist (rerank), keeping the cheaper.
 */
export async function solveRung(net: QvNet, r: RungMoves, start: Uint8Array, opts: RungSearch = {}): Promise<QResult | null> {
  const width = opts.width ?? 1024, rerank = opts.rerank ?? 4;
  let first: QResult | null = null;
  for (const w of [width, 4 * width]) {
    first = await qSearch(net, r, start, { ...opts, width: w });
    if (first) break;
  }
  if (!first || opts.recheck == null || first.cost === 0) return first;
  const v0 = Math.max((await net.run(Int32Array.from(start), 1, r.S))[0], 0);
  if (first.cost <= opts.recheck * v0) return first;
  let again: QResult | null = null;
  try {
    again = await qSearch(net, r, start, { ...opts, rerank: 4 * rerank });
  } catch (err) {
    if (!(err instanceof SearchTimeout)) throw err;
  }
  const best = again && again.cost < first.cost ? again : first;
  return { ...best, valued: first.valued + (again?.valued ?? 0) };
}
