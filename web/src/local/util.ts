/** Small numeric helpers for the in-browser scanner (the Python side's numpy one-liners). */

export const range = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

export function argmax(a: ArrayLike<number>, from = 0, to = a.length): number {
  let best = from;
  for (let i = from + 1; i < to; i++) if (a[i] > a[best]) best = i;
  return best - from;
}

export const mod = (a: number, m: number): number => ((a % m) + m) % m;

/** Python's round(x, d) for display (half away from zero is close enough here). */
export const round = (x: number, d = 4): number => {
  const f = 10 ** d;
  return Math.round(x * f) / f;
};

/** All permutations of 0..n-1 in lexicographic order (itertools.permutations). */
export function permutations(n: number): number[][] {
  const out: number[][] = [];
  const a = range(n);
  const rec = (k: number, used: boolean[], cur: number[]) => {
    if (k === n) return void out.push(cur.slice());
    for (const x of a) {
      if (used[x]) continue;
      used[x] = true;
      cur.push(x);
      rec(k + 1, used, cur);
      cur.pop();
      used[x] = false;
    }
  };
  rec(0, [], []);
  return out;
}

/** Cartesian product (itertools.product). */
export function product<T>(lists: T[][]): T[][] {
  return lists.reduce<T[][]>((acc, l) => acc.flatMap((a) => l.map((x) => [...a, x])), [[]]);
}

/** Indices that sort ``key`` descending (stable). */
export function argsortDesc(key: ArrayLike<number>): number[] {
  return range(key.length).sort((i, j) => key[j] - key[i] || i - j);
}

/** A small seeded random generator (mulberry32) with normal draws, for the reader's nudged looks. */
export class Rng {
  private s: number;
  private spare: number | null = null;

  constructor(seed: number) {
    this.s = seed >>> 0;
  }

  next(): number {
    let t = (this.s = (this.s + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  normal(sd = 1): number {
    if (this.spare !== null) {
      const v = this.spare;
      this.spare = null;
      return v * sd;
    }
    let u = 0;
    while (u === 0) u = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    const th = 2 * Math.PI * this.next();
    this.spare = r * Math.sin(th);
    return r * Math.cos(th) * sd;
  }
}

/** Row-wise log-softmax normalisation of an (n, k) matrix stored row-major. */
export function normaliseRows(a: Float64Array, k: number): void {
  for (let r = 0; r < a.length; r += k) {
    let m = -Infinity;
    for (let j = 0; j < k; j++) m = Math.max(m, a[r + j]);
    let s = 0;
    for (let j = 0; j < k; j++) s += Math.exp(a[r + j] - m);
    const z = m + Math.log(s);
    for (let j = 0; j < k; j++) a[r + j] -= z;
  }
}

export class UserError extends Error {
  constructor(message: string, readonly status = 422) {
    super(message);
  }
}
