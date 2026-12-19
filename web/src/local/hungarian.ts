/**
 * The best one-to-one assignment of rows to columns of a square score matrix (scipy's linear_sum_assignment on
 * -score): the Hungarian algorithm with potentials, O(n³). Scores of -Infinity mean "never"; they are priced high
 * enough that any finite assignment beats them.
 */
export function assignMax(score: ArrayLike<number>, n: number): Int32Array {
  let finiteMax = 0;
  for (let i = 0; i < n * n; i++) if (Number.isFinite(score[i])) finiteMax = Math.max(finiteMax, Math.abs(score[i]));
  const big = (finiteMax + 1) * (n + 1) * 4;
  const cost = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) cost[i] = Number.isFinite(score[i]) ? -score[i] : big;

  // e-maxx formulation, 1-indexed: p[j] is the row matched to column j.
  const u = new Float64Array(n + 1), v = new Float64Array(n + 1);
  const p = new Int32Array(n + 1), way = new Int32Array(n + 1);
  const minv = new Float64Array(n + 1);
  const used = new Uint8Array(n + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    minv.fill(Infinity);
    used.fill(0);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      const row = (i0 - 1) * n;
      for (let j = 1; j <= n; j++) {
        if (used[j]) continue;
        const cur = cost[row + j - 1] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (let j = 0; j <= n; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
  const out = new Int32Array(n);
  for (let j = 1; j <= n; j++) out[p[j] - 1] = j - 1;
  return out;
}

/** The total score of an assignment. */
export function assignedTotal(score: ArrayLike<number>, n: number, pick: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < n; i++) s += score[i * n + pick[i]];
  return s;
}
