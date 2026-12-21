/**
 * The in-browser solvers end to end, on onnxruntime-node with the 8-bit networks as the page runs them (web/public/
 * solver from tools/export_solver.py on branch slim-app; skipped without it): random scrambles of each puzzle are solved, and each
 * solution is replayed (the solvers refuse one that does not replay; here it is replayed once more independently).
 * SOLVER_N=<n> solves more scrambles per puzzle.
 */
import { existsSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import * as ort from 'onnxruntime-node';
import { describe, expect, it } from 'vitest';
import { loadLayout as curvyLayout } from '../src/local/curvy/layout';
import { loadLayout as malteseLayout } from '../src/local/maltese/layout';
import { CurvyOracle } from '../src/local/solver/curvy';
import { type SolverEnv, curvySolver, malteseSolver, megaminxSolver, tangramSolver } from '../src/local/solver';
import type { QvNet } from '../src/local/solver/qsearch';
import { formatMove, parseWord, loadLayout as tangramLayout } from '../src/local/tangram/layout';

const SOLVER = resolve(__dirname, '../public/solver');
const have = (id: string) => existsSync(join(SOLVER, id, 'solver.json'));
const N = Number(process.env.SOLVER_N ?? 2);
const CHUNK = 2048;

const env: SolverEnv = {
  json: async (p, f) => JSON.parse(readFileSync(join(SOLVER, p, f), 'utf-8')),
  bin: async (p, f) => {
    const b = readFileSync(join(SOLVER, p, f));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
  },
  async net(p, files) {
    const s = await ort.InferenceSession.create(join(SOLVER, p, files.int8), { intraOpNumThreads: 4, interOpNumThreads: 1 });
    const net: QvNet = {
      async run(x, n, S) {
        let out: Float32Array | null = null, cols = 0;
        for (let r0 = 0; r0 < n; r0 += CHUNK) {
          const m = Math.min(CHUNK, n - r0);
          const r = (await s.run({ states: new ort.Tensor('int32', x.subarray(r0 * S, (r0 + m) * S), [m, S]) })).qv.data as Float32Array;
          if (!out) {
            cols = r.length / m;
            out = new Float32Array(n * cols);
          }
          out.set(r, r0 * cols);
        }
        return out ?? new Float32Array(0);
      },
    };
    return net;
  },
  seconds: 300,
};

/** A deterministic random number generator for the scrambles. */
function rng(seed: number) {
  return () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x80000000;
  };
}

describe.skipIf(!have('maltese-gear-cube'))('Maltese Gear Cube solver', () => {
  const lay = malteseLayout();
  const solver = malteseSolver(env, (w) => lay.solverWordToEngine(w));
  for (let i = 0; i < N; i++) {
    it(`scramble ${i}`, async () => {
      const { ladder } = await solver.load();
      const r = rng(100 + i);
      const scramble = Array.from({ length: 400 }, () => Math.floor(r() * 6));
      const state = Array.from(ladder.apply(ladder.goal, scramble));
      const t0 = performance.now();
      const s = await solver.solve(state);
      console.log(`maltese ${i}: ${s.quarterTurns} quarter turns in ${((performance.now() - t0) / 1000).toFixed(1)} s`, s.perRung);
      expect(s.verified).toBe(true);
      // the word replayed independently on the solver's tables
      const word = s.word.split(' ').flatMap((t) => {
        const m = /^([ULF])(\d*)$/.exec(t.replace("'", ''))!;
        const name = m[1] + (t.includes("'") ? "'" : '');
        return Array(Number(m[2] || 1)).fill(ladder.names.indexOf(name));
      });
      expect(Array.from(ladder.apply(state, word))).toEqual(Array.from(ladder.goal));
      expect(s.engineMoves.length).toBe(s.word.split(' ').length);
    }, 600_000);
  }
});

describe.skipIf(!have('tangram-cube-extreme'))('Tangram Cube Extreme solver', () => {
  const lay = tangramLayout();
  const solver = tangramSolver(env, lay, parseWord, formatMove);
  for (let i = 0; i < N; i++) {
    it(`scramble ${i}`, async () => {
      const r = rng(200 + i);
      const axes = ['U', 'D', 'F', 'R', 'L'];
      const scramble: [string, number][] = Array.from({ length: 300 }, () => {
        const a = axes[Math.floor(r() * 5)];
        return [a, 'FRL'.includes(a) ? 1 : Math.floor(r() * 5) - 2 || 1];
      });
      const orient = lay.apply(lay.solvedOrient, scramble);
      const t0 = performance.now();
      const s = await solver.solve(orient);
      console.log(`tangram ${i}: ${s.turns} moves, ${s.steps} steps in ${((performance.now() - t0) / 1000).toFixed(1)} s`, s.detail.perRung);
      expect(lay.apply(orient, parseWord(s.word))).toEqual(lay.solvedOrient);
    }, 600_000);
  }
});

describe.skipIf(!have('curvy-copter-plus'))('Curvy Copter Plus solver', () => {
  const solver = curvySolver(env);
  for (let i = 0; i < N; i++) {
    it(`jumbled scramble ${i}`, async () => {
      const lay = await curvyLayout();
      const oh = await env.json('curvy-copter-plus', 'curvy_oracle.json');
      const oracle = new CurvyOracle(oh, await env.bin('curvy-copter-plus', 'curvy_oracle.bin'));
      // a random walk of legal moves from solved, jumbling it
      const r = rng(300 + i);
      let s = Int16Array.from(oh.home_pieces as number[]);
      for (let k = 0; k < 200; k++) {
        const legal = Array.from(oracle.resolve(s)).filter((t) => t >= 0);
        s = oracle.apply(s, legal[Math.floor(r() * legal.length)]);
      }
      const poses = Array.from(s);
      expect(lay.checkState(poses)).toEqual([]);
      const c = await solver.check(poses);
      expect(c.reachable).toBe(true);
      expect(c.legal).toBe(true);
      const t0 = performance.now();
      const sol = await solver.solve(poses);
      console.log(`curvy ${i}: ${sol.turns} moves (shape ${sol.shapeMoves}) in ${((performance.now() - t0) / 1000).toFixed(1)} s`, sol.detail.perRung);
      const [end, bad] = oracle.replay(poses, sol.moves.map((m) => m.turn));
      expect(bad).toBe(-1);
      expect(lay.isCubeShape(Array.from(end))).toBe(true);
    }, 900_000);
  }
});

describe.skipIf(!have('megaminx'))('Megaminx solver', () => {
  const solver = megaminxSolver(env);
  for (let i = 0; i < N; i++) {
    it(`scramble ${i}`, async () => {
      const { ladder } = await solver.load();
      const r = rng(400 + i);
      const scramble = Array.from({ length: 120 }, () => Math.floor(r() * 24));
      const state = Array.from(ladder.apply(ladder.goal, scramble));
      const t0 = performance.now();
      const s = await solver.solve(state);
      console.log(`megaminx ${i}: ${s.turns} turns (${s.fifths} fifths) in ${((performance.now() - t0) / 1000).toFixed(1)} s`, s.detail.perRung);
      // replayed independently: each move a run of fifths of its face
      const word = s.moves.flatMap((m) => Array(Math.abs(m.amount)).fill(ladder.names.indexOf(m.face + (m.amount < 0 ? "'" : ''))));
      expect(Array.from(ladder.apply(state, word))).toEqual(Array.from(ladder.goal));
    }, 600_000);
  }
});
