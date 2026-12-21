/**
 * The Megaminx's in-browser scan steps against the Python side's (tests/fixtures/megaminx-fit.json, made with
 * scanner/megaminx/vision.py on branch slim-app): the face geometry, and fitting twelve synthetic readings together
 * (faces, turns, colour scheme) and decoding them.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeExact, loadLayout } from '../src/local/megaminx/layout';
import { Fitting, assemble, evidence, faceGeometry } from '../src/local/megaminx/vision';
import { N_COLOURS, decodeLogp } from '../src/local/megaminx/layout';

const fx = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'megaminx-fit.json'), 'utf-8'));
const close = (a: number[][], b: number[][]) => a.every((r, i) => r.every((x, j) => Math.abs(x - b[i][j]) < 1e-9));

describe('Megaminx', () => {
  it('face geometry matches the Python side', async () => {
    const g = faceGeometry(await loadLayout());
    expect(g.n).toBe(66);
    expect(close(g.centre, fx.centre)).toBe(true);
    expect(close(g.u, fx.u)).toBe(true);
    expect(close(g.w, fx.w)).toBe(true);
    expect(g.half.every((h, i) => Math.abs(h - fx.half[i]) < 1e-9)).toBe(true);
    expect(g.positionOf).toEqual(fx.positionOf);
  });

  it('fits and decodes synthetic scans as the Python side does', async () => {
    const lay = await loadLayout();
    const g = faceGeometry(lay);
    const fit = new Fitting(lay, g);
    for (const s of fx.scans) {
      const evid = s.readings.map((r: number[][]) => evidence(Float64Array.from(r.flat())));
      const seen = new Map<string, { score: number; frames: number[]; paint: number[] }>();
      for (let a = 0; a < 12; a++)
        for (const h of fit.search(evid, a).slice(0, 2)) {
          const held = fit.held(h.frames, h.paint);
          const k = [...held.frames, ...held.paint].join(',');
          if (!seen.has(k) || seen.get(k)!.score < h.score) seen.set(k, { score: h.score, ...held });
        }
      const best = [...seen.values()].sort((a, b) => b.score - a.score).slice(0, 4).map((h) => {
        const logp = assemble(evid, h.frames, g, lay.nPositions);
        const model = new Float64Array(logp.length);
        for (let p = 0; p < lay.nPositions; p++) for (let c = 0; c < N_COLOURS; c++) model[p * N_COLOURS + c] = logp[p * N_COLOURS + h.paint[c]];
        return { h, d: decodeLogp(model, lay) };
      }).sort((a, b) => b.d.loglik - a.d.loglik)[0];
      expect(best.h.frames).toEqual(s.frames);
      expect(best.h.paint).toEqual(s.paint);
      expect(best.d.observation).toEqual(s.observation);
      expect(Math.abs(best.d.loglik - s.loglik)).toBeLessThan(1e-6);
      expect(decodeExact(best.d.observation!, lay).legal).toBe(true);
    }
  });
});

describe('Megaminx 3D model', () => {
  it('poses from a decoded state, and every turn, agree with the engine', async () => {
    const { MegaminxState } = await import('../src/vendor/megaminx/state');
    const { PIECES } = await import('../src/vendor/megaminx/pieces');
    const { posesOf, turn } = await import('../src/puzzles/megaminx');
    const lay = await loadLayout();
    let seed = 7;
    const r = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x80000000);
    for (let trial = 0; trial < 5; trial++) {
      const s = MegaminxState.solved();
      let obs = lay.solved.slice();
      for (let k = 0; k < 60; k++) {
        const m = Math.floor(r() * 24);
        s.apply({ face: Math.floor(m / 2), k: m % 2 ? -1 : 1 });
        obs = lay.apply(obs, [m]);
      }
      const d = decodeExact(obs, lay);
      expect(d.legal).toBe(true);
      const poses = posesOf(d.state!);
      for (let i = 0; i < 62; i++) if (PIECES[i].kind !== 'centre') expect(poses[i]).toBe(s.poseIndex(i));
      // the driver's turns (solution playback) move the same pieces the same way as the engine
      for (let k = 0; k < 30; k++) {
        const face = Math.floor(r() * 12), amount = [1, -1, 2, -2][Math.floor(r() * 4)];
        s.apply({ face, k: amount });
        const moving = turn(poses, face, amount);
        expect(moving.sort((a, b) => a - b)).toEqual(s.members({ face }).filter((i) => i < 62).sort((a, b) => a - b));
      }
      for (let i = 0; i < 62; i++) if (PIECES[i].kind !== 'centre') expect(poses[i]).toBe(s.poseIndex(i));
    }
  });
});
