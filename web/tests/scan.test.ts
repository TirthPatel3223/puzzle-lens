/**
 * The browser vision against the Python vision on real scans (SCAN_FIXTURES from tools/make_scan_fixtures.py on branch slim-app; skipped
 * without it or without the ONNX models): keypoints, a one-look reading at the same keypoints, and the scan's answer.
 */
import { describe, expect, it } from 'vitest';
import type { P2 } from '../src/local/cv';
import { quadSide } from '../src/local/cv';
import { FACE_NAMES } from '../src/local/maltese/layout';
import { MalteseVision } from '../src/local/maltese/vision';
import { TangramVision } from '../src/local/tangram/vision';
import { rowArgmax } from '../src/local/vision';
import { haveModels, maxAbs, nodeLoader, scanFixtures } from './helpers';

const flat = (rows: number[][]) => Float64Array.from(rows.flat());
/** Positions read differently where either side is at least 60% sure (a coin flip on an unclear sticker may differ). */
const sureDisagreements = (a: Float64Array, b: Float64Array, k: number) => {
  const la = rowArgmax(a, k), lb = rowArgmax(b, k);
  return la.flatMap((x, i) => (x !== lb[i] && Math.max(a[i * k + x], b[i * k + lb[i]]) >= 0.6 ? [i] : []));
};
const cornerError = (a: P2[], b: number[][]) => Math.max(...a.map((p, i) => Math.hypot(p[0] - b[i][0], p[1] - b[i][1]))) / quadSide(b as P2[]);

for (const { key, make } of [{ key: 'maltese', make: () => new MalteseVision(nodeLoader) }, { key: 'tangram', make: () => new TangramVision(nodeLoader) }]) {
  const scans = haveModels(key) ? scanFixtures(key) : [];
  describe.skipIf(!scans.length)(`${key} on real scans`, () => {
    const v = make();
    for (const s of scans) {
      it(`${s.id}: keypoints and one-look readings`, async () => {
        for (let k = 0; k < 6; k++) {
          const py = s.python.photos[k];
          const { quad } = await v.locate(s.images[k]);
          expect(cornerError(quad, py.quad), `photo ${k} corners`).toBeLessThan(0.01);
          if (v instanceof MalteseVision) {
            const r = await v.read(s.images[k], py.quad, 1);
            // Resampling differs from OpenCV's by a grey level here and there: probabilities move a little, best guesses never
            expect(maxAbs(r.cells, flat(py.reading.cells)), `photo ${k} cells`).toBeLessThan(0.1);
            expect(sureDisagreements(r.cells, flat(py.reading.cells), 6), `photo ${k} cell labels`).toEqual([]);
            expect(maxAbs(r.gearQuarter, flat(py.reading.gearQuarter)), `photo ${k} gears`).toBeLessThan(0.1);
          } else {
            const r = await (v as TangramVision).read(s.images[k], py.quad, 1);
            expect(maxAbs(r, flat(py.reading.probs)), `photo ${k} probabilities`).toBeLessThan(0.1);
            expect(sureDisagreements(r, flat(py.reading.probs), 8), `photo ${k} labels`).toEqual([]);
          }
        }
      }, 300_000);

      it(`${s.id}: the scan's answer`, async () => {
        const quads = s.python.photos.map((p: any) => p.quad as P2[]);
        const want = s.python.scan;
        if (v instanceof MalteseVision) {
          const res = await v.scan(s.images, quads);
          expect(res.decode.legal).toBe(want.decode.legal);
          expect(res.decode.observation).toEqual(want.decode.observation);
          expect(res.faces.map((f) => FACE_NAMES[f])).toEqual(want.faces.map((f: any) => f.face));
          expect(res.colours.paint).toEqual(want.colours.paint);
        } else {
          const res = await (v as TangramVision).scan(s.images, quads);
          expect(res.decode.legal).toBe(want.decode.legal);
          expect(res.decode.observation).toEqual(want.decode.observation);
          expect(res.faces).toEqual(want.photos.map((p: any) => p.faceIndex));
          expect(res.colours.paint).toEqual(want.colours.paint);
        }
      }, 600_000);
    }
  });
}

const curvyScans = haveModels('curvy') ? scanFixtures('curvy') : [];
describe.skipIf(!curvyScans.length)('curvy on real scans', () => {
  for (const s of curvyScans) {
    it(`${s.id}: keypoints, readings and the scan's answer`, async () => {
      const { CurvyVision, pictureOrder } = await import('../src/local/curvy/vision');
      const v = await CurvyVision.create(nodeLoader);
      for (let k = 0; k < 6; k++) {
        const py = s.python.photos[k];
        const { quad } = await v.locate(s.images[k]);
        const want = pictureOrder(py.quad);
        expect(cornerError(quad, want), `photo ${k} midpoints`).toBeLessThan(0.01);
        const r = await v.read(s.images[k], want, 1);
        expect(maxAbs(r, flat(py.reading.probs)), `photo ${k} probabilities`).toBeLessThan(0.1);
        expect(sureDisagreements(r, flat(py.reading.probs), 8), `photo ${k} labels`).toEqual([]);
      }
      const points = s.python.photos.map((p: any) => pictureOrder(p.quad));
      const readings = [];
      for (let k = 0; k < 6; k++) readings.push(await v.read(s.images[k], points[k]));
      const ans = await v.find(readings);
      const want = s.python.scan;
      expect(ans.decode.legal).toBe(want.decode.legal);
      expect(ans.decode.observation).toEqual(want.decode.observation);
      expect(ans.faces).toEqual(want.photos.map((p: any) => p.faceIndex));
      expect(ans.turns).toEqual(want.photos.map((p: any) => p.turn));
      expect(ans.colours.paint).toEqual(want.colours.paint);
    }, 900_000);
  }
});
