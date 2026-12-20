/** The TypeScript image maths against OpenCV (fixtures from tools/make_fixtures.py on branch slim-app). */
import { describe, expect, it } from 'vitest';
import fx from './fixtures/opencv.json';
import { type P2, type P3, facePose, perspectiveTransform, resizeArea, resizeLinear, warp } from '../src/local/cv';

const image = { width: fx.imageShape[1], height: fx.imageShape[0], data: Uint8ClampedArray.from(fx.image) };
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

describe('camera pose (IPPE)', () => {
  fx.poses.forEach((c, i) => {
    it(`pose ${i}`, () => {
      const p = facePose(fx.corners as P3[], c.pts as P2[], c.width, c.height, c.robust);
      const got = p.project(fx.probe);
      got.forEach((q, j) => {
        expect(q[0]).toBeCloseTo(c.probe[j][0], 3);
        expect(q[1]).toBeCloseTo(c.probe[j][1], 3);
      });
    });
  });
});

describe('resampling', () => {
  it('INTER_AREA resizes match within 1 level', () => {
    for (const r of fx.resizeArea) expect(maxDiff(resizeArea(image, r.w, r.h).data, r.out)).toBeLessThanOrEqual(1);
  });
  it('INTER_LINEAR resizes match within 1 level', () => {
    for (const r of fx.resizeLinear) expect(maxDiff(resizeLinear(image, r.w, r.h).data, r.out)).toBeLessThanOrEqual(1);
  });
  it('homography and perspective warp match', () => {
    const h = perspectiveTransform([[0, 0], [23, 0], [23, 23], [0, 23]], [[3.2, 2.1], [33.5, 5.0], [30.1, 26.7], [1.4, 24.2]]);
    expect(maxDiff(h.flat(), fx.homography.flat())).toBeLessThan(1e-5);
    // OpenCV interpolates in fixed point (1/32 pixel), so a level or two of difference is expected
    expect(maxDiff(warp(image, h, 24).data, fx.warp)).toBeLessThanOrEqual(3);
  });
});
