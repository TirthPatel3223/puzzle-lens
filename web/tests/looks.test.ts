/** Reading a photo with one look and then with every look gives what reading it with every look at once gives (the
 * first look is kept, the others are run afterwards with the same nudges). Needs the ONNX models and SCAN_FIXTURES. */
import { describe, expect, it } from 'vitest';
import { TangramVision } from '../src/local/tangram/vision';
import { haveModels, maxAbs, nodeLoader, scanFixtures } from './helpers';

const scans = haveModels('tangram') ? scanFixtures('tangram') : [];
describe.skipIf(!scans.length)('looks read one at a time', () => {
  it('one look, then three = three at once', async () => {
    const s = scans[0], quad = s.python.photos[0].quad;
    const a = new TangramVision(nodeLoader), b = new TangramVision(nodeLoader);
    const one = await a.read(s.images[0], quad, 1);
    const three = await a.read(s.images[0], quad, 3);
    const fresh = await b.read(s.images[0], quad, 3);
    expect(maxAbs(three, fresh)).toBeLessThan(1e-6);
    expect(maxAbs(one, three)).toBeGreaterThan(0);                 // the nudged looks did run
    expect(maxAbs(await a.read(s.images[0], quad, 1), one)).toBe(0);
  }, 120_000);
});
