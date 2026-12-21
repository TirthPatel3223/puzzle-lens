/** EVAL=1 SCAN_FIXTURES=dir: per real scan, the scan's time, whether one look sufficed, and whether its answer is the
 * Python pipeline's (every look). */
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { describe, expect, it } from 'vitest';
import type { P2 } from '../src/local/cv';
import { curvyService, malteseService, megaminxService, tangramService } from '../src/local/services';
import type { Network, NetworkLoader } from '../src/local/vision';
import { MODELS, haveModels, scanFixtures } from './helpers';

let fullLooks = 0, runs = 0;
const threads = Number(process.env.THREADS ?? 4);
const loader: NetworkLoader = async (puzzle, name) => {
  const file = name === 'reader' && process.env.READER ? process.env.READER.replace('{puzzle}', puzzle) : join(MODELS, puzzle, `${name}.onnx`);
  const session = await ort.InferenceSession.create(file, { intraOpNumThreads: threads, interOpNumThreads: 1 });
  const net: Network = {
    async run(feeds) {
      if (name === 'reader' && feeds.crops.dims[0] > 1) fullLooks++;
      if (name === 'reader') runs++;
      const inputs: Record<string, ort.Tensor> = {};
      for (const [k, v] of Object.entries(feeds)) inputs[k] = new ort.Tensor('uint8', v.data, v.dims as number[]);
      const out = await session.run(inputs);
      return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, { data: t.data as Float32Array, dims: t.dims }]));
    },
  };
  return net;
};

const page = { dataUrl: () => '', progress: () => {} };
describe.skipIf(!process.env.EVAL)('one look first, on real scans', () => {
  for (const [key, make] of [['maltese', malteseService], ['tangram', tangramService], ['curvy', (l: NetworkLoader) => curvyService(l, async () => null)], ['megaminx', (l: NetworkLoader) => megaminxService(l, null as any)]] as const) {
    const scans = haveModels(key) ? scanFixtures(key) : [];
    if (!scans.length) continue;
    const svc = (make as any)(loader);
    it(`${key}`, async () => {
      await svc.load();
      const rows: string[] = [];
      let same = 0;
      for (const s of scans) {
        const shots = s.python.photos.map((p: any, k: number) => ({ image: s.images[k], name: `shot${k}.jpg`, quad: p.quad as P2[], confidence: p.confidence }));
        fullLooks = 0;
        runs = 0;
        const t = performance.now();
        const res: any = await svc.scan(shots, null, page);
        const ms = performance.now() - t;
        const ok = JSON.stringify(res.decode.observation) === JSON.stringify(s.python.scan.decode.observation) && res.decode.legal === s.python.scan.decode.legal;
        same += ok ? 1 : 0;
        if (process.env.DUMP) (await import('node:fs')).writeFileSync(`${process.env.DUMP}/${key}-${s.id}.json`, JSON.stringify({ decode: res.decode, colours: res.colours, faces: (res.faces ?? res.photos)?.map((f: any) => f.face ?? f.faceIndex) }));
        rows.push(`  ${s.id}  ${ms.toFixed(0).padStart(6)} ms  ${String(runs).padStart(3)} reader runs  ${fullLooks ? 'full looks' : 'one look  '}  legal ${res.decode.legal}  ${ok ? 'same as Python' : 'DIFFERENT'}`);
      }
      console.log(`== ${key}: ${same}/${scans.length} the same\n${rows.join('\n')}`);
      expect(same).toBe(scans.length);
    }, 1_800_000);
  }
});
