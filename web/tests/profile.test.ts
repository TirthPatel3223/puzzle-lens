/** Where a scan's time goes (PROFILE=1 SCAN_FIXTURES=dir): network runs by input shape, crops, the face search. */
import { Session } from 'node:inspector/promises';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { describe, it } from 'vitest';
import type { P2 } from '../src/local/cv';
import { MalteseVision } from '../src/local/maltese/vision';
import { TangramVision } from '../src/local/tangram/vision';
import type { Network, NetworkLoader } from '../src/local/vision';
import { MODELS, haveModels, scanFixtures } from './helpers';

/** Self time per function (top 25) for the CPU work inside fn. */
async function sampled<T>(label: string, fn: () => Promise<T>): Promise<T> {
  const s = new Session();
  s.connect();
  await s.post('Profiler.enable');
  await s.post('Profiler.setSamplingInterval', { interval: 200 });
  await s.post('Profiler.start');
  const r = await fn();
  const { profile } = (await s.post('Profiler.stop')) as any;
  s.disconnect();
  const self = new Map<string, number>();
  const dt = new Map<number, number>();
  profile.samples.forEach((id: number, i: number) => dt.set(id, (dt.get(id) ?? 0) + (profile.timeDeltas[i] ?? 0) / 1000));
  for (const n of profile.nodes) {
    const cf = n.callFrame;
    const k = `${cf.functionName || '(anon)'} ${cf.url.split('/').pop()}:${cf.lineNumber + 1}`;
    self.set(k, (self.get(k) ?? 0) + (dt.get(n.id) ?? 0));
  }
  console.log(`-- ${label} self time:`);
  for (const [k, v] of [...self].sort((a, b) => b[1] - a[1]).slice(0, 25)) console.log(`   ${v.toFixed(0).padStart(7)} ms  ${k}`);
  return r;
}

const stats = new Map<string, { n: number; ms: number }>();
const add = (k: string, ms: number) => {
  const s = stats.get(k) ?? { n: 0, ms: 0 };
  s.n++;
  s.ms += ms;
  stats.set(k, s);
};
const threads = Number(process.env.THREADS ?? 4);
const loader: NetworkLoader = async (puzzle, name) => {
  const session = await ort.InferenceSession.create(join(MODELS, puzzle, `${name}.onnx`), { intraOpNumThreads: threads, interOpNumThreads: 1 });
  const net: Network = {
    async run(feeds) {
      const inputs: Record<string, ort.Tensor> = {};
      for (const [k, v] of Object.entries(feeds)) inputs[k] = new ort.Tensor('uint8', v.data, v.dims as number[]);
      const t = performance.now();
      const out = await session.run(inputs);
      add(`${puzzle}/${name} ${Object.values(feeds).map((f) => f.dims.join('x')).join(' + ')}`, performance.now() - t);
      return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, { data: t.data as Float32Array, dims: t.dims }]));
    },
  };
  return net;
};

const report = (label: string, total: number) => {
  console.log(`\n== ${label}: ${total.toFixed(0)} ms (threads=${threads})`);
  let net = 0;
  for (const [k, s] of [...stats].sort((a, b) => b[1].ms - a[1].ms)) {
    console.log(`  ${k.padEnd(60)} ${String(s.n).padStart(3)} runs ${s.ms.toFixed(0).padStart(7)} ms  (${(s.ms / s.n).toFixed(1)} ms each)`);
    net += s.ms;
  }
  console.log(`  everything else ${(total - net).toFixed(0)} ms`);
  stats.clear();
};

describe.skipIf(!process.env.PROFILE)('profile', () => {
  for (const { key, make } of [
    { key: 'maltese', make: () => new MalteseVision(loader) },
    { key: 'tangram', make: () => new TangramVision(loader) },
  ]) {
    for (const s of haveModels(key) ? scanFixtures(key) : []) {
      it(`${key} ${s.id}`, async () => {
        const v = make();
        await v.load();
        // warm-up
        await v.locate(s.images[0]);
        stats.clear();
        let t = performance.now();
        const quads: P2[][] = [];
        for (const img of s.images) quads.push((await v.locate(img)).quad);
        report(`${key} ${s.id} locate x6`, performance.now() - t);
        t = performance.now();
        await sampled(`${key} scan`, () => (v as any).scan(s.images, quads));
        report(`${key} ${s.id} scan`, performance.now() - t);
      }, 900_000);
    }
  }
  for (const s of haveModels('curvy') ? scanFixtures('curvy') : []) {
    it(`curvy ${s.id}`, async () => {
      const { CurvyVision, pictureOrder } = await import('../src/local/curvy/vision');
      const v = await CurvyVision.create(loader);
      await v.load();
      await v.locate(s.images[0]);
      stats.clear();
      let t = performance.now();
      const quads: P2[][] = [];
      for (const img of s.images) quads.push((await v.locate(img)).quad);
      report(`curvy ${s.id} locate x6`, performance.now() - t);
      t = performance.now();
      const readings: Float64Array[] = [];
      await sampled('curvy read', async () => { for (let k = 0; k < 6; k++) readings.push(await v.read(s.images[k], pictureOrder(quads[k]))); });
      report(`curvy ${s.id} read x6`, performance.now() - t);
      t = performance.now();
      await sampled('curvy find', () => v.find(readings));
      report(`curvy ${s.id} find`, performance.now() - t);
    }, 900_000);
  }

  // The whole service scan (as the page asks for it, with its flattened faces), one look first.
  it('services', async () => {
    const { curvyService, malteseService, tangramService } = await import('../src/local/services');
    for (const [key, make] of [['maltese', malteseService], ['tangram', tangramService], ['curvy', (l: NetworkLoader) => curvyService(l, async () => null)]] as const) {
      const s = (haveModels(key) ? scanFixtures(key) : [])[0];
      if (!s) continue;
      const svc = (make as any)(loader);
      await svc.load();
      const shots = s.python.photos.map((p: any, k: number) => ({ image: s.images[k], name: `shot${k}.jpg`, quad: p.quad as P2[], confidence: 1 }));
      await svc.scan(shots, null, { dataUrl: () => '', progress: () => {} });           // warm-up (JIT, solver)
      const fresh = s.python.photos.map((p: any, k: number) => ({ ...shots[k], image: { ...s.images[k] } }));  // no cached looks
      stats.clear();
      const t = performance.now();
      await sampled(`${key} service scan`, () => svc.scan(fresh, null, { dataUrl: () => '', progress: () => {} }));
      report(`${key} service scan`, performance.now() - t);
    }
  }, 900_000);
});
