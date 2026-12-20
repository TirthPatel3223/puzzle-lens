/** Test helpers: the networks on onnxruntime-node (same graphs as the page), real-scan fixtures from disk. */
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import * as ort from 'onnxruntime-node';
import type { Picture } from '../src/local/cv';
import type { Network, NetworkLoader } from '../src/local/vision';

export const MODELS = resolve(__dirname, '../public/models');
export const haveModels = (key: string) => existsSync(join(MODELS, key, 'reader.onnx'));

export const nodeLoader: NetworkLoader = async (puzzle, name) => {
  const session = await ort.InferenceSession.create(join(MODELS, puzzle, `${name}.onnx`));
  const net: Network = {
    async run(feeds) {
      const inputs: Record<string, ort.Tensor> = {};
      for (const [k, v] of Object.entries(feeds)) inputs[k] = new ort.Tensor('uint8', v.data, v.dims as number[]);
      const out = await session.run(inputs);
      return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, { data: t.data as Float32Array, dims: t.dims }]));
    },
  };
  return net;
};

/** SCAN_FIXTURES/<puzzle>/<scan>/ from tools/make_scan_fixtures.py (branch slim-app). */
export function scanFixtures(key: string): { id: string; images: Picture[]; python: any }[] {
  const root = process.env.SCAN_FIXTURES;
  if (!root || !existsSync(join(root, key))) return [];
  return readdirSync(join(root, key)).map((id) => {
    const dir = join(root, key, id);
    const python = JSON.parse(readFileSync(join(dir, 'python.json'), 'utf-8'));
    const images = python.photos.map((p: any, k: number) => ({ width: p.width, height: p.height, data: new Uint8ClampedArray(readFileSync(join(dir, `shot${k}.rgb`))) }));
    return { id, images, python };
  });
}

export const maxAbs = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};
