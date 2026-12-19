/**
 * The in-browser scanner, in a Web Worker so the page stays responsive: photos decoded to RGB pixels, the networks on
 * ONNX Runtime Web (WebAssembly, threads when the page is cross-origin isolated; WebGPU when asked with ?ep=webgpu),
 * the decoders, and each puzzle's scan. Pictures for the page (previews, flattened faces) go back as raw pixels and
 * the page encodes them. Everything runs on the visitor's own device.
 *
 * Messages in:  { id, op: 'init', base, search } | { id, op, puzzle, ... }   (ops: load, locate, check, scan, post)
 * Messages out: { id, ok: true, result, pictures } | { id, ok: false, message, status } | { progress }
 */
import * as ort from 'onnxruntime-web/webgpu';
import highsWasm from 'highs/runtime?url';
import { setHighsLocator } from './curvy/decode';
import type { P2, Picture } from './cv';
import { resizeArea } from './cv';
import { type PuzzleService, type Shot, curvyService, malteseService, tangramService } from './services';
import { UserError } from './util';
import type { Network, NetworkLoader } from './vision';

const MAX_SIDE = 2400;
/** A live check reads the face only when the locator is at least this sure there is one. */
const CHECK_MIN_CONFIDENCE = 0.3;

let base = '';
let params = new URLSearchParams();
let backend = '';

function configure(b: string, search: string): void {
  base = b;
  params = new URLSearchParams(search);
  // The runtime's loader and WebAssembly come from ort/ (see vite.config.ts), never from the app's bundle.
  ort.env.wasm.wasmPaths = new URL('ort/', base).href;
  const threads = Number(params.get('threads')) || Math.min(4, navigator.hardwareConcurrency || 1);
  ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? threads : 1;
  setHighsLocator(() => new URL(highsWasm, base).href);
}

async function session(url: string): Promise<ort.InferenceSession> {
  // WebAssembly unless asked: WebGPU is much faster where it works, but it has not been tried on enough machines yet.
  const tries: ort.InferenceSession.ExecutionProviderConfig[][] = params.get('ep') === 'webgpu' && 'gpu' in navigator ? [['webgpu'], ['wasm']] : [['wasm']];
  let last: unknown;
  for (const eps of tries) {
    try {
      const s = await ort.InferenceSession.create(url, { executionProviders: eps, graphOptimizationLevel: 'all' });
      backend = eps[0] === 'webgpu' ? 'WebGPU' : `WebAssembly${(ort.env.wasm.numThreads ?? 1) > 1 ? `, ${ort.env.wasm.numThreads} threads` : ''}`;
      return s;
    } catch (err) {
      last = err;
    }
  }
  throw new UserError(`The networks could not be loaded (${url}): ${last}. Export them with  python tools/export_onnx.py  (see the README).`, 503);
}

const loader: NetworkLoader = async (puzzle, name) => {
  const s = await session(new URL(`models/${puzzle}/${name}.onnx`, base).href);
  const net: Network = {
    async run(feeds) {
      const inputs: Record<string, ort.Tensor> = {};
      for (const [k, v] of Object.entries(feeds)) inputs[k] = new ort.Tensor('uint8', v.data, v.dims as number[]);
      const out = await s.run(inputs);
      return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, { data: (t.data as Float32Array).slice(), dims: t.dims }]));
    },
  };
  return net;
};

// ------------------------------------------------------------------------------------------ photos

const photos = new Map<number, Promise<Picture>>();

/** A photo as RGB pixels, the right way up (EXIF orientation honoured), its longer side at most 2400 pixels. */
async function decode(blob: Blob): Promise<Picture> {
  let bmp: ImageBitmap;
  try {
    bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  } catch {
    throw new UserError('This browser cannot read that picture (JPEG, PNG and WebP work everywhere; HEIC only in Safari). Convert it to JPEG first.', 415);
  }
  const f = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * f)), h = Math.max(1, Math.round(bmp.height * f));
  const ctx = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const data = new Uint8ClampedArray(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    data[j] = rgba[i];
    data[j + 1] = rgba[i + 1];
    data[j + 2] = rgba[i + 2];
  }
  return { width: w, height: h, data };
}

/** Each photo (by the page's id for it) is decoded once; live frames are not kept. */
function photo(id: number | null, blob: Blob): Promise<Picture> {
  if (id === null) return decode(blob);
  let p = photos.get(id);
  if (!p) {
    p = decode(blob);
    photos.set(id, p);
    p.catch(() => photos.delete(id));
  }
  return p;
}

// ------------------------------------------------------------------------------------------ puzzles

const services = new Map<string, PuzzleService>();

function service(id: string): PuzzleService {
  let s = services.get(id);
  if (!s) {
    s =
      id === 'maltese-gear-cube' ? malteseService(loader)
      : id === 'tangram-cube-extreme' ? tangramService(loader)
      : curvyService(loader, async (poses) => {
        // The shape walk of a jumbled state needs the server's solver; without it the state stays unverified.
        const h = await fetch(new URL('api/health', base), { signal: AbortSignal.timeout(2500) }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
        if (h?.puzzles?.[id]?.solver?.state !== 'ready') return null;
        const r = await fetch(new URL(`api/${id}/check`, base), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ poses }) });
        return r.ok ? r.json() : null;
      });
    services.set(id, s);
  }
  return s;
}

const fractions = (q: readonly P2[], img: Picture) => q.map(([x, y]) => [Math.round((x / img.width) * 1e5) / 1e5, Math.round((y / img.height) * 1e5) / 1e5]);

/** Pictures for the page: each becomes a token in the answer, and its pixels travel alongside. */
class Pictures {
  readonly list: Picture[] = [];
  token(img: Picture): string {
    this.list.push(img);
    return `picture:${this.list.length - 1}`;
  }
}

async function handle(msg: any, pictures: Pictures): Promise<unknown> {
  const s = () => service(msg.puzzle);
  switch (msg.op) {
    case 'init':
      configure(msg.base, msg.search);
      return { isolated: globalThis.crossOriginIsolated };
    case 'load':
      await s().load();
      return { backend };
    case 'locate': {
      const img = await photo(msg.photoId, msg.blob);
      const { quad, confidence } = await s().locate(img);
      const f = Math.min(1, 520 / Math.max(img.width, img.height));
      const preview = f < 1 ? resizeArea(img, Math.round(img.width * f), Math.round(img.height * f)) : { ...img, data: img.data.slice() };
      return { width: img.width, height: img.height, quad: fractions(quad, img), confidence: Math.round(confidence * 1e4) / 1e4, preview: pictures.token(preview), backend };
    }
    case 'check': {
      const img = await photo(null, msg.blob);
      const { quad, confidence } = await s().locate(img);
      const reading = confidence >= CHECK_MIN_CONFIDENCE ? await s().live(img, quad) : null;
      return { width: img.width, height: img.height, quad: fractions(quad, img), confidence: Math.round(confidence * 1e4) / 1e4, reading };
    }
    case 'scan': {
      const t0 = performance.now();
      const shots: Shot[] = [];
      for (const p of msg.photos as { photoId: number; blob: Blob; name: string; quad: number[][] | null }[]) {
        const image = await photo(p.photoId, p.blob);
        if (p.quad) shots.push({ image, name: p.name, quad: p.quad.map(([x, y]) => [x * image.width, y * image.height] as P2), confidence: 1 });
        else {
          const { quad, confidence } = await s().locate(image);
          shots.push({ image, name: p.name, quad, confidence });
        }
      }
      const out = await s().scan(shots, msg.colours ?? null, { dataUrl: (img) => pictures.token(img), progress: (step) => postMessage({ progress: step }) });
      return { seconds: Math.round((performance.now() - t0) / 10) / 100, ...out };
    }
    case 'post':
      return s().post(msg.path, msg.body);
    case 'forget':
      photos.delete(msg.photoId);
      return null;
  }
  throw new UserError(`unknown request ${msg.op}`, 400);
}

self.onmessage = async (e: MessageEvent) => {
  const msg = e.data;
  const pictures = new Pictures();
  try {
    const result = await handle(msg, pictures);
    postMessage({ id: msg.id, ok: true, result, pictures: pictures.list }, { transfer: pictures.list.map((p) => p.data.buffer as ArrayBuffer) });
  } catch (err) {
    if (!(err instanceof UserError)) console.error(err);
    postMessage({ id: msg.id, ok: false, message: err instanceof Error ? err.message : String(err), status: err instanceof UserError ? err.status : 500 });
  }
};
