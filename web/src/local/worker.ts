/**
 * The in-browser scanner, in a Web Worker so the page stays responsive: photos decoded to RGB pixels, the networks on
 * ONNX Runtime Web (WebGPU where the browser has it; otherwise WebAssembly, threads when the page is cross-origin
 * isolated, with the 8-bit reader; ?ep=wasm for WebAssembly anyway; on iOS WebAssembly on one thread, see `ios`),
 * the decoders, and each puzzle's scan. Pictures for the page (previews, flattened faces) go back as raw pixels and
 * the page encodes them. Everything runs on the visitor's own device.
 *
 * The solvers run here too (./solver: the ladders' exact tables and their learned rungs' networks, on WebAssembly with
 * their 8-bit weights unless ?qnet=fp32), so the app needs no server at all.
 *
 * The networks' and solvers' files are downloaded when the visitor asks for a puzzle's (op download, see ./files.ts)
 * and kept in the browser; everything here reads them from there.
 *
 * Messages in:  { id, op: 'init', base, search, ios } | { id, op, puzzle, ... }   (ops: files, download, load, locate, check,
 *               scan, post, solver-status, solver-load)
 * Messages out: { id, ok: true, result, pictures } | { id, ok: false, message, status } | { progress }
 *               | { download: { puzzle, done, total } }
 */
import * as ort from 'onnxruntime-web/webgpu';
import highsWasm from 'highs/runtime?url';
import { setHighsLocator } from './curvy/decode';
import { bytes, fetchAll, filesState, forgetPuzzle, listed, puzzleFiles, setBase } from './files';
import type { P2, Picture } from './cv';
import { resizeArea } from './cv';
import { type PuzzleService, type Shot, curvyService, malteseService, megaminxService, tangramService } from './services';
import type { SolverEnv } from './solver';
import type { QvNet } from './solver/qsearch';
import { UserError } from './util';
import type { Network, NetworkLoader } from './vision';

const MAX_SIDE = 2400;
/** A live check reads the face only when the locator is at least this sure there is one. */
const CHECK_MIN_CONFIDENCE = 0.3;

/** The runtime's WebAssembly that onnxruntime-web/webgpu loads from ort/ (for WebGPU and WebAssembly alike). */
const RUNTIME_WASM = 'ort-wasm-simd-threaded.asyncify.wasm';

let base = '';
let params = new URLSearchParams();
let backend = '';
/** An iPhone or iPad (the page tells: see api.ts). There WebGPU and threaded WebAssembly make iOS kill the tab (it
 * reloads with the photos gone), so the networks run on WebAssembly on one thread unless ?ep=webgpu or ?threads=N. */
let ios = false;

function configure(b: string, search: string, onIos: boolean): void {
  base = b;
  params = new URLSearchParams(search);
  ios = onIos;
  setBase(b, params.get('cdn') !== '0');
  // The runtime's loader and WebAssembly come from ort/ (see vite.config.ts), never from the app's bundle.
  ort.env.wasm.wasmPaths = new URL('ort/', base).href;
  // Only real errors in the visitor's console (not the runtime's notes on which nodes run where).
  ort.env.logLevel = 'error';
  const threads = Number(params.get('threads')) || (ios ? 1 : Math.min(4, navigator.hardwareConcurrency || 1));
  ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? threads : 1;
  setHighsLocator(() => new URL(highsWasm, base).href);
}

const wasmName = () => `WebAssembly${(ort.env.wasm.numThreads ?? 1) > 1 ? `, ${ort.env.wasm.numThreads} threads` : ''}`;

/** WebGPU where the browser has a GPU adapter (unless ?ep=wasm, or on iOS unless ?ep=webgpu): several times faster
 * than WebAssembly, with the same answers (float32 on both; checked to ~1e-7). */
let gpuUsable: Promise<boolean> | null = null;
const gpu = () => (gpuUsable ??= (async () => {
  const ep = params.get('ep') ?? (ios ? 'wasm' : null);
  if (ep === 'wasm' || !('gpu' in navigator)) return false;
  try {
    return !!(await (navigator as any).gpu.requestAdapter({ powerPreference: 'high-performance' }));
  } catch {
    return false;
  }
})());

const exists = (url: string) => fetch(url, { method: 'HEAD' }).then((r) => r.ok && !(r.headers.get('content-type') ?? '').includes('text/html')).catch(() => false);

/** A network's session on WebAssembly: the reader as its 8-bit version (tools/quantize_onnx.py) where there is one,
 * about twice as fast there (not with ?int8=0). */
async function wasmSession(puzzle: string, name: string): Promise<ort.InferenceSession> {
  const plain = `models/${puzzle}/${name}.onnx`, int8 = `models/${puzzle}/${name}.int8.onnx`;
  const path = name === 'reader' && params.get('int8') !== '0' && (listed(int8) || (await exists(new URL(int8, base).href))) ? int8 : plain;
  try {
    return await ort.InferenceSession.create(new Uint8Array(await bytes(path)), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  } catch (err) {
    throw new UserError(`The networks could not be loaded (${path}): ${err}. Make them with tools/export_onnx.py on branch slim-app (see the README).`, 503);
  }
}

/** Probabilities and heatmaps must be finite numbers (a GPU driver that miscomputes is not trusted). */
const sane = (out: Record<string, ort.Tensor>) => Object.values(out).every((t) => (t.data as Float32Array).every(Number.isFinite));

/** The networks are made and run one at a time: requests come in together (photos are located as they arrive), and
 * on WebGPU two runs at once on a session never finish. One device does one thing at a time anyway. */
let queue: Promise<unknown> = Promise.resolve();
function oneAtATime<T>(job: () => Promise<T>): Promise<T> {
  const next = queue.then(job, job);
  queue = next.catch(() => undefined);
  return next;
}

const loader: NetworkLoader = (puzzle, name) => oneAtATime(() => makeNetwork(puzzle, name));

async function makeNetwork(puzzle: string, name: 'locator' | 'reader'): Promise<Network> {
  let s: ort.InferenceSession | null = null, onGpu = false;
  if (await gpu()) {
    try {
      s = await ort.InferenceSession.create(new Uint8Array(await bytes(`models/${puzzle}/${name}.onnx`)), { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
      onGpu = true;
    } catch (err) {
      console.warn(`WebGPU could not run the ${puzzle} ${name}; using WebAssembly`, err);
    }
  }
  s ??= await wasmSession(puzzle, name);
  backend = onGpu ? 'WebGPU' : wasmName();
  const net: Network = {
    run: (feeds) => oneAtATime(async () => {
      const inputs: Record<string, ort.Tensor> = {};
      for (const [k, v] of Object.entries(feeds)) inputs[k] = new ort.Tensor('uint8', v.data, v.dims as number[]);
      let out: Record<string, ort.Tensor> | null = null;
      try {
        out = await s!.run(inputs);
        if (onGpu && !sane(out)) throw new Error('not finite');
      } catch (err) {
        if (!onGpu) throw err;
        // The GPU failed (lost device, out of memory, a bad driver): this network goes on on WebAssembly.
        console.warn(`WebGPU failed on the ${puzzle} ${name}; using WebAssembly`, err);
        onGpu = false;
        // Free the GPU session first: holding both at once doubles the memory just when the device is struggling.
        await s!.release().catch(() => undefined);
        s = await wasmSession(puzzle, name);
        backend = wasmName();
        out = await s.run(inputs);
      }
      return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, { data: (t.data as Float32Array).slice(), dims: t.dims }]));
    }),
  };
  return net;
}

// ------------------------------------------------------------------------------------------ the solvers

/** Rows per network call: the input layer gathers one 512-vector per slot before summing, and the runtime keeps memory
 * for its largest call (2,048 rows of 68 pieces: ~285 MB), so large beams go in chunks. */
const NET_CHUNK = 2048;

async function file(puzzle: string, name: string): Promise<Response> {
  try {
    return new Response(await bytes(`solver/${puzzle}/${name}`));
  } catch (err) {
    throw new UserError(err instanceof Error ? err.message : String(err), 503);
  }
}

/** A learned rung's network on WebAssembly (the 8-bit one unless ?qnet=fp32), run through the same queue as the
 * vision networks: one run at a time. */
async function qvNet(puzzle: string, files: { fp32: string; int8: string }): Promise<QvNet> {
  const name = params.get('qnet') === 'fp32' ? files.fp32 : files.int8;
  const url = `solver/${puzzle}/${name}`;
  const model = await bytes(url).catch((err) => {
    throw new UserError(`The solver's network could not be downloaded (${url}): ${err instanceof Error ? err.message : err}.`, 503);
  });
  const s = await oneAtATime(() => ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' })).catch((err) => {
    throw new UserError(`The solver's network could not be loaded (${url}): ${err}. Make it with tools/export_solver.py on branch slim-app (see the README).`, 503);
  });
  return {
    async run(x, n, S) {
      let out: Float32Array | null = null, cols = 0;
      for (let r0 = 0; r0 < n; r0 += NET_CHUNK) {
        const m = Math.min(NET_CHUNK, n - r0);
        const r = await oneAtATime(async () => (await s.run({ states: new ort.Tensor('int32', x.slice(r0 * S, (r0 + m) * S), [m, S]) })).qv.data as Float32Array);
        if (!out) {
          cols = r.length / m;
          out = new Float32Array(n * cols);
        }
        out.set(r, r0 * cols);
      }
      return out ?? new Float32Array(0);
    },
  };
}

const solverEnv: SolverEnv = {
  json: async (puzzle, name) => (await file(puzzle, name)).json(),
  bin: async (puzzle, name) => (await file(puzzle, name)).arrayBuffer(),
  net: qvNet,
  progress: (step) => postMessage({ progress: step }),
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

/** Photos are decoded one at a time: six picked at once would otherwise hold six full-size bitmaps (a 48 MP photo is
 * ~190 MB before it is shrunk), enough for a phone to kill the tab. */
let decoding: Promise<unknown> = Promise.resolve();
function decodeInTurn(blob: Blob): Promise<Picture> {
  const next = decoding.then(() => decode(blob), () => decode(blob));
  decoding = next.catch(() => undefined);
  return next;
}

/** Each photo (by the page's id for it) is decoded once; live frames are not kept. */
function photo(id: number | null, blob: Blob): Promise<Picture> {
  if (id === null) return decode(blob);
  let p = photos.get(id);
  if (!p) {
    p = decodeInTurn(blob);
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
      id === 'maltese-gear-cube' ? malteseService(loader, solverEnv)
      : id === 'tangram-cube-extreme' ? tangramService(loader, solverEnv)
      : id === 'megaminx' ? megaminxService(loader, solverEnv)
      : curvyService(loader, solverEnv);
    services.set(id, s);
  }
  return s;
}

/** The files this puzzle needs on this device (which reader depends on the device: see ./files.ts). */
const needed = async (puzzle: string) =>
  puzzleFiles(puzzle, { gpu: await gpu(), int8Reader: params.get('int8') !== '0', fp32Solver: params.get('qnet') === 'fp32' });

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
      configure(msg.base, msg.search, msg.ios === true);
      return { isolated: globalThis.crossOriginIsolated };
    case 'files':
      return filesState(await needed(msg.puzzle));
    case 'download':
      // ONNX Runtime's own WebAssembly, fetched alongside (into the browser's cache) so the networks start at once.
      void fetch(new URL(`ort/${RUNTIME_WASM}`, base)).then((r) => r.arrayBuffer()).catch(() => undefined);
      try {
        await fetchAll(await needed(msg.puzzle), (p) => postMessage({ download: { puzzle: msg.puzzle, ...p } }));
      } catch (err) {
        throw new UserError(`The download stopped: ${err instanceof Error ? err.message : String(err)}`, 503);
      }
      return filesState(await needed(msg.puzzle));
    case 'forget-files':
      await forgetPuzzle(msg.puzzle);
      return filesState(await needed(msg.puzzle));
    case 'load':
      await s().load();
      return { backend };
    case 'locate': {
      const img = await photo(msg.photoId, msg.blob);
      const { quad, confidence } = await s().locate(img);
      const where = fractions(quad, img);
      // Read the photo now, as the scan will (the page sends these fractions back), while the next ones come in.
      s().warm(img, where.map(([x, y]) => [x * img.width, y * img.height] as P2)).catch(() => undefined);
      const f = Math.min(1, 520 / Math.max(img.width, img.height));
      const preview = f < 1 ? resizeArea(img, Math.round(img.width * f), Math.round(img.height * f)) : { ...img, data: img.data.slice() };
      return { width: img.width, height: img.height, quad: where, confidence: Math.round(confidence * 1e4) / 1e4, preview: pictures.token(preview), backend };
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
    case 'solver-status':
      return Object.fromEntries((msg.puzzles as string[]).map((id) => [id, service(id).solverStatus()]));
    case 'solver-load':
      await s().loadSolver();
      return s().solverStatus();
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
