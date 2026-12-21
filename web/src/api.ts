/**
 * What the page asks of the scanner. Everything runs in this browser, in a Web Worker (web/src/local/worker.ts):
 * photos, live checks, scans and decodes (the networks on ONNX Runtime Web, the decoders in TypeScript) and solving
 * (the ladder solvers on their exported tables and networks). There is no server: the built app is static files.
 */
export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

// ------------------------------------------------------------------------------------------ the worker

interface Picture { width: number; height: number; data: Uint8ClampedArray }

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

/**
 * An iPhone or iPad (every browser there is Safari's engine). There, ONNX Runtime on WebGPU or on threaded WebAssembly
 * makes iOS kill the tab, which reloads with every photo gone; one-thread WebAssembly works. The worker cannot tell an
 * iPad from a Mac (an iPad says it is a Mac, but has a touch screen), so the page tells it.
 */
function onIos(): boolean {
  return /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
}

function getWorker(): Worker {
  if (!worker) {
    worker = new Worker(new URL('./local/worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent) => {
      const m = e.data;
      if (m.progress) return void document.dispatchEvent(new CustomEvent('scan-progress', { detail: m.progress }));
      if (m.download) return void document.dispatchEvent(new CustomEvent<DownloadProgress>('download-progress', { detail: m.download }));
      const p = pending.get(m.id);
      if (!p) return;
      pending.delete(m.id);
      if (m.ok) p.resolve(withPictures(m.result, m.pictures));
      else p.reject(new ApiError(m.message, m.status));
    };
    worker.onerror = (e) => {
      const err = new ApiError(`The scanner stopped: ${e.message || 'its worker failed to start'}. Reload the page.`, 500);
      pending.forEach((p) => p.reject(err));
      pending.clear();
      worker = null;
    };
    void ask('init', { base: document.baseURI, search: location.search, ios: onIos() });
  }
  return worker;
}

function ask<T>(op: string, fields: Record<string, unknown>): Promise<T> {
  const w = getWorker();
  const id = nextId++;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
    w.postMessage({ id, op, ...fields });
  });
}

/** A picture from the worker as a JPEG data URL. */
function dataUrl(img: Picture, quality = 0.86): string {
  const canvas = document.createElement('canvas');
  canvas.width = img.width;
  canvas.height = img.height;
  const rgba = new Uint8ClampedArray(img.width * img.height * 4);
  for (let i = 0, j = 0; j < img.data.length; i += 4, j += 3) {
    rgba[i] = img.data[j];
    rgba[i + 1] = img.data[j + 1];
    rgba[i + 2] = img.data[j + 2];
    rgba[i + 3] = 255;
  }
  canvas.getContext('2d')!.putImageData(new ImageData(rgba, img.width, img.height), 0, 0);
  return canvas.toDataURL('image/jpeg', quality);
}

/** Replace the worker's picture tokens ("picture:N") by data URLs. */
function withPictures(value: unknown, pictures: Picture[]): unknown {
  if (!pictures?.length) return value;
  const urls = pictures.map((p) => dataUrl(p));
  const walk = (v: unknown): unknown => {
    if (typeof v === 'string' && v.startsWith('picture:')) return urls[Number(v.slice(8))];
    if (Array.isArray(v)) return v.map(walk);
    if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, walk(x)]));
    return v;
  };
  return walk(value);
}

/** Each photo Blob gets an id, so the worker decodes it once. */
const photoIds = new WeakMap<Blob, number>();
let nextPhoto = 1;
const photoId = (b: Blob) => {
  let id = photoIds.get(b);
  if (id === undefined) photoIds.set(b, (id = nextPhoto++));
  return id;
};

// ------------------------------------------------------------------------------------------ health

export interface PuzzleHealth {
  readonly solver: { readonly state: 'not-loaded' | 'loading' | 'ready' | 'missing' | 'error'; readonly detail: string };
  readonly vision: { readonly locator: boolean; readonly reader: boolean; readonly loaded: boolean; readonly device: string | null; readonly error?: string | null };
}

export interface Health {
  readonly version: string;
  readonly puzzles: Readonly<Record<string, PuzzleHealth>>;
}

const vision = { loaded: new Set<string>(), backend: null as string | null, error: null as string | null };
const PUZZLES = ['maltese-gear-cube', 'tangram-cube-extreme', 'curvy-copter-plus', 'megaminx'];

/** The browser's vision and solvers. */
export async function health(): Promise<Health> {
  const solvers = await ask<Record<string, PuzzleHealth['solver']>>('solver-status', { puzzles: PUZZLES });
  const puzzles: Record<string, PuzzleHealth> = {};
  for (const id of PUZZLES) {
    puzzles[id] = {
      solver: solvers[id],
      vision: { locator: true, reader: true, loaded: vision.loaded.has(id), device: vision.backend, error: vision.error },
    };
  }
  return { version: 'browser', puzzles };
}

/** A puzzle's networks and solver files on this device: bytes needed, and how many of them this browser keeps. */
export interface FilesState {
  readonly total: number;
  readonly have: number;
  readonly files: number;
}

export interface DownloadProgress {
  readonly puzzle: string;
  readonly done: number;
  readonly total: number;
}

export interface Located {
  readonly width: number;
  readonly height: number;
  /** The face's keypoints as fractions of the picture. */
  readonly quad: number[][];
  readonly confidence: number;
  readonly preview?: string;
}

/** A live webcam frame checked by the networks: a quick reading (null when no face was found). */
export interface Checked extends Located {
  readonly reading: { readonly unsure: number; readonly cellTurns?: number[][]; readonly labels?: number[] } | null;
}

export function puzzleApi(id: string) {
  const loaded = (r: { backend?: string }) => {
    vision.loaded.add(id);
    if (r.backend) vision.backend = r.backend;
    vision.error = null;
  };
  const failed = (err: unknown) => {
    vision.error = err instanceof Error ? err.message : String(err);
    throw err;
  };
  return {
    health: async () => (await health()).puzzles[id],
    /** What this puzzle needs downloaded here, and how much of it this browser has. */
    files: () => ask<FilesState>('files', { puzzle: id }),
    /** Download what is missing (progress comes as 'download-progress' events on the document). */
    download: () => ask<FilesState>('download', { puzzle: id }),
    /** Delete this puzzle's files from this browser. */
    forgetFiles: () => ask<FilesState>('forget-files', { puzzle: id }),
    loadVision: () => ask<{ backend: string }>('load', { puzzle: id }).then(loaded, failed),
    locate: (photo: Blob, _name: string): Promise<Located> =>
      ask<Located & { backend: string }>('locate', { puzzle: id, photoId: photoId(photo), blob: photo }).then((r) => (loaded(r), r), failed),
    /** A live check is worthless late: give up on one that takes too long (the page sends the next frame). */
    check: (frame: Blob): Promise<Checked> =>
      Promise.race([ask<Checked>('check', { puzzle: id, blob: frame }), new Promise<never>((_, reject) => setTimeout(() => reject(new ApiError('The live check took too long.', 408)), 8000))]),
    scan(photos: { blob: Blob; name: string; quad?: number[][] }[], colours?: readonly number[]): Promise<unknown> {
      const want = id === 'megaminx' ? 12 : 6;
      if (photos.length !== want) return Promise.reject(new ApiError(`A scan is ${want === 12 ? 'twelve' : 'six'} photos, one of each face; got ${photos.length}.`, 422));
      return ask('scan', { puzzle: id, colours: colours ?? null, photos: photos.map((p) => ({ photoId: photoId(p.blob), blob: p.blob, name: p.name, quad: p.quad ?? null })) });
    },
    /** Load the solver's tables ahead of the first solve. */
    loadSolver: () => ask<PuzzleHealth['solver']>('solver-load', { puzzle: id }),
    /** One of the puzzle's endpoints (decode, solve, and its own extras), answered in the worker. */
    post: <T>(path: string, body: unknown): Promise<T> => ask<T>('post', { puzzle: id, path, body }),
  };
}

export type PuzzleApi = ReturnType<typeof puzzleApi>;
