/**
 * What the page asks of the scanner. Photos, live checks, scans and decodes run in this browser, in a Web Worker
 * (web/src/local/worker.ts: the networks on ONNX Runtime Web, the decoders in TypeScript); only solving goes to the
 * Python server (scanner/server.py, endpoints under api/<puzzle id>/), and the page works without it until a solve
 * is asked for.
 */
export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

const NO_SERVER = 'Solving needs the Puzzle Lens server, and it is not answering. Start it in the Cube_Scanner folder with:  python -m scanner serve  (scanning and checking work without it).';

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`api/${path}`, init);
  } catch {
    throw new ApiError(NO_SERVER, 0);
  }
  if (res.status === 502 || res.status === 504 || res.status === 404) throw new ApiError(NO_SERVER, res.status);
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const d = body?.detail;
    throw new ApiError(typeof d === 'string' ? d : Array.isArray(d) ? d.map((x) => x.msg ?? JSON.stringify(x)).join('; ') : `The server answered ${res.status}.`, res.status);
  }
  return body as T;
}

const json = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

// ------------------------------------------------------------------------------------------ the worker

interface Picture { width: number; height: number; data: Uint8ClampedArray }

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

function getWorker(): Worker {
  if (!worker) {
    worker = new Worker(new URL('./local/worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent) => {
      const m = e.data;
      if (m.progress) return void document.dispatchEvent(new CustomEvent('scan-progress', { detail: m.progress }));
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
    void ask('init', { base: document.baseURI, search: location.search });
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
  /** Is the solving server answering? */
  readonly server: boolean;
  readonly puzzles: Readonly<Record<string, PuzzleHealth>>;
}

const vision = { loaded: new Set<string>(), backend: null as string | null, error: null as string | null };

/** The browser's vision and the server's solvers (the server may be absent). */
export async function health(): Promise<Health> {
  let server: { version: string; puzzles: Record<string, { solver: PuzzleHealth['solver'] }> } | null = null;
  try {
    server = await call('health', { signal: AbortSignal.timeout(2500) });
  } catch {
    server = null;
  }
  const puzzles: Record<string, PuzzleHealth> = {};
  for (const id of ['maltese-gear-cube', 'tangram-cube-extreme', 'curvy-copter-plus']) {
    puzzles[id] = {
      solver: server?.puzzles?.[id]?.solver ?? { state: 'missing', detail: 'No solving server' },
      vision: { locator: true, reader: true, loaded: vision.loaded.has(id), device: vision.backend, error: vision.error },
    };
  }
  return { version: server?.version ?? 'browser', server: !!server, puzzles };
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
    loadVision: () => ask<{ backend: string }>('load', { puzzle: id }).then(loaded, failed),
    locate: (photo: Blob, _name: string): Promise<Located> =>
      ask<Located & { backend: string }>('locate', { puzzle: id, photoId: photoId(photo), blob: photo }).then((r) => (loaded(r), r), failed),
    /** A live check is worthless late: give up on one that takes too long (the page sends the next frame). */
    check: (frame: Blob): Promise<Checked> =>
      Promise.race([ask<Checked>('check', { puzzle: id, blob: frame }), new Promise<never>((_, reject) => setTimeout(() => reject(new ApiError('The live check took too long.', 408)), 8000))]),
    scan(photos: { blob: Blob; name: string; quad?: number[][] }[], colours?: readonly number[]): Promise<unknown> {
      if (photos.length !== 6) return Promise.reject(new ApiError(`A scan is six photos, one of each face; got ${photos.length}.`, 422));
      return ask('scan', { puzzle: id, colours: colours ?? null, photos: photos.map((p) => ({ photoId: photoId(p.blob), blob: p.blob, name: p.name, quad: p.quad ?? null })) });
    },
    /** POST a JSON body to one of the puzzle's endpoints: solve goes to the server, the rest is answered here. */
    post: <T>(path: string, body: unknown): Promise<T> => (path === 'solve' ? call<T>(`${id}/${path}`, json(body)) : ask<T>('post', { puzzle: id, path, body })),
  };
}

export type PuzzleApi = ReturnType<typeof puzzleApi>;
