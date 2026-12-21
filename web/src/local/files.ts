/**
 * The networks' and solvers' files (web/assets.json lists them with their sizes and sha256), downloaded only when the
 * visitor asks for a puzzle's, and kept in this browser's Cache Storage so a later visit downloads nothing.
 *
 * A download fetches all of a puzzle's files at once, the larger ones in pieces (byte ranges), several requests at a
 * time: one slow request no longer holds up the rest. Every file is checked against its sha256 before it is kept.
 * The files come from `cdn` in assets.json when it names one (a host that sends CORS headers: a commit of the Hugging
 * Face repository TirthPatel3223/puzzle-lens-assets), else from this site; ?cdn=0 takes this site's copies anyway.
 */
import manifest from '../../assets.json';

interface Asset {
  readonly path: string;
  readonly size: number;
  readonly sha256: string;
}

const ASSETS: ReadonlyMap<string, Asset> = new Map((manifest.files as Asset[]).map((f) => [f.path, f]));
const MANIFEST_CDN: string | null = (manifest as { cdn?: string }).cdn ?? null;
let CDN: string | null = MANIFEST_CDN;

/** Requests at a time, and the size of a piece of a large file. */
const PARALLEL = 6;
const PIECE = 4 << 20;
const TRIES = 3;
const STORE = 'puzzle-lens-files';

/** Each puzzle's folder of scanner networks (public/models/<dir>). */
const VISION_DIR: Readonly<Record<string, string>> = { 'maltese-gear-cube': 'maltese', 'tangram-cube-extreme': 'tangram', 'curvy-copter-plus': 'curvy', megaminx: 'megaminx' };
export const visionDir = (puzzle: string) => VISION_DIR[puzzle] ?? puzzle;

let base = '';
export function setBase(b: string, useCdn = true): void {
  base = b;
  CDN = useCdn ? MANIFEST_CDN : null;
}

export const listed = (path: string) => ASSETS.has(path);
const source = (path: string) => (CDN ? new URL(path, CDN).href : new URL(path, base).href);
/** The key a file is kept under: its path and its sha256, so a new version of a file is downloaded again. */
const key = (a: Asset) => new URL(`${a.path}?sha256=${a.sha256}`, base).href;

// ------------------------------------------------------------------------------------------ the store

/** Cache Storage where the browser has it (not in every private window): else the files last as long as the page. */
let storeP: Promise<Cache | null> | null = null;
const store = () => (storeP ??= (async () => {
  try {
    return await caches.open(STORE);
  } catch {
    return null;
  }
})());
const memory = new Map<string, ArrayBuffer>();

async function kept(a: Asset): Promise<ArrayBuffer | null> {
  const m = memory.get(key(a));
  if (m) return m;
  const r = await (await store())?.match(key(a));
  return r ? r.arrayBuffer() : null;
}

async function has(a: Asset): Promise<boolean> {
  if (memory.has(key(a))) return true;
  return !!(await (await store())?.match(key(a)));
}

async function keep(a: Asset, data: ArrayBuffer): Promise<void> {
  const s = await store();
  if (!s) return void memory.set(key(a), data);
  try {
    await s.put(key(a), new Response(data, { headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(data.byteLength) } }));
  } catch {
    // Out of room (or the browser refuses): this page still has it.
    memory.set(key(a), data);
    return;
  }
  // Older versions of the same file.
  for (const k of await s.keys()) {
    const u = new URL(k.url);
    if (u.pathname === new URL(a.path, base).pathname && k.url !== key(a)) await s.delete(k);
  }
}

// ------------------------------------------------------------------------------------------ downloads

export interface Progress {
  readonly done: number;
  readonly total: number;
}

/** A file's sha256, or null where the browser cannot tell (crypto.subtle is only there on https and localhost: a page
 * opened on plain http elsewhere checks each file's size alone). */
async function sha256(data: ArrayBuffer): Promise<string | null> {
  if (!globalThis.crypto?.subtle) return null;
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(d, (b) => b.toString(16).padStart(2, '0')).join('');
}

/** Download these files, all at once and in pieces, and keep them. `onProgress` hears bytes as they arrive. */
async function download(assets: readonly Asset[], onProgress: (p: Progress) => void): Promise<void> {
  const total = assets.reduce((s, a) => s + a.size, 0);
  let done = 0;
  const tell = () => onProgress({ done: Math.min(done, total), total });
  tell();
  // Each file is checked and kept as soon as its last piece is in: a download that stops part way keeps what it has.
  const pieces: { a: Asset; file: { buf: Uint8Array; left: number }; from: number; to: number }[] = [];
  for (const a of assets) {
    const file = { buf: new Uint8Array(a.size), left: Math.ceil(a.size / PIECE) || 1 };
    for (let from = 0; from < Math.max(a.size, 1); from += PIECE) pieces.push({ a, file, from, to: Math.min(a.size, from + PIECE) });
  }
  const keeping: Promise<void>[] = [];
  const finish = async (a: Asset, buf: Uint8Array) => {
    const sum = await sha256(buf.buffer as ArrayBuffer);
    if (sum !== null && sum !== a.sha256) throw new Error(`${a.path} arrived damaged (its sha256 is wrong); try again`);
    await keep(a, buf.buffer as ArrayBuffer);
  };

  async function fetchPiece(p: (typeof pieces)[number]): Promise<void> {
    const whole = p.from === 0 && p.to === p.a.size;
    for (let attempt = 1; ; attempt++) {
      let got = 0;
      try {
        const r = await fetch(source(p.a.path), whole ? {} : { headers: { Range: `bytes=${p.from}-${p.to - 1}` } });
        if (r.status === 200 && !whole) throw new Error('the server does not send parts of files');
        if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
        const reader = r.body.getReader();
        for (;;) {
          const { done: end, value } = await reader.read();
          if (end) break;
          if (p.from + got + value.length > p.to) throw new Error('more bytes than asked for');
          p.file.buf.set(value, p.from + got);
          got += value.length;
          done += value.length;
          tell();
        }
        if (got !== p.to - p.from) throw new Error(`${got} of ${p.to - p.from} bytes`);
        if (--p.file.left === 0) keeping.push(finish(p.a, p.file.buf));
        return;
      } catch (err) {
        done -= got;
        tell();
        if (attempt >= TRIES) throw new Error(`${p.a.path} could not be downloaded (${err instanceof Error ? err.message : String(err)})`);
        await new Promise((r) => setTimeout(r, 800 * attempt));
      }
    }
  }

  // The pieces of all the files share PARALLEL requests; small files first, so they are kept early.
  pieces.sort((x, y) => x.a.size - y.a.size || x.from - y.from);
  let next = 0;
  try {
    await Promise.all(
      Array.from({ length: Math.min(PARALLEL, pieces.length) }, async () => {
        while (next < pieces.length) await fetchPiece(pieces[next++]);
      }),
    );
  } finally {
    // Keep what was completed even when another file failed.
    const kept = await Promise.allSettled(keeping);
    const bad = kept.find((r) => r.status === 'rejected');
    if (bad) throw (bad as PromiseRejectedResult).reason;
  }
}

/** One download per file at a time: a file wanted again while it downloads waits for that download. */
const downloading = new Map<string, Promise<void>>();

async function ensure(assets: readonly Asset[], onProgress: (p: Progress) => void): Promise<void> {
  const missing: Asset[] = [];
  const waiting: Promise<void>[] = [];
  for (const a of assets) {
    const d = downloading.get(a.path);
    if (d) waiting.push(d);
    else if (!(await has(a))) missing.push(a);
  }
  if (missing.length) {
    const job = download(missing, onProgress);
    for (const a of missing) downloading.set(a.path, job);
    try {
      await job;
    } finally {
      for (const a of missing) downloading.delete(a.path);
    }
  } else onProgress({ done: 0, total: 0 });
  await Promise.all(waiting);
}

/** A file's bytes: kept, else downloaded now. A file assets.json does not list (one made locally) comes from this
 * site as before. */
export async function bytes(path: string): Promise<ArrayBuffer> {
  const a = ASSETS.get(path);
  if (!a) {
    const r = await fetch(new URL(path, base));
    if (!r.ok || (r.headers.get('content-type') ?? '').includes('text/html')) throw new Error(`${path} is missing`);
    return r.arrayBuffer();
  }
  const k = await kept(a);
  if (k) return k;
  await ensure([a], () => undefined);
  return (await kept(a))!;
}

// ------------------------------------------------------------------------------------------ a puzzle's files

/** What a puzzle needs on this device: its locator, the reader this device runs (the full one on WebGPU, the 8-bit one
 * on WebAssembly) and its solver's tables and networks (8-bit unless ?qnet=fp32). */
export function puzzleFiles(puzzle: string, opts: { gpu: boolean; int8Reader: boolean; fp32Solver: boolean }): Asset[] {
  const dir = `models/${visionDir(puzzle)}/`;
  const reader = opts.gpu || !opts.int8Reader || !ASSETS.has(`${dir}reader.int8.onnx`) ? `${dir}reader.onnx` : `${dir}reader.int8.onnx`;
  const out = [`${dir}locator.onnx`, reader].flatMap((p) => ASSETS.get(p) ?? []);
  for (const a of ASSETS.values()) {
    if (!a.path.startsWith(`solver/${puzzle}/`)) continue;
    if (a.path.endsWith('.onnx') && a.path.endsWith('.int8.onnx') === opts.fp32Solver) continue;
    out.push(a);
  }
  return out;
}

export interface FilesState {
  /** Bytes the puzzle needs here, and how many of them this browser has. */
  readonly total: number;
  readonly have: number;
  readonly files: number;
}

export async function filesState(assets: readonly Asset[]): Promise<FilesState> {
  let have = 0;
  for (const a of assets) if (await has(a)) have += a.size;
  return { total: assets.reduce((s, a) => s + a.size, 0), have, files: assets.length };
}

/** Delete a puzzle's files from this browser (every version of each, for any device). */
export async function forgetPuzzle(puzzle: string): Promise<void> {
  const mine = (path: string) => path.startsWith(`/models/${visionDir(puzzle)}/`) || path.startsWith(`/solver/${puzzle}/`);
  const root = new URL(base).pathname.replace(/\/$/, '');
  const rel = (url: string) => new URL(url).pathname.slice(root.length);
  for (const k of [...memory.keys()]) if (mine(rel(k))) memory.delete(k);
  const s = await store();
  if (s) for (const k of await s.keys()) if (mine(rel(k.url))) await s.delete(k);
}

/** Download what is missing of these files; progress counts the whole puzzle (what was kept already is done). */
export async function fetchAll(assets: readonly Asset[], onProgress: (p: Progress) => void): Promise<void> {
  const before = await filesState(assets);
  await ensure(assets, (p) => onProgress({ done: before.have + p.done, total: before.total }));
  onProgress({ done: before.total, total: before.total });
}
