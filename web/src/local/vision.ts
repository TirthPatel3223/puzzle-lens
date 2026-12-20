/**
 * Vision shared by every puzzle (scanner/vision.py): photo -> locator (the face's keypoints) -> crops cut on the face
 * -> reader -> probabilities -> the puzzle's decoder. The networks are ONNX exports (tools/export_onnx.py) run by
 * ONNX Runtime; which runtime is injected, so the page uses onnxruntime-web and the tests onnxruntime-node.
 */
import { type M3, type P2, type P3, type Picture, Pose, apply3, mul3, perspectiveTransform, picture, quadSide, resizeArea, resizeLinear, warp, warpAffine } from './cv';
import { Rng } from './util';

export const LOCATOR_INPUT = 320;
export const N_CLASSES = 8;
export const EMPTY = 6, HIDDEN = 7;

// ------------------------------------------------------------------------------------------ networks

export interface Feed { readonly data: Uint8Array; readonly dims: readonly number[] }
export interface Output { readonly data: Float32Array; readonly dims: readonly number[] }
/** One loaded network: named uint8 inputs in, named float outputs out. */
export interface Network { run(feeds: Record<string, Feed>): Promise<Record<string, Output>> }
/** Loads a puzzle's network by name ("locator" or "reader"). */
export type NetworkLoader = (puzzle: string, name: 'locator' | 'reader') => Promise<Network>;

/** Per map its centre of mass (K, 2) as fractions of the picture, and the mass within ~2 pixels of it (K). */
export function softArgmax(heat: Float32Array, k: number, h: number, w: number): { pts: P2[]; conf: number[] } {
  const pts: P2[] = [], conf: number[] = [];
  for (let m = 0; m < k; m++) {
    const o = m * h * w;
    let mx = -Infinity;
    for (let i = 0; i < h * w; i++) mx = Math.max(mx, heat[o + i]);
    const p = new Float64Array(h * w);
    let s = 0;
    for (let i = 0; i < h * w; i++) s += p[i] = Math.exp(heat[o + i] - mx);
    let x = 0, y = 0;
    for (let i = 0; i < h * w; i++) {
      p[i] /= s;
      x += p[i] * ((i % w) + 0.5) / w;
      y += p[i] * (Math.floor(i / w) + 0.5) / h;
    }
    let c = 0;
    const r2 = (2.5 / w) ** 2;
    for (let i = 0; i < h * w; i++) {
      const dx = ((i % w) + 0.5) / w - x, dy = (Math.floor(i / w) + 0.5) / h - y;
      if (dx * dx + dy * dy < r2) c += p[i];
    }
    pts.push([x, y]);
    conf.push(c);
  }
  return { pts, conf };
}

// ------------------------------------------------------------------------------------------ photos

/** Fit a picture into a black square: a point (x, y) lands at (x * scale + dx, y * scale + dy). */
export function letterbox(img: Picture, size = LOCATOR_INPUT): { square: Picture; scale: number; dx: number; dy: number } {
  const scale = size / Math.max(img.width, img.height);
  const nw = Math.max(1, Math.round(img.width * scale)), nh = Math.max(1, Math.round(img.height * scale));
  const small = scale < 1 ? resizeArea(img, nw, nh) : resizeLinear(img, nw, nh);
  const square = picture(size, size);
  const dx = Math.floor((size - nw) / 2), dy = Math.floor((size - nh) / 2);
  for (let y = 0; y < nh; y++) square.data.set(small.data.subarray(y * nw * 3, (y + 1) * nw * 3), ((y + dy) * size + dx) * 3);
  return { square, scale, dx, dy };
}

/** Shrink a large photo so the face is about ``facePx`` across (crops then sample it without aliasing). */
export function preparePhoto(img: Picture, quad: readonly P2[], facePx = 640): { img: Picture; quad: P2[] } {
  const side = quadSide(quad);
  if (side <= facePx * 1.25) return { img, quad: quad.map((p) => [p[0], p[1]]) };
  const f = facePx / side;
  // cv2.resize(fx=f) rounds the size
  return { img: resizeArea(img, Math.round(img.width * f), Math.round(img.height * f)), quad: quad.map((p) => [p[0] * f, p[1] * f]) };
}

/** HWC uint8 crops -> one CHW block appended to ``out`` at ``offset``. */
function toCHW(p: Picture, out: Uint8Array, offset: number): void {
  const n = p.width * p.height;
  for (let i = 0; i < n; i++) {
    out[offset + i] = p.data[i * 3];
    out[offset + n + i] = p.data[i * 3 + 1];
    out[offset + 2 * n + i] = p.data[i * 3 + 2];
  }
}

/** A reading (n, 8) as log-likelihoods over (colour 0-5, empty) (n, 7); hidden: a sticker of unknown colour. */
export function evidence(probs: Float64Array): Float64Array {
  const n = probs.length / N_CLASSES;
  const out = new Float64Array(n * 7);
  for (let i = 0; i < n; i++) {
    const h = probs[i * 8 + HIDDEN] / 6;
    for (let c = 0; c < 6; c++) out[i * 7 + c] = Math.log(Math.min(1, Math.max(1e-9, probs[i * 8 + c] + h)));
    out[i * 7 + EMPTY] = Math.log(Math.min(1, Math.max(1e-9, probs[i * 8 + EMPTY])));
  }
  return out;
}

/** Per puzzle position, normalised log-probabilities over (colour 0-5, empty) from every photo that shows it;
 * rows[i] is the puzzle position of each face position of photo i. */
export function assemble(evid: readonly Float64Array[], rows: readonly (readonly number[])[], nPositions: number): Float64Array {
  const logp = new Float64Array(nPositions * 7);
  evid.forEach((e, i) => rows[i].forEach((p, j) => { for (let c = 0; c < 7; c++) logp[p * 7 + c] += e[j * 7 + c]; }));
  for (let p = 0; p < nPositions; p++) {
    let m = -Infinity;
    for (let c = 0; c < 7; c++) m = Math.max(m, logp[p * 7 + c]);
    let s = 0;
    for (let c = 0; c < 7; c++) s += Math.exp(logp[p * 7 + c] - m);
    const z = m + Math.log(s);
    for (let c = 0; c < 7; c++) logp[p * 7 + c] -= z;
  }
  return logp;
}

/** Argmax per row of an (n, k) matrix. */
export function rowArgmax(a: ArrayLike<number>, k: number): number[] {
  const out: number[] = [];
  for (let r = 0; r < a.length; r += k) {
    let b = 0;
    for (let j = 1; j < k; j++) if (a[r + j] > a[r + b]) b = j;
    out.push(b);
  }
  return out;
}

export function rowMax(a: ArrayLike<number>, k: number): number[] {
  const out: number[] = [];
  for (let r = 0; r < a.length; r += k) {
    let b = -Infinity;
    for (let j = 0; j < k; j++) b = Math.max(b, a[r + j]);
    out.push(b);
  }
  return out;
}

// ------------------------------------------------------------------------------------------ face geometry

const cross = (a: readonly number[], b: readonly number[]): P3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: readonly number[]) => Math.hypot(a[0], a[1], a[2]);

/** The positions a face photo shows, in the face's frame (x right, y up, z out; the face plane is z = 0). */
export class FaceGeometry {
  constructor(
    readonly centre: P3[], readonly normal: P3[], readonly u: P3[], readonly w: P3[], readonly half: number[], readonly flat: boolean[],
    /** Per face (and turn): the puzzle position of each face position. */
    readonly positionOf: number[][] | number[][][],
  ) {}

  get n(): number {
    return this.centre.length;
  }

  /** Crop frames: right is the face's right laid into the sticker plane; the half-width covers the sticker. */
  static build(centre: P3[], normal: P3[], polygons: number[][][], scale: number, pad: number, lo: number, positionOf: number[][] | number[][][]): FaceGeometry {
    const u: P3[] = [], w: P3[] = [], half: number[] = [];
    normal.forEach((nj, j) => {
      let x: P3 = [1 - nj[0] * nj[0], -nj[1] * nj[0], -nj[2] * nj[0]];
      if (norm(x) < 1e-6) x = [-nj[0] * nj[1], 1 - nj[1] * nj[1], -nj[2] * nj[1]];
      const l = norm(x);
      u.push([x[0] / l, x[1] / l, x[2] / l]);
      w.push(cross(nj, u[j]));
      const poly = polygons[j];
      const c = [0, 1, 2].map((a) => poly.reduce((s, p) => s + p[a], 0) / poly.length);
      const r = Math.max(...poly.map((p) => norm([p[0] - c[0], p[1] - c[1], p[2] - c[2]])));
      half.push(Math.min(0.42, Math.max(lo, scale * r + pad)));
    });
    return new FaceGeometry(centre, normal, u, w, half, normal.map((n) => n[2] > 0.999), positionOf);
  }

  /** Each position cut out as a square in its own sticker's plane, as CHW blocks written into ``out`` at ``offset``. */
  crops(img: Picture, pose: Pose, size: number, out: Uint8Array, offset: number): void {
    const a = -0.5, b = size - 0.5;
    const dst: P2[] = [[a, a], [b, a], [b, b], [a, b]];
    for (let j = 0; j < this.n; j++) {
      const c = this.centre[j], u = this.u[j], w = this.w[j], h = this.half[j];
      const corners = [[-1, 1], [1, 1], [1, -1], [-1, -1]].map(([su, sw]) => [0, 1, 2].map((k) => c[k] + su * h * u[k] + sw * h * w[k]));
      const src = pose.project(corners);
      toCHW(warp(img, perspectiveTransform(dst, src), size), out, offset + j * 3 * size * size);
    }
  }
}

// ------------------------------------------------------------------------------------------ a puzzle's networks

export interface Batch { crops: Feed; context: Feed }

/** A puzzle's locator and reader: locating (a first look at the whole photo, then a closer look round the face) and
 * cutting crops for the reader (``looks`` times with the keypoints nudged; readings averaged). */
export abstract class Vision {
  abstract readonly key: string;
  /** The closer look's window, in face sizes. */
  grow = 1.75;
  private locatorNet: Promise<Network> | null = null;
  private readerNet: Promise<Network> | null = null;

  constructor(protected readonly loader: NetworkLoader) {}

  locator(): Promise<Network> {
    return (this.locatorNet ??= this.loader(this.key, 'locator'));
  }

  reader(): Promise<Network> {
    return (this.readerNet ??= this.loader(this.key, 'reader'));
  }

  /** Start loading both networks. */
  load(): Promise<unknown> {
    return Promise.all([this.locator(), this.reader()]);
  }

  /** Keypoints (fractions of the square) and confidences from the locator's heatmaps. */
  peaks(heat: Float32Array, dims: readonly number[]): { pts: P2[]; conf: number[] } {
    return softArgmax(heat, dims[1], dims[2], dims[3]);
  }

  accept(refined: P2[], quad: P2[]): boolean {
    return Math.max(...refined.map((p, i) => Math.max(Math.abs(p[0] - quad[i][0]), Math.abs(p[1] - quad[i][1])))) < 0.35 * quadSide(quad);
  }

  private async look(square: Picture): Promise<{ pts: P2[]; conf: number[] }> {
    const data = new Uint8Array(3 * square.width * square.height);
    toCHW(square, data, 0);
    const out = (await (await this.locator()).run({ image: { data, dims: [1, 3, square.height, square.width] } })).heatmap;
    const { pts, conf } = this.peaks(out.data, out.dims);
    return { pts: pts.map(([x, y]) => [x * square.width, y * square.height]), conf };
  }

  /** The face's four keypoints in pixels and a confidence in 0-1. */
  async locate(img: Picture, passes = 2): Promise<{ quad: P2[]; confidence: number }> {
    const s = LOCATOR_INPUT;
    const { square, scale, dx, dy } = letterbox(img, s);
    let { pts, conf } = await this.look(square);
    let quad: P2[] = pts.map(([x, y]) => [(x - dx) / scale, (y - dy) / scale]);
    let confidence = Math.min(...conf);
    for (let i = 0; i < Math.max(0, passes - 1); i++) {
      const xs = quad.map((p) => p[0]), ys = quad.map((p) => p[1]);
      const lo = [Math.min(...xs), Math.min(...ys)], hi = [Math.max(...xs), Math.max(...ys)];
      const side = this.grow * Math.max(hi[0] - lo[0], hi[1] - lo[1]);
      if (side < 8) break;
      const k = s / side;
      const cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2;
      const m = [[k, 0, s / 2 - k * cx], [0, k, s / 2 - k * cy]];
      ({ pts, conf } = await this.look(warpAffine(img, m, s)));
      const refined: P2[] = pts.map(([x, y]) => [(x - m[0][2]) / k, (y - m[1][2]) / k]);
      if (Math.min(...conf) >= 0.5 * confidence && this.accept(refined, quad)) {
        quad = refined;
        confidence = Math.max(confidence, Math.min(...conf));
      }
    }
    return { quad, confidence };
  }

  /** The reader's inputs for looks ``from`` to ``looks`` - 1 (look 0 exact, the rest with the keypoints nudged; the
   * nudges do not depend on ``from``). ``cut`` writes one look's crops and context. */
  batch(img0: Picture, quad0: readonly P2[], n: number, crop: number, ctx: number, looks: number, facePx: number,
    cut: (img: Picture, quad: P2[], crops: Uint8Array, cOff: number, context: Uint8Array, xOff: number) => void, jitter = 0.006, from = 0): Batch {
    const { img, quad } = this.prepared(img0, quad0, facePx);
    const rng = new Rng(12345);
    const side = quadSide(quad);
    const L = Math.max(1, looks) - from;
    const crops = new Uint8Array(L * n * 3 * crop * crop), context = new Uint8Array(L * 3 * ctx * ctx);
    for (let i = 0; i < from + L; i++) {
      const q: P2[] = i === 0 ? quad : quad.map((p) => [p[0] + rng.normal(jitter * side), p[1] + rng.normal(jitter * side)]);
      if (i >= from) cut(img, q, crops, (i - from) * n * 3 * crop * crop, context, (i - from) * 3 * ctx * ctx);
    }
    return { crops: { data: crops, dims: [L, n, 3, crop, crop] }, context: { data: context, dims: [L, 3, ctx, ctx] } };
  }

  /** Each photo shrunk for reading (preparePhoto), kept: a scan reads a photo several times, and shrinking a whole
   * photo is not free. */
  private readonly shrunk = new WeakMap<Picture, { f: number; small: Picture }>();
  protected prepared(img: Picture, quad: readonly P2[], facePx: number): { img: Picture; quad: P2[] } {
    const side = quadSide(quad);
    if (side <= facePx * 1.25) return preparePhoto(img, quad, facePx);
    const f = facePx / side;
    let hit = this.shrunk.get(img);
    // the same scale up to rounding (the same quad listed from another corner)
    if (!hit || Math.abs(hit.f - f) > 1e-12 * f) this.shrunk.set(img, (hit = { f, small: preparePhoto(img, quad, facePx).img }));
    return { img: hit.small, quad: quad.map((p) => [p[0] * hit!.f, p[1] * hit!.f]) };
  }

  /** The photo shrunk for a flattened picture of the face (``facePx`` across), from the one shrunk for reading
   * (``readPx``) when that is at hand: for the page only, so shrinking twice is fine. */
  protected forPicture(img: Picture, quad: readonly P2[], readPx: number, facePx: number): { img: Picture; quad: P2[] } {
    const r = this.prepared(img, quad, readPx);
    return preparePhoto(r.img, r.quad, facePx);
  }

  /** Each photo's reader outputs, per quad and per look, so reading it again with more looks runs only the new ones;
   * and the reads still running (one read ahead of the scan is waited for, not repeated). */
  private readonly looksSeen = new WeakMap<Picture, Map<string, Record<string, Float32Array>[]>>();
  private readonly running = new WeakMap<Picture, Map<string, Promise<unknown>>>();

  /** The reader's outputs averaged over the first ``looks`` looks at the face inside ``quad`` (see ``batch``); looks
   * already run on the same photo and quad are not run again, so a one-look read followed by a full one costs no
   * more than the full one. */
  async readLooks(img: Picture, quad: readonly P2[], n: number, crop: number, ctx: number, looks: number, facePx: number,
    cut: (img: Picture, quad: P2[], crops: Uint8Array, cOff: number, context: Uint8Array, xOff: number) => void): Promise<Record<string, Float64Array>> {
    const L = Math.max(1, looks);
    const key = `${quad.flat().join(',')}|${facePx}`;
    let seen = this.looksSeen.get(img), running = this.running.get(img);
    if (!seen) this.looksSeen.set(img, (seen = new Map()));
    if (!running) this.running.set(img, (running = new Map()));
    for (let r = running.get(key); r; r = running.get(key)) await r.catch(() => undefined);
    const have = seen.get(key) ?? [];
    if (have.length < L) {
      const job = (async () => {
        const b = this.batch(img, quad, n, crop, ctx, L, facePx, cut, 0.006, have.length);
        const out = await (await this.reader()).run({ crops: b.crops, context: b.context });
        const fresh = L - have.length;
        for (let l = 0; l < fresh; l++)
          have.push(Object.fromEntries(Object.entries(out).map(([k, o]) => {
            const per = o.data.length / fresh;
            return [k, o.data.slice(l * per, (l + 1) * per)];
          })));
        seen.set(key, have);
      })();
      running.set(key, job);
      try {
        await job;
      } finally {
        running.delete(key);
      }
    }
    return Object.fromEntries(Object.keys(have[0]).map((k) => {
      const mean = new Float64Array(have[0][k].length);
      for (let l = 0; l < L; l++) {
        const d = have[l][k];
        for (let i = 0; i < mean.length; i++) mean[i] += d[i] / L;
      }
      return [k, mean];
    }));
  }

}

/** Write a warped context picture (CHW) into ``out``. */
export function writeContext(img: Picture, h: M3, size: number, out: Uint8Array, offset: number): void {
  toCHW(warp(img, h, size), out, offset);
}

/** Mean over the first axis of an (L, rest...) output: (rest...) as float64. */
export function meanLooks(o: Output): Float64Array {
  const L = o.dims[0], per = o.data.length / L;
  const out = new Float64Array(per);
  for (let l = 0; l < L; l++) for (let i = 0; i < per; i++) out[i] += o.data[l * per + i] / L;
  return out;
}

export { apply3, mul3 };
