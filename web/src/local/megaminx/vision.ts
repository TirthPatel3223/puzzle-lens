/**
 * Twelve face-on photos of a Megaminx in, the decoded state out (scanner/megaminx/vision.py, the same steps).
 *
 * The locator finds the photographed face's five corners (one heatmap, the five strongest peaks), put in picture
 * order; the camera's pose follows (IPPE on the five). The reader reads the face's 66 positions (its own 11 stickers,
 * its five neighbours' 55): twelve colours or hidden. The centres never move and each has its own colour, so they say
 * which face each photo shows, which way up, and the puzzle's colour scheme: a beam search with each photo in turn
 * taken to show U upright, the scheme and the faces improved in turn, the best few fits decoded in full.
 */
import { type P2, type P3, type Picture, facePose, perspectiveTransform, planeHomography, quadSide, warp, apply3, inv3 } from '../cv';
import { assignMax } from '../hungarian';
import { mod, range } from '../util';
import { FaceGeometry, type NetworkLoader, Vision, writeContext } from '../vision';
import { midpoints } from '../curvy/vision';
import { type MegaminxDecode, type MegaminxLayout, N_COLOURS, decodeLogp, loadLayout } from './layout';

const CIRCUMRADIUS = 0.76393;
export const FACE_KEYPOINTS: P3[] = range(5).map((t) => [CIRCUMRADIUS * Math.cos(((90 - 72 * t) * Math.PI) / 180), CIRCUMRADIUS * Math.sin(((90 - 72 * t) * Math.PI) / 180), 0]);
export const CROP = 64, CONTEXT = 128, CONTEXT_HALF = 1.35;
export const N_CLASSES = 13, HIDDEN = 12;
export const DOUBT_NATS = 10;
export const LOOKS = 3;
const BEAM = 48, CANDIDATES = 4, FACE_PX = 420;

const sub = (a: readonly number[], b: readonly number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: readonly number[], b: readonly number[]): P3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (v: readonly number[]): P3 => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
};

export function frameRows(lay: MegaminxLayout, face: number, turn: number): number[][] {
  const n = lay.faceNormal[face];
  const up = unit(sub(lay.faceVertices[face][turn], n));
  return [cross(up, n), up, n];
}

export function faceGeometry(lay: MegaminxLayout): FaceGeometry {
  const frame = (f: number, t: number) => {
    const sel = range(lay.nPositions).filter((p) => dot(lay.normal[p], lay.faceNormal[f]) >= lay.faceMinCos);
    const r = frameRows(lay, f, t);
    const c = sel.map((p) => { const d = sub(lay.centre[p], lay.faceNormal[f]); return [dot(r[0], d), dot(r[1], d), dot(r[2], d)] as P3; });
    const n = sel.map((p) => [dot(r[0], lay.normal[p]), dot(r[1], lay.normal[p]), dot(r[2], lay.normal[p])] as P3);
    return { sel, c, n };
  };
  const key = (c: readonly number[], n: readonly number[]) => [...c.map((x) => Math.round(x * 200)), ...n.map((x) => Math.round(x * 1000))].map((x) => x + 0).join(',');
  const f0 = frame(0, 0);
  const r3 = (x: number) => Math.round(x * 1e3) / 1e3;
  const order = range(f0.sel.length).sort((i, j) => {
    const a = [f0.n[i][2] < 0.999 ? 1 : 0, -r3(f0.c[i][1]), r3(f0.c[i][0])], b = [f0.n[j][2] < 0.999 ? 1 : 0, -r3(f0.c[j][1]), r3(f0.c[j][0])];
    for (let k = 0; k < 3; k++) if (a[k] !== b[k]) return a[k] - b[k];
    return i - j;
  });
  const centre = order.map((j) => f0.c[j]), normal = order.map((j) => f0.n[j]);
  const keys = order.map((j) => key(f0.c[j], f0.n[j]));
  const positionOf = range(12).map((f) => range(5).map((t) => {
    const fr = frame(f, t);
    const where = new Map(fr.sel.map((p, j) => [key(fr.c[j], fr.n[j]), p]));
    return keys.map((k) => {
      const p = where.get(k);
      if (p === undefined) throw new Error(`face ${f} turned ${t} does not show face U's positions`);
      return p;
    });
  }));
  // Crop frames as scanner/megaminx/vision.py: up is the picture's up laid into the sticker's plane.
  const r0 = frameRows(lay, 0, 0);
  const u: P3[] = [], w: P3[] = [], half: number[] = [];
  normal.forEach((nj, j) => {
    let y: P3 = [-nj[0] * nj[1], 1 - nj[1] * nj[1], -nj[2] * nj[1]];
    if (Math.hypot(...y) < 1e-6) y = [1 - nj[0] * nj[0], -nj[1] * nj[0], -nj[2] * nj[0]];
    w.push(unit(y));
    u.push(cross(w[j], nj));
    const poly = lay.polygons[f0.sel[order[j]]].map((p) => { const d = sub(p, lay.faceNormal[0]); return [dot(r0[0], d), dot(r0[1], d), dot(r0[2], d)]; });
    const c = [0, 1, 2].map((a) => poly.reduce((s, p) => s + p[a], 0) / poly.length);
    const reach = Math.max(...poly.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])));
    half.push(Math.min(0.3, Math.max(0.08, 0.9 * reach + 0.03)));
  });
  return new FaceGeometry(centre, normal, u, w, half, normal.map((n) => n[2] > 0.999), positionOf);
}

/** Five keypoints: the one nearest straight up from their centre first, then clockwise. */
export function pictureOrder(points: readonly P2[]): P2[] {
  const c = [0, 1].map((k) => points.reduce((s, p) => s + p[k], 0) / points.length);
  const ang = points.map((p) => mod(Math.atan2(p[0] - c[0], -(p[1] - c[1])) + Math.PI / 5, 2 * Math.PI));
  return range(points.length).sort((i, j) => ang[i] - ang[j] || i - j).map((i) => points[i]);
}

/** A reading (66 x 13) as log-likelihoods over the 12 colours (66 x 12): hidden is a sticker of unknown colour. */
export function evidence(probs: Float64Array): Float64Array {
  const n = probs.length / N_CLASSES, out = new Float64Array(n * N_COLOURS);
  for (let i = 0; i < n; i++) {
    const h = probs[i * N_CLASSES + HIDDEN] / N_COLOURS;
    for (let c = 0; c < N_COLOURS; c++) out[i * N_COLOURS + c] = Math.log(Math.min(1, Math.max(1e-9, probs[i * N_CLASSES + c] + h)));
  }
  return out;
}

/** Per puzzle position, normalised log-probabilities over the 12 colours from every photo (frame = face * 5 + turn). */
export function assemble(evid: readonly Float64Array[], frames: readonly number[], geom: FaceGeometry, nPositions: number): Float64Array {
  const logp = new Float64Array(nPositions * N_COLOURS);
  const rows = geom.positionOf as number[][][];
  evid.forEach((e, i) => rows[Math.floor(frames[i] / 5)][frames[i] % 5].forEach((p, j) => {
    for (let c = 0; c < N_COLOURS; c++) logp[p * N_COLOURS + c] += e[j * N_COLOURS + c];
  }));
  for (let p = 0; p < nPositions; p++) {
    let m = -Infinity;
    for (let c = 0; c < N_COLOURS; c++) m = Math.max(m, logp[p * N_COLOURS + c]);
    let s = 0;
    for (let c = 0; c < N_COLOURS; c++) s += Math.exp(logp[p * N_COLOURS + c] - m);
    const z = m + Math.log(s);
    for (let c = 0; c < N_COLOURS; c++) logp[p * N_COLOURS + c] -= z;
  }
  return logp;
}

type Hyp = { score: number; frames: number[]; paint: number[] };

/** The 60 (face, turn) frames, how a turn of the whole puzzle acts on them, and which centres each shows. */
export class Fitting {
  readonly act: number[][];
  readonly faceOf: number[][];
  readonly rot: number[][][];
  private readonly centres: { j: number[]; g: number[] }[];

  constructor(lay: MegaminxLayout, geom: FaceGeometry) {
    const frames = range(60).map((k) => frameRows(lay, Math.floor(k / 5), k % 5));
    // R_r = F_r^T F_0
    this.rot = frames.map((F) => [0, 1, 2].map((i) => [0, 1, 2].map((k) => F[0][i] * frames[0][0][k] + F[1][i] * frames[0][1][k] + F[2][i] * frames[0][2][k])));
    this.act = this.rot.map((R) => frames.map((F) => {
      // F R^T: row a = R applied to F's row a
      const moved = F.map((row) => [0, 1, 2].map((i) => dot(R[i], row)));
      let best = 0, bd = Infinity;
      frames.forEach((G, k) => {
        let d = 0;
        for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) d += Math.abs(moved[a][b] - G[a][b]);
        if (d < bd) (bd = d), (best = k);
      });
      return best;
    }));
    this.faceOf = this.rot.map((R) => range(12).map((g) => {
      const v = [0, 1, 2].map((i) => dot(R[i], lay.faceNormal[g]));
      let best = 0;
      for (let f = 1; f < 12; f++) if (dot(lay.faceNormal[f], v) > dot(lay.faceNormal[best], v)) best = f;
      return best;
    }));
    const rows = geom.positionOf as number[][][];
    this.centres = range(60).map((k) => {
      const f = Math.floor(k / 5), pos = rows[f][k % 5];
      const g = [f, ...lay.faceNeighbours[f]];
      return { j: g.map((x) => pos.indexOf(lay.faceCentre[x])), g };
    });
  }

  private centreScore(e: Float64Array, k: number, paint: readonly number[]): number {
    const { j, g } = this.centres[k];
    let s = 0;
    j.forEach((jj, i) => (s += e[jj * N_COLOURS + paint[g[i]]]));
    return s;
  }

  private extend(e: Float64Array, k: number, paint: readonly number[]): [number, number[]] {
    const { j, g } = this.centres[k];
    const p = paint.slice(), free = new Array(12).fill(true);
    for (const c of p) if (c >= 0) free[c] = false;
    let score = 0;
    j.forEach((jj, i) => {
      if (p[g[i]] < 0) {
        let c = -1;
        for (let x = 0; x < 12; x++) if (free[x] && (c < 0 || e[jj * N_COLOURS + x] > e[jj * N_COLOURS + c])) c = x;
        p[g[i]] = c;
        free[c] = false;
      }
      score += e[jj * N_COLOURS + p[g[i]]];
    });
    return [score, p];
  }

  search(evid: readonly Float64Array[], anchor: number): Hyp[] {
    const n = evid.length;
    const [s0, p0] = this.extend(evid[anchor], 0, new Array(12).fill(-1));
    let beams: { score: number; frames: Map<number, number>; paint: number[] }[] = [{ score: s0, frames: new Map([[anchor, 0]]), paint: p0 }];
    for (const i of range(n).filter((x) => x !== anchor)) {
      const next: typeof beams = [];
      for (const b of beams) {
        const used = new Set([...b.frames.values()].map((k) => Math.floor(k / 5)));
        for (let k = 0; k < 60; k++) {
          if (used.has(Math.floor(k / 5))) continue;
          const [gain, p2] = this.extend(evid[i], k, b.paint);
          next.push({ score: b.score + gain, frames: new Map([...b.frames, [i, k]]), paint: p2 });
        }
      }
      next.sort((a, b) => b.score - a.score);
      beams = next.slice(0, BEAM);
    }
    return beams.slice(0, 4).map((b) => this.refine(evid, range(n).map((i) => b.frames.get(i)!), anchor)).sort((a, b) => b.score - a.score);
  }

  private refine(evid: readonly Float64Array[], frames: number[], anchor: number): Hyp {
    let paint: number[] = [];
    for (let it = 0; it < 4; it++) {
      const cost = new Float64Array(144);
      evid.forEach((e, i) => {
        const { j, g } = this.centres[frames[i]];
        j.forEach((jj, a) => { for (let c = 0; c < 12; c++) cost[g[a] * 12 + c] += e[jj * N_COLOURS + c]; });
      });
      paint = Array.from(assignMax(cost, 12));
      const n = evid.length;
      const scoreF = new Float64Array(n * 12), bestT = new Int32Array(n * 12);
      evid.forEach((e, i) => {
        for (let f = 0; f < 12; f++) {
          let bs = -Infinity, bt = 0;
          for (let t = 0; t < 5; t++) {
            const s = this.centreScore(e, f * 5 + t, paint);
            if (s > bs) (bs = s), (bt = t);
          }
          scoreF[i * 12 + f] = i === anchor ? (f === Math.floor(frames[anchor] / 5) ? 1e9 : -1e9) : bs;
          bestT[i * 12 + f] = bt;
        }
      });
      // photos to faces (n <= 12: pad to a square with rows that score nothing)
      const sq = new Float64Array(144);
      for (let i = 0; i < 12; i++) for (let f = 0; f < 12; f++) sq[i * 12 + f] = i < n ? scoreF[i * 12 + f] : 0;
      const pick = assignMax(sq, 12);
      const next = range(n).map((i) => (i === anchor ? frames[anchor] : pick[i] * 5 + bestT[i * 12 + pick[i]]));
      if (next.every((k, i) => k === frames[i])) break;
      frames = next;
    }
    return { score: evid.reduce((s, e, i) => s + this.centreScore(e, frames[i], paint), 0), frames, paint };
  }

  held(frames: readonly number[], paint: readonly number[]): { frames: number[]; paint: number[] } {
    let best: { key: number[]; r: number; p2: number[] } | null = null;
    for (let r = 0; r < 60; r++) {
      const p2 = new Array<number>(12);
      paint.forEach((c, g) => (p2[this.faceOf[r][g]] = c));
      const key = [-p2.filter((c, f) => c === f).length, ...p2];
      const i = best ? key.findIndex((x, k) => x !== best!.key[k]) : -1;
      if (!best || (i >= 0 && key[i] < best.key[i])) best = { key, r, p2 };
    }
    return { frames: frames.map((k) => this.act[best!.r][k]), paint: best!.p2 };
  }
}

export interface Answer { frames: number[]; paint: number[]; decode: MegaminxDecode; margin: number }

export class MegaminxVision extends Vision {
  readonly key = 'megaminx';
  readonly fit: Fitting;

  private constructor(loader: NetworkLoader, readonly layout: MegaminxLayout, readonly geom: FaceGeometry) {
    super(loader);
    this.grow = 2.4;
    this.fit = new Fitting(layout, geom);
  }

  static async create(loader: NetworkLoader): Promise<MegaminxVision> {
    const lay = await loadLayout();
    return new MegaminxVision(loader, lay, faceGeometry(lay));
  }

  peaks(heat: Float32Array, dims: readonly number[]) {
    return midpoints(heat, dims[2], dims[3], 5);
  }

  accept(refined: P2[], quad: P2[]): boolean {
    return Math.max(...refined.map((p) => Math.min(...quad.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1]))))) < 0.3 * quadSide(quad);
  }

  async locate(img: Picture, passes = 2): Promise<{ quad: P2[]; confidence: number }> {
    const r = await super.locate(img, passes);
    return { quad: pictureOrder(r.quad), confidence: r.confidence };
  }

  private cut = (img: Picture, quad: P2[], crops: Uint8Array, cOff: number, context: Uint8Array, xOff: number) => {
    this.geom.crops(img, facePose(FACE_KEYPOINTS, quad, img.width, img.height, true), CROP, crops, cOff);
    writeContext(img, planeHomography(FACE_KEYPOINTS, quad, CONTEXT, CONTEXT_HALF), CONTEXT, context, xOff);
  };

  /** (66 x 13) probabilities for the face whose corners are ``quad`` (picture order). */
  async read(img: Picture, quad: readonly P2[], looks = LOOKS): Promise<Float64Array> {
    const out = await this.readLooks(img, quad, this.geom.n, CROP, CONTEXT, looks, FACE_PX, this.cut);
    return out.probs;
  }

  find(readings: readonly Float64Array[]): Answer {
    const evid = readings.map(evidence);
    const seen = new Map<string, Hyp>();
    for (let a = 0; a < evid.length; a++) {
      for (const h of this.fit.search(evid, a).slice(0, 2)) {
        const held = this.fit.held(h.frames, h.paint);
        const key = [...held.frames, ...held.paint].join(',');
        const old = seen.get(key);
        if (!old || old.score < h.score) seen.set(key, { score: h.score, frames: held.frames, paint: held.paint });
      }
    }
    const decoded = (h: Hyp, logp: Float64Array) => {
      const model = new Float64Array(logp.length);
      for (let p = 0; p < this.layout.nPositions; p++) for (let c = 0; c < N_COLOURS; c++) model[p * N_COLOURS + c] = logp[p * N_COLOURS + h.paint[c]];
      return { h, d: decodeLogp(model, this.layout) };
    };
    const tried = [...seen.values()].sort((a, b) => b.score - a.score).slice(0, CANDIDATES)
      .map((h) => decoded(h, assemble(evid, h.frames, this.geom, this.layout.nPositions))).sort((a, b) => b.d.loglik - a.d.loglik);
    // Two look-alike colours (white and cream, blue and light blue, ...) can be taken for each other throughout,
    // centres included: the best fit is decoded again with each pair of its colours swapped.
    const top = tried[0].h, logp = assemble(evid, top.frames, this.geom, this.layout.nPositions);
    for (let i = 0; i < 12; i++)
      for (let j = i + 1; j < 12; j++) {
        const paint = top.paint.slice();
        [paint[i], paint[j]] = [paint[j], paint[i]];
        tried.push(decoded({ ...top, paint }, logp));
      }
    tried.sort((a, b) => b.d.loglik - a.d.loglik);
    const { h, d } = tried[0];
    const others = tried.slice(1).filter((t) => t.d.observation!.some((x, i) => x !== d.observation![i]) || t.h.paint.some((x, i) => x !== h.paint[i])).map((t) => t.d.loglik);
    return { frames: h.frames, paint: h.paint, decode: d, margin: others.length ? d.loglik - Math.max(...others) : Infinity };
  }

  /** The face flattened in the read frame (448 square) and where its 66 positions appear in it. */
  flatten(img0: Picture, quad0: readonly P2[], size = 448, half = 1.25): [Picture, P2[]] {
    const { img, quad } = this.forPicture(img0, quad0, FACE_PX, FACE_PX);
    const H = planeHomography(FACE_KEYPOINTS, quad, size, half);
    const pose = facePose(FACE_KEYPOINTS, quad, img.width, img.height, true);
    const back = inv3(H);
    return [warp(img, H, size), pose.project(this.geom.centre).map(([x, y]) => apply3(back, x, y))];
  }
}

void perspectiveTransform;
