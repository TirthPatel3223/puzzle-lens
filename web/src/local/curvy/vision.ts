/**
 * Six face-on photos of a Curvy Copter Plus in, the decoded state out (scanner/curvy/vision.py). The edge pieces only
 * spin about their own axes, so the four edge midpoints of a face never move: the locator finds them (one heatmap, the
 * four strongest peaks) and the camera's pose follows. They look the same every quarter turn, so they are put in
 * picture order and a photo is read in a frame turned by whole quarter turns: positionOf[face][turn]. Which face,
 * which way up comes from the edges' colours; the best few assignments are decoded in full.
 */
import { type ColourLayout, PRIOR } from '../colours';
import { type P2, type P3, type Picture, apply3, facePose, inv3, planeHomography, quadSide, warp } from '../cv';
import { argsortDesc, mod, permutations, product, range } from '../util';
import { EMPTY, FaceGeometry, type NetworkLoader, Vision, assemble, evidence, writeContext } from '../vision';
import { type CurvyDecode, decodeLogp, program, warmSolver } from './decode';
import { type CurvyLayout, loadLayout } from './layout';

export const FACE_KEYPOINTS: P3[] = [[0, 1, 0], [1, 0, 0], [0, -1, 0], [-1, 0, 0]];
export const CROP = 64, CONTEXT = 128, CONTEXT_HALF = 1.7;
export const DOUBT_NATS = 10.0;
const CANDIDATES = 6, FACE_PX = 460, ALTERNATIVES = 3;
/** Looks per photo when one is not enough (a scan reads one look first). */
export const LOOKS = 3;
const PERMS = permutations(6);                 // photo i shows face PERMS[k][i]
const K = 7;

const sub = (a: readonly number[], b: readonly number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: readonly number[], b: readonly number[]): P3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Rows right, up, normal of a face's frame turned so that its keypoint ``turn`` is at the top. */
function frameRows(lay: CurvyLayout, face: number, turn: number): number[][] {
  const n = lay.faceRows[face][2];
  const u = sub(lay.faceKeypoints[face][turn], n);
  const l = Math.hypot(u[0], u[1], u[2]);
  const up = u.map((x) => x / l);
  return [cross(up, n), up, n];
}

export function faceGeometry(lay: CurvyLayout): FaceGeometry {
  const select = (f: number) => range(lay.nPositions).filter((p) => dot(lay.normal[p], lay.faceRows[f][2]) >= lay.faceMinCos - 1e-9);
  const inFrame = (r: number[][], v: readonly number[], shift: boolean): P3 => {
    const o = [dot(r[0], v), dot(r[1], v), dot(r[2], v)] as P3;
    if (shift) o[2] -= 1;
    return o;
  };
  const key = (c: readonly number[], n: readonly number[]) => [...c.map((x) => Math.round(x * 50)), ...n.map((x) => Math.round(x * 1000))].map((x) => x + 0).join(',');
  const sel0 = select(0);
  const r0 = frameRows(lay, 0, 0);
  const c0 = sel0.map((p) => inFrame(r0, lay.centre[p], true)), n0 = sel0.map((p) => inFrame(r0, lay.normal[p], false));
  const r3 = (x: number) => Math.round(x * 1e3) / 1e3;
  const order = range(sel0.length).sort((i, j) => {
    const a = [n0[i][2] < 0.999 ? 1 : 0, -r3(n0[i][2]), -r3(c0[i][1]), r3(c0[i][0])];
    const b = [n0[j][2] < 0.999 ? 1 : 0, -r3(n0[j][2]), -r3(c0[j][1]), r3(c0[j][0])];
    for (let k = 0; k < 4; k++) if (a[k] !== b[k]) return a[k] - b[k];
    return i - j;
  });
  const centre = order.map((j) => c0[j]), normal = order.map((j) => n0[j]);
  const keys = order.map((j) => key(c0[j], n0[j]));
  const positionOf = range(6).map((f) => {
    const sel = select(f);
    return range(4).map((t) => {
      const r = frameRows(lay, f, t);
      const where = new Map(sel.map((p) => [key(inFrame(r, lay.centre[p], true), inFrame(r, lay.normal[p], false)), p]));
      return keys.map((k) => where.get(k)!);
    });
  });
  return FaceGeometry.build(centre, normal, order.map((j) => lay.polygons[sel0[j]]), 0.85, 0.06, 0.16, positionOf);
}

/** Four keypoints in picture order: the highest in the picture first, then clockwise. */
export function pictureOrder(points: readonly P2[]): P2[] {
  const c = [0, 1].map((k) => points.reduce((s, p) => s + p[k], 0) / points.length);
  const ang = points.map((p) => mod(Math.atan2(p[0] - c[0], -(p[1] - c[1])) + Math.PI / 4, 2 * Math.PI));
  return range(points.length).sort((i, j) => ang[i] - ang[j] || i - j).map((i) => points[i]);
}

/** The four strongest heatmap peaks at least 3 pixels apart, refined by the centre of mass of the 5x5 round each. */
export function midpoints(logits: Float32Array, h: number, w: number, k = 4): { pts: P2[]; conf: number[] } {
  const heat = Float64Array.from(logits.subarray(0, h * w), (x) => 1 / (1 + Math.exp(-x)));
  const peak = new Float64Array(h * w);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let m = -Infinity;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w) m = Math.max(m, heat[yy * w + xx]);
      }
      peak[y * w + x] = heat[y * w + x] === m ? heat[y * w + x] : 0;
    }
  const cand = argsortDesc(peak).slice(0, Math.min(4 * k, h * w));
  const keep: boolean[] = [];
  cand.forEach((ci, j) => {
    const cy = Math.floor(ci / w), cx = ci % w;
    const near = cand.slice(0, j).some((cj, i) => keep[i] && (Math.floor(cj / w) - cy) ** 2 + ((cj % w) - cx) ** 2 < 9);
    keep.push(!near && keep.filter(Boolean).length < k);
  });
  const chosen = range(cand.length).sort((a, b) => (keep[a] ? 0 : 2) - peak[cand[a]] - ((keep[b] ? 0 : 2) - peak[cand[b]]) || a - b).slice(0, k);
  const pts: P2[] = [], conf: number[] = [];
  for (const j of chosen) {
    const idx = cand[j], ys = Math.floor(idx / w), xs = idx % w;
    const win: number[][] = [];
    for (let dy = -2; dy <= 2; dy++) {
      const row: number[] = [];
      for (let dx = -2; dx <= 2; dx++) {
        const yy = ys + dy, xx = xs + dx;               // zero padding of 2, indices clamped into the padded map
        row.push(yy >= 0 && yy < h && xx >= 0 && xx < w ? heat[yy * w + xx] : 0);
      }
      win.push(row);
    }
    const mx = Math.max(...win.flat());
    let m = 0, sx = 0, sy = 0;
    win.forEach((row, a) => row.forEach((v, b) => {
      if (v < 0.25 * mx) return;
      m += v;
      sx += v * (b - 2);
      sy += v * (a - 2);
    }));
    m = Math.max(m, 1e-8);
    pts.push([(xs + 0.5 + sx / m) / w, (ys + 0.5 + sy / m) / h]);
    conf.push(peak[idx]);
  }
  return { pts, conf };
}

export interface Answer { faces: number[]; turns: number[]; decode: CurvyDecode; margin: number; colours: ColourLayout; alternatives: [ColourLayout, number][] }

export class CurvyVision extends Vision {
  readonly key = 'curvy';
  private edge!: { group: number[]; pos: number[][]; col: number[][] };

  private constructor(loader: NetworkLoader, readonly layout: CurvyLayout, readonly geom: FaceGeometry) {
    super(loader);
    this.grow = 2.6;
    const prog = program(layout);
    const vs = range(prog.nVars).filter((v) => prog.varGroup[v] < prog.edges.length);
    this.edge = { group: vs.map((v) => prog.varGroup[v]), pos: vs.map((v) => prog.varPos[v]), col: vs.map((v) => prog.varCol[v]) };
  }

  load(): Promise<unknown> {
    return Promise.all([super.load(), warmSolver()]);
  }

  static async create(loader: NetworkLoader): Promise<CurvyVision> {
    const lay = await loadLayout();
    return new CurvyVision(loader, lay, faceGeometry(lay));
  }

  private get positionOf(): number[][][] {
    return this.geom.positionOf as number[][][];
  }

  peaks(heat: Float32Array, dims: readonly number[]) {
    return midpoints(heat, dims[2], dims[3]);
  }

  accept(refined: P2[], quad: P2[]): boolean {
    return Math.max(...refined.map((p) => Math.min(...quad.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1]))))) < 0.3 * quadSide(quad);
  }

  async locate(img: Picture, passes = 2): Promise<{ quad: P2[]; confidence: number }> {
    const r = await super.locate(img, passes);
    return { quad: pictureOrder(r.quad), confidence: r.confidence };
  }

  private cut = (img: Picture, points: P2[], crops: Uint8Array, cOff: number, context: Uint8Array, xOff: number) => {
    this.geom.crops(img, facePose(FACE_KEYPOINTS, points, img.width, img.height, true), CROP, crops, cOff);
    writeContext(img, planeHomography(FACE_KEYPOINTS, points, CONTEXT, CONTEXT_HALF), CONTEXT, context, xOff);
  };

  /** (160, 8) probabilities for the face whose midpoints are ``points`` (in the frame's order). */
  async read(img: Picture, points: readonly P2[], looks = LOOKS): Promise<Float64Array> {
    return (await this.readLooks(img, points, this.geom.n, CROP, CONTEXT, looks, FACE_PX / Math.SQRT2, this.cut)).probs;
  }

  assemble(evid: Float64Array[], faces: number[], turns: number[]): Float64Array {
    return assemble(evid, faces.map((f, i) => this.positionOf[f][turns[i]]), this.layout.nPositions);
  }

  /** scores[photo][face][turn]: how well each photo fits each face's edges, each way up (nats). */
  faceScores(evid: Float64Array[]): number[][][] {
    const { group, pos, col } = this.edge;
    const nEdges = Math.max(...group) + 1;
    return evid.map((e) => range(6).map((f) => range(4).map((t) => {
      const inverse = new Map(this.positionOf[f][t].map((p, j) => [p, j]));
      const best = new Array(nEdges).fill(-Infinity);
      group.forEach((g, v) => {
        let gain = 0;
        pos[v].forEach((p, s) => {
          const j = p >= 0 ? inverse.get(p) : undefined;
          if (j !== undefined) gain += e[j * K + col[v][s]] - e[j * K + EMPTY];
        });
        if (gain > best[g]) best[g] = gain;
      });
      return best.reduce((a, b) => a + b, 0);
    })));
  }

  private ranked(scores: number[][][], top: number): [number, number[], number[]][] {
    const bestT = scores.map((ph) => ph.map((row) => row.indexOf(Math.max(...row))));
    const best = scores.map((ph) => ph.map((row) => Math.max(...row)));
    const total = PERMS.map((p) => p.reduce((s, f, i) => s + best[i][f], 0));
    return argsortDesc(total).slice(0, top).map((k) => [total[k], PERMS[k].slice(), PERMS[k].map((f, i) => bestT[i][f])]);
  }

  /** An upper bound on a face assignment's log-likelihood: every piece in its best poses, overlaps ignored. */
  relaxed(evid: Float64Array[], faces: number[], turns: number[]): number {
    const prog = program(this.layout);
    const logp = this.assemble(evid, faces, turns);
    const score = prog.scores(logp);
    let total = 0;
    for (let p = 0; p < this.layout.nPositions; p++) total += logp[p * K + EMPTY];
    const byGroup: number[][] = prog.groupPieces.map(() => []);
    for (let v = 0; v < prog.nVars; v++) byGroup[prog.varGroup[v]].push(score[v]);
    byGroup.forEach((s, g) => {
      s.sort((a, b) => b - a);
      for (let i = 0; i < prog.demand[g]; i++) total += s[i];
    });
    return total;
  }

  private turnOptions(evid: Float64Array[], scores: number[][][], faces: number[], turns: number[], keep: number, slack = 4, limit = 256): [number, number[]][] {
    const choices = faces.map((f, i) => {
      const row = scores[i][f], mx = Math.max(...row);
      return argsortDesc(row).filter((t) => row[t] >= mx - slack);
    });
    let combos = product(choices);
    if (combos.length > limit) {
      const cur = turns.slice();
      for (let r = 0; r < 2; r++)
        for (let i = 0; i < 6; i++) {
          let bestT = choices[i][0], bestV = -Infinity;
          for (const t of choices[i]) {
            const v = this.relaxed(evid, faces, [...cur.slice(0, i), t, ...cur.slice(i + 1)]);
            if (v > bestV) [bestV, bestT] = [v, t];
          }
          cur[i] = bestT;
        }
      combos = [cur];
    }
    return combos.map((c) => [this.relaxed(evid, faces, c), c] as [number, number[]]).map((x, i) => [x, i] as const).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map((x) => x[0]).slice(0, keep);
  }

  private async decodeLayout(readings: Float64Array[], cl: ColourLayout, candidates: number): Promise<[Answer, number]> {
    const evid = readings.map((r) => cl.modelColumns(evidence(r), 7));
    const scores = this.faceScores(evid);
    const ranked = this.ranked(scores, candidates);
    let options: [number, number[], number[]][] = ranked.flatMap(([, faces, turns]) => this.turnOptions(evid, scores, faces, turns, 3).map(([b, t]) => [b, faces, t] as [number, number[], number[]]));
    options = options.map((o, i) => [o, i] as const).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map((x) => x[0]);
    let tried: [number[], number[], CurvyDecode][] = [];
    for (const [bound, faces, turns] of options.slice(0, candidates)) {
      if (tried.length && tried[0][2].legal && bound < tried[0][2].loglik) break;
      tried.push([faces, turns, await decodeLogp(this.assemble(evid, faces, turns), this.layout)]);
      tried = tried.map((t, i) => [t, i] as const).sort((a, b) => Number(!a[0][2].legal) - Number(!b[0][2].legal) || b[0][2].loglik - a[0][2].loglik || a[1] - b[1]).map((x) => x[0]);
    }
    const [faces, turns, d] = tried[0];
    const others = tried.slice(1).filter((x) => x[2].observation && d.observation && x[2].observation.some((v, p) => v !== d.observation![p])).map((x) => x[2].loglik);
    let margin: number;
    if (others.length) margin = d.loglik - Math.max(...others);
    else {
      const same = (f: number[], t: number[]) => f.every((x, i) => x === faces[i]) && t.every((x, i) => x === turns[i]);
      const mine = options.find(([, f, t]) => same(f, t))![0];
      const rest = options.filter(([, f, t]) => !same(f, t)).map((o) => o[0]);
      margin = rest.length ? mine - Math.max(...rest) : Infinity;
    }
    return [{ faces, turns, decode: d, margin, colours: cl, alternatives: [] }, ranked[0][0]];
  }

  async find(readings: Float64Array[], colours?: ColourLayout | null, candidates = CANDIDATES): Promise<Answer> {
    const layouts = this.layout.colourLayouts;
    if (colours) return (await this.decodeLayout(readings, colours, candidates))[0];
    const [usual, usualQuick] = await this.decodeLayout(readings, layouts[0], candidates);
    const quick = layouts.slice(1).map((cl) => [this.ranked(this.faceScores(readings.map((r) => cl.modelColumns(evidence(r), 7))), 1)[0][0] - PRIOR[cl.kind], cl] as [number, ColourLayout])
      .map((q, i) => [q, i] as const).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map((x) => x[0]);
    const alternatives: [ColourLayout, number][] = [];
    for (const [q, cl] of quick.slice(0, ALTERNATIVES)) {
      if (q > usualQuick) {
        const [other] = await this.decodeLayout(readings, cl, Math.max(2, Math.floor(candidates / 2)));
        const gap = other.decode.loglik - PRIOR[cl.kind] - usual.decode.loglik;
        if (other.decode.legal && other.margin >= DOUBT_NATS && gap >= DOUBT_NATS) {
          other.margin = Math.min(other.margin, gap);
          other.alternatives = [[layouts[0], gap]];
          return other;
        }
        alternatives.push([cl, -gap]);
      } else alternatives.push([cl, usualQuick - q]);
    }
    usual.alternatives = alternatives.slice(0, ALTERNATIVES);
    return usual;
  }

  /** The face flattened upright (its frame turned back by ``turn``), and where its 160 positions appear in it. */
  flatten(img0: Picture, points0: readonly P2[], turn = 0, size = 448, half = 1.6): [Picture, P2[]] {
    const { img, quad: points } = this.forPicture(img0, points0, FACE_PX / Math.SQRT2, FACE_PX / Math.SQRT2);
    const upright = range(4).map((i) => points[mod(i - turn, 4)]);
    const hom = planeHomography(FACE_KEYPOINTS, upright, size, half);
    const hi = inv3(hom);
    const pts = facePose(FACE_KEYPOINTS, points, img.width, img.height, true).project(this.geom.centre).map(([x, y]) => apply3(hi, x, y));
    return [warp(img, hom, size), pts];
  }
}
