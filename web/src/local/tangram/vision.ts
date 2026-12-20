/**
 * Six face-on photos of a Tangram Cube Extreme in, a decoded legal state out (scanner/tangram/vision.py). A face is
 * the middle layer's, in a frame turned so its turning corner is at the bottom-right: the locator finds the corners in
 * that order. Every face shows the same 29 positions (11 flat, 18 turned out); each is cut out as a square in its own
 * sticker's plane from the camera pose. Which face and which colour layout are found together: every (layout, face
 * assignment) is scored by a batched assignment with an upper bound (``FaceSearch``), the best few checked for
 * reachability. If the result is unclear, photos are retried turned, in case the locator took the wrong corner.
 */
import { type ColourLayout, PRIOR } from '../colours';
import { type P2, type P3, type Picture, apply3, facePose, inv3, planeHomography, warp } from '../cv';
import { assignMax } from '../hungarian';
import { argsortDesc, permutations, range } from '../util';
import { EMPTY, FaceGeometry, type NetworkLoader, Vision, assemble, evidence, writeContext } from '../vision';
import { type TangramDecode, assignLogp, decodeLogp, reachable, tables } from './decode';
import { N_COLOURS, type TangramLayout, loadLayout } from './layout';

export const FACE_CORNERS: P3[] = [[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]];
export const CROP = 72, CONTEXT = 128, CONTEXT_HALF = 1.5;
export const DOUBT_NATS = 10.0;
const CANDIDATES = 36, FACE_PX = 520, ALTERNATIVES = 3;
/** Looks per photo when one is not enough (see ``scan``). */
const LOOKS = 3;
const PERMS = permutations(6);              // PERMS[k][f]: the photo shown as face f
const P = PERMS.length;
const NONE = -1e6;

const key4 = (v: readonly number[]) => v.map((x) => (Math.round(x * 1e4) / 1e4 + 0).toFixed(4)).join(',');
const toFace = (r: number[][], v: readonly number[], shift: boolean): P3 => {
  const out = [0, 1, 2].map((a) => r[a][0] * v[0] + r[a][1] * v[1] + r[a][2] * v[2]) as P3;
  if (shift) out[2] -= 1;
  return out;
};

export function faceGeometry(lay: TangramLayout): FaceGeometry {
  const perFace = range(6).map((f) => {
    const r = lay.faceRows[f];
    const sel = range(lay.nPositions).filter((p) => lay.normal[p][0] * r[2][0] + lay.normal[p][1] * r[2][1] + lay.normal[p][2] * r[2][2] >= lay.faceMinCos - 1e-9);
    return { sel, c: sel.map((p) => toFace(r, lay.centre[p], true)), n: sel.map((p) => toFace(r, lay.normal[p], false)), polys: sel.map((p) => lay.polygons[p].map((q) => toFace(r, q, true))) };
  });
  const f0 = perFace[0];
  const r3 = (x: number) => Math.round(x * 1e3) / 1e3;
  const order = range(f0.sel.length).sort((i, j) => {
    const a = [f0.n[i][2] < 0.999 ? 1 : 0, -r3(f0.c[i][1]), r3(f0.c[i][0]), r3(f0.c[i][2])];
    const b = [f0.n[j][2] < 0.999 ? 1 : 0, -r3(f0.c[j][1]), r3(f0.c[j][0]), r3(f0.c[j][2])];
    for (let k = 0; k < 4; k++) if (a[k] !== b[k]) return a[k] - b[k];
    return i - j;
  });
  const centre = order.map((j) => f0.c[j]), normal = order.map((j) => f0.n[j]);
  const keys = order.map((j) => key4(f0.c[j]) + '|' + key4(f0.n[j]));
  const positionOf = perFace.map(({ sel, c, n }) => {
    const where = new Map(sel.map((p, j) => [key4(c[j]) + '|' + key4(n[j]), p]));
    return keys.map((k) => where.get(k)!);
  });
  return FaceGeometry.build(centre, normal, order.map((k) => f0.polys[k]), 0.8, 0.05, 0.2, positionOf);
}

interface Candidate { score: number; loglik: number; layout: number; faces: number[] }

/** Groups of equal keys in a sorted list: [unique values, start of each run]. */
function runs(keys: readonly number[]): [number[], number[]] {
  const u: number[] = [], s: number[] = [];
  keys.forEach((k, i) => { if (i === 0 || k !== keys[i - 1]) { u.push(k); s.push(i); } });
  return [u, s];
}

/** Scores every (colour layout, face assignment) pair: the readings are assembled for all 720 assignments, a layout
 * only relabels colours. Exact assignments are done in order of an upper bound until no remaining candidate can enter
 * the top ones. */
export class FaceSearch {
  private readonly n: number;
  private readonly npos: number;
  private readonly sGroups: number[]; private readonly sStart: number[]; private readonly sPos: number[]; private readonly sColour: number[];
  private readonly sGroupEnd: number[];
  private readonly mGroups: number[]; private readonly mStart: number[]; private readonly mPos: number[][]; private readonly mCol: number[][];
  private readonly mGroupEnd: number[];
  private readonly sRowStarts: number[]; private readonly sRowColour: number[];
  private readonly mRowStarts: number[];
  private readonly sCol: number[]; private readonly mColOfGroup: number[];

  constructor(readonly layout: TangramLayout, readonly geom: FaceGeometry) {
    const t = tables(layout);
    const n = (this.n = t.movable.length);
    this.npos = layout.nPositions;
    const rcOf = new Map(t.assignPlacements.map((j, i) => [j, t.assignRc[i]]));
    const pieceRow = new Map(t.movable.map((p, i) => [p, i]));
    const single = (j: number) => layout.pieceColours[t.movable[pieceRow.get(t.piece[j])!]].length === 1;
    const byRc = (a: number, b: number) => rcOf.get(a)! - rcOf.get(b)!;
    const sp = t.assignPlacements.filter(single).sort(byRc);
    const mp = t.assignPlacements.filter((j) => !single(j)).sort(byRc);
    [this.sGroups, this.sStart] = runs(sp.map((j) => rcOf.get(j)!));
    this.sGroupEnd = [...this.sStart.slice(1), sp.length];
    this.sPos = sp.map((j) => t.pos[j][0]);
    this.sColour = this.sGroups.map((g) => layout.pieceColours[t.movable[Math.floor(g / n)]][0]);
    [this.mGroups, this.mStart] = runs(mp.map((j) => rcOf.get(j)!));
    this.mGroupEnd = [...this.mStart.slice(1), mp.length];
    this.mPos = mp.map((j) => t.pos[j]);
    this.mCol = mp.map((j) => t.col[j]);
    const sRow = this.sGroups.map((g) => Math.floor(g / n));
    const [sRows, sRowStarts] = runs(sRow);
    this.sRowStarts = sRowStarts;
    this.sRowColour = sRows.map((r) => layout.pieceColours[t.movable[r]][0]);
    this.mRowStarts = runs(this.mGroups.map((g) => Math.floor(g / n)))[1];
    this.sCol = this.sGroups.map((g) => g % n);
    this.mColOfGroup = this.mGroups.map((g) => g % n);
  }

  /** Per face assignment k: B[(pos * 6 + c) * P + k] = log P(colour c) - log P(empty) in the cube's colours, and base[k]. */
  private assembled(evid: Float64Array[]): { B: Float64Array; base: Float64Array } {
    const npos = this.npos, K = N_COLOURS + 1;
    const B = new Float64Array((npos + 1) * 6 * P), base = new Float64Array(P);
    const a = new Float64Array(npos * K);
    const rows = this.geom.positionOf as number[][];
    for (let k = 0; k < P; k++) {
      a.fill(0);
      for (let f = 0; f < 6; f++) {
        const e = evid[PERMS[k][f]];
        rows[f].forEach((p, j) => { for (let c = 0; c < K; c++) a[p * K + c] += e[j * K + c]; });
      }
      let b = 0;
      for (let p = 0; p < npos; p++) {
        let m = -Infinity;
        for (let c = 0; c < K; c++) m = Math.max(m, a[p * K + c]);
        let s = 0;
        for (let c = 0; c < K; c++) s += Math.exp(a[p * K + c] - m);
        const z = m + Math.log(s);
        const empty = a[p * K + EMPTY] - z;
        b += empty;
        for (let c = 0; c < 6; c++) B[(p * 6 + c) * P + k] = a[p * K + c] - z - empty;
      }
      base[k] = b;
    }
    return { B, base };
  }

  /** The scores of the single-colour groups (gs) and the multi-colour groups (gm) under a layout, for one assignment k. */
  private groupScores(B: Float64Array, paint: readonly number[], k: number): { gs: Float64Array; gm: Float64Array } {
    const gs = new Float64Array(this.sGroups.length), gm = new Float64Array(this.mGroups.length);
    for (let g = 0; g < gs.length; g++) {
      let m = -Infinity;
      for (let j = this.sStart[g]; j < this.sGroupEnd[g]; j++) m = Math.max(m, B[(this.sPos[j] * 6 + paint[this.sColour[g]]) * P + k]);
      gs[g] = m;
    }
    for (let g = 0; g < gm.length; g++) {
      let m = -Infinity;
      for (let j = this.mStart[g]; j < this.mGroupEnd[g]; j++) {
        let s = 0;
        this.mPos[j].forEach((p, q) => (s += B[(p * 6 + paint[this.mCol[j][q]]) * P + k]));
        m = Math.max(m, s);
      }
      gm[g] = m;
    }
    return { gs, gm };
  }

  /** The ``top`` best candidates, best first, and an upper bound on every other one's score. */
  rank(evid: Float64Array[], layouts: ColourLayout[], prior: number[], top = 36): [Candidate[], number] {
    const n = this.n;
    const { B, base } = this.assembled(evid);
    const ns = this.sGroups.length, nm = this.mGroups.length;
    // Per single group and colour: its best placement (layout independent), (ns, 6, P).
    const gAll = new Float64Array(ns * 6 * P).fill(-Infinity);
    for (let g = 0; g < ns; g++)
      for (let j = this.sStart[g]; j < this.sGroupEnd[g]; j++)
        for (let c = 0; c < 6; c++) {
          const o = (g * 6 + c) * P, src = (this.sPos[j] * 6 + c) * P;
          for (let k = 0; k < P; k++) if (B[src + k] > gAll[o + k]) gAll[o + k] = B[src + k];
        }
    // Per single-colour row (piece): best over its cells, summed by the piece's colour: rowBy[(colour * 6 + c) * P + k].
    const rowBy = new Float64Array(6 * 6 * P);
    const sRowEnd = [...this.sRowStarts.slice(1), ns];
    this.sRowStarts.forEach((st, r) => {
      const colour = this.sRowColour[r];
      for (let c = 0; c < 6; c++)
        for (let k = 0; k < P; k++) {
          let m = -Infinity;
          for (let g = st; g < sRowEnd[r]; g++) m = Math.max(m, gAll[(g * 6 + c) * P + k]);
          rowBy[(colour * 6 + c) * P + k] += m;
        }
    });
    const mRowEnd = [...this.mRowStarts.slice(1), nm];
    const ub = new Float64Array(layouts.length * P);
    const gm = new Float64Array(nm * P);
    const colMax = new Float64Array(n * P);
    layouts.forEach((lay, li) => {
      const paint = lay.paint;
      for (let g = 0; g < nm; g++)
        for (let k = 0; k < P; k++) {
          let m = -Infinity;
          for (let j = this.mStart[g]; j < this.mGroupEnd[g]; j++) {
            let s = 0;
            const ps = this.mPos[j], cs = this.mCol[j];
            for (let q = 0; q < ps.length; q++) s += B[(ps[q] * 6 + paint[cs[q]]) * P + k];
            if (s > m) m = s;
          }
          gm[g * P + k] = m;
        }
      colMax.fill(NONE);
      for (let g = 0; g < ns; g++) {
        const o = (g * 6 + paint[this.sColour[g]]) * P, c = this.sCol[g] * P;
        for (let k = 0; k < P; k++) if (gAll[o + k] > colMax[c + k]) colMax[c + k] = gAll[o + k];
      }
      for (let g = 0; g < nm; g++) {
        const c = this.mColOfGroup[g] * P;
        for (let k = 0; k < P; k++) if (gm[g * P + k] > colMax[c + k]) colMax[c + k] = gm[g * P + k];
      }
      for (let k = 0; k < P; k++) {
        let rowSum = 0;
        for (let c = 0; c < 6; c++) rowSum += rowBy[(c * 6 + paint[c]) * P + k];
        this.mRowStarts.forEach((st, r) => {
          let m = -Infinity;
          for (let g = st; g < mRowEnd[r]; g++) m = Math.max(m, gm[g * P + k]);
          rowSum += m;
        });
        let colSum = 0;
        for (let c = 0; c < n; c++) colSum += colMax[c * P + k];
        ub[li * P + k] = base[k] + Math.min(rowSum, colSum) - prior[li];
      }
    });
    let found: [number, number, number][] = [];
    let kth = -Infinity, rest = -Infinity;
    const dense = new Float64Array(n * n);
    for (const i of argsortDesc(ub)) {
      if (found.length >= top && ub[i] <= kth) {
        rest = ub[i];
        break;
      }
      const li = Math.floor(i / P), pi = i % P;
      const { gs, gm: g2 } = this.groupScores(B, layouts[li].paint, pi);
      dense.fill(NONE);
      this.sGroups.forEach((g, j) => (dense[g] = gs[j]));
      this.mGroups.forEach((g, j) => (dense[g] = g2[j]));
      const pick = assignMax(dense, n);
      let s = base[pi];
      for (let r = 0; r < n; r++) s += dense[r * n + pick[r]];
      found.push([s - prior[li], li, pi]);
      if (found.length >= top) {
        found = found.map((f, j) => [f, j] as const).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map((x) => x[0]).slice(0, top);
        kth = found[found.length - 1][0];
      }
    }
    found = found.map((f, j) => [f, j] as const).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map((x) => x[0]);
    return [found.slice(0, top).map(([s, li, pi]) => {
      const faces = new Array(6);
      PERMS[pi].forEach((photo, f) => (faces[photo] = f));
      return { score: s, loglik: s + prior[li], layout: li, faces };
    }), rest];
  }

  /** One candidate's arrangement, its log-likelihood, and its assembled log-probabilities. */
  arrangement(evid: Float64Array[], layout: ColourLayout, faces: number[]): [number[], number, Float64Array] {
    const rows = this.geom.positionOf as number[][];
    const logp = assemble(evid.map((e) => layout.modelColumns(e, 7)), faces.map((f) => rows[f]), this.layout.nPositions);
    const [orient, ll] = assignLogp(logp, this.layout);
    return [orient, ll, logp];
  }
}

export interface FaceAnswer { faces: number[]; decode: TangramDecode; margin: number; colours: ColourLayout; alternatives: [ColourLayout, number][] }

export interface TangramScan {
  decode: TangramDecode;
  faces: number[];
  quads: P2[][];
  readings: Float64Array[];
  margin: number;
  returned: Map<number, number>;
  colours: ColourLayout;
  alternatives: [ColourLayout, number][];
}

export class TangramVision extends Vision {
  readonly key = 'tangram';
  readonly layout = loadLayout();
  readonly geom = faceGeometry(this.layout);
  private searchCache: FaceSearch | null = null;

  constructor(loader: NetworkLoader) {
    super(loader);
    this.grow = 1.9;
  }

  get search(): FaceSearch {
    return (this.searchCache ??= new FaceSearch(this.layout, this.geom));
  }

  private cut = (img: Picture, quad: P2[], crops: Uint8Array, cOff: number, context: Uint8Array, xOff: number) => {
    this.geom.crops(img, facePose(FACE_CORNERS, quad, img.width, img.height), CROP, crops, cOff);
    writeContext(img, planeHomography(FACE_CORNERS, quad, CONTEXT, CONTEXT_HALF), CONTEXT, context, xOff);
  };

  /** (29, 8) probabilities for the face inside ``quad`` (face order). */
  async read(img: Picture, quad: readonly P2[], looks = LOOKS): Promise<Float64Array> {
    return (await this.readLooks(img, quad, this.geom.n, CROP, CONTEXT, looks, FACE_PX, this.cut)).probs;
  }

  /** The last few answers of ``find`` (a scan asks the same question more than once: every colour layout on the
   * photos as first read, and searching all 120 layouts is not cheap on an unclear scan). */
  private readonly found: { readings: Float64Array[]; layouts: ColourLayout[]; candidates: number; ans: FaceAnswer }[] = [];

  private find(readings: Float64Array[], layouts: ColourLayout[], candidates = CANDIDATES): FaceAnswer {
    const same = <T>(a: readonly T[], b: readonly T[]) => a.length === b.length && a.every((x, i) => x === b[i]);
    let hit = this.found.find((f) => f.candidates === candidates && same(f.readings, readings) && same(f.layouts, layouts));
    if (!hit) {
      hit = { readings: readings.slice(), layouts: layouts.slice(), candidates, ans: this.search1(readings, layouts, candidates) };
      this.found.unshift(hit);
      this.found.length = Math.min(this.found.length, 4);
    }
    // a copy: callers adjust the margin and the alternatives
    return { ...hit.ans, alternatives: hit.ans.alternatives.slice() };
  }

  private search1(readings: Float64Array[], layouts: ColourLayout[], candidates: number): FaceAnswer {
    const lay = this.layout;
    const prior = layouts.map((c) => (layouts.length === 1 ? 0 : PRIOR[c.kind]));
    const evid = readings.map(evidence);
    const [top, rest] = this.search.rank(evid, layouts, prior, candidates);
    const key = (li: number, orient: number[]) => {
      let best: string | null = null;
      for (const g of lay.symmetries) {
        const s = lay.turned(orient, g).join(',');
        if (best === null || s < best) best = s;
      }
      return `${li}|${best}`;
    };
    const looked = top.map((c) => {
      const [orient] = this.search.arrangement(evid, layouts[c.layout], c.faces);
      return { c, orient, ok: reachable(orient, lay) };
    });
    const full = (c: Candidate) => decodeLogp(this.search.arrangement(evid, layouts[c.layout], c.faces)[2], lay);
    const best = looked.find((x) => x.ok);
    let chosen: Candidate, d: TangramDecode, score: number;
    if (best) {
      chosen = best.c;
      d = full(chosen);
      score = chosen.score;
    } else {
      const tried: [Candidate, TangramDecode][] = [];
      const seen = new Set<string>();
      for (const { c, orient } of looked) {
        const k = key(c.layout, orient);
        if (seen.has(k)) continue;
        seen.add(k);
        tried.push([c, full(c)]);
        if (tried.length >= 6) break;
      }
      const sortKey = ([c, dd]: [Candidate, TangramDecode]) => dd.loglik - (c.loglik - c.score);
      tried.sort((a, b) => Number(!a[1].legal) - Number(!b[1].legal) || sortKey(b) - sortKey(a));
      [chosen, d] = tried[0];
      score = sortKey(tried[0]);
    }
    const k0 = key(chosen.layout, d.orient!);
    let runner = looked.find((x) => x.ok && key(x.c.layout, x.orient) !== k0)?.c.score;
    if (runner === undefined) runner = Math.max(rest, looked.find((x) => key(x.c.layout, x.orient) !== k0)?.c.score ?? -Infinity);
    const alternatives: [ColourLayout, number][] = [];
    for (const { c } of looked) {
      const other = layouts[c.layout];
      if (c.layout !== chosen.layout && alternatives.every(([a]) => !a.equals(other))) alternatives.push([other, score - c.score]);
    }
    return { faces: chosen.faces, decode: d, margin: score - runner, colours: layouts[chosen.layout], alternatives: alternatives.slice(0, ALTERNATIVES) };
  }

  /** ``usual`` (the model's own layout), or another layout's answer when it is legal, clear, and better by its prior
   * plus DOUBT_NATS; otherwise the closest ones are only offered. */
  private otherColours(readings: Float64Array[], usual: FaceAnswer): FaceAnswer {
    const layouts = this.layout.colourLayouts;
    const anyway = this.find(readings, layouts);
    if (!anyway.colours.isDefault && anyway.decode.legal && anyway.margin >= DOUBT_NATS && anyway.decode.loglik - PRIOR[anyway.colours.kind] >= usual.decode.loglik + DOUBT_NATS) {
      const gap = anyway.decode.loglik - PRIOR[anyway.colours.kind] - usual.decode.loglik;
      anyway.margin = Math.min(anyway.margin, gap);
      if (anyway.alternatives.every(([c]) => !c.isDefault)) anyway.alternatives = [[layouts[0], gap], ...anyway.alternatives.slice(0, ALTERNATIVES - 1)];
      return anyway;
    }
    const others = anyway.alternatives.filter(([c]) => !c.isDefault);
    if (!anyway.colours.isDefault) others.unshift([anyway.colours, usual.decode.loglik - anyway.decode.loglik + PRIOR[anyway.colours.kind]]);
    usual.alternatives = others.slice(0, ALTERNATIVES);
    return usual;
  }

  async scan(images: Picture[], quads0: P2[][], colours?: ColourLayout | null, progress?: (s: string) => void): Promise<TangramScan> {
    // One look at each photo first; only an answer that is not legal and clear is read again with every look and the
    // photos tried turned (the first look is kept, so that costs no more than reading with every look at once).
    const quick = await this.scanLooks(images, quads0, 1, false, colours, progress);
    if (quick.decode.legal && quick.margin >= DOUBT_NATS) return quick;
    return this.scanLooks(images, quads0, LOOKS, true, colours, progress, ' more closely');
  }

  private async scanLooks(images: Picture[], quads0: P2[][], looks: number, retry: boolean, colours?: ColourLayout | null, progress?: (s: string) => void, how = ''): Promise<TangramScan> {
    let quads = quads0.map((q) => q.map((p) => [p[0], p[1]] as P2));
    const firstQuads = quads.map((q) => q.slice());
    let readings: Float64Array[] = [];
    for (let i = 0; i < images.length; i++) {
      progress?.(`Reading photo ${i + 1} of 6${how}`);
      readings.push(await this.read(images[i], quads[i], looks));
    }
    const first = readings.slice();
    progress?.('Fitting the photos together');
    let ans = this.find(readings, [colours ?? this.layout.colourLayouts[0]]);
    let returned = new Map<number, number>();
    if (!colours && (!ans.decode.legal || ans.margin < DOUBT_NATS)) {
      // A cube with other colours than the model's (a DaYan's) reads as unclear here, not because a photo is turned:
      // when another layout clearly explains the photos, take it without trying turned photos (18 reads).
      progress?.('Checking other colour layouts');
      const other = this.otherColours(first, ans);
      if (!other.colours.isDefault) return { decode: other.decode, faces: other.faces, quads, readings, margin: other.margin, returned, colours: other.colours, alternatives: other.alternatives };
    }
    if (retry && (!ans.decode.legal || ans.margin < DOUBT_NATS)) {
      const keep = [ans.colours];
      for (let i = 0; i < 6; i++) {
        for (const k of [1, 3, 2]) {
          progress?.(`Trying photo ${i + 1} turned`);
          const q = range(4).map((j) => quads[i][(j + k) % 4]);
          const trial = [...readings.slice(0, i), await this.read(images[i], q, looks), ...readings.slice(i + 1)];
          const a2 = this.find(trial, keep);
          const d = ans.decode, d2 = a2.decode;
          if ((d2.legal && !d.legal) || (d2.legal === d.legal && d2.loglik > d.loglik + 5)) {
            quads[i] = q;
            readings = trial;
            ans = a2;
            returned.set(i, k);
            break;
          }
        }
        if (ans.decode.legal && ans.margin >= DOUBT_NATS) break;
      }
    }
    progress?.('Checking other colour layouts');
    if (!colours) {
      const other = this.otherColours(first, ans);
      if (!other.colours.isDefault) {
        ans = other;
        readings = first;
        quads = firstQuads;
        returned = new Map();
      } else ans = other;
    } else {
      const anyway = this.find(first, this.layout.colourLayouts);
      const offered: [ColourLayout, number][] = [[anyway.colours, 0], ...anyway.alternatives];
      ans.alternatives = offered.filter(([c]) => !c.equals(colours)).map(([c, d]) => [c, ans.decode.loglik - (anyway.decode.loglik - d)] as [ColourLayout, number]).slice(0, ALTERNATIVES);
      if (ans.alternatives.every(([c]) => !c.isDefault) && !colours.isDefault) ans.alternatives = [[this.layout.colourLayouts[0], 0], ...ans.alternatives.slice(0, ALTERNATIVES - 1)];
    }
    return { decode: ans.decode, faces: ans.faces, quads, readings, margin: ans.margin, returned, colours: ans.colours, alternatives: ans.alternatives };
  }

  /** The face flattened (turning corner at the bottom-right) and where its 29 positions appear in it. */
  flatten(img0: Picture, quad0: readonly P2[], size = 448, half = 1.5): [Picture, P2[]] {
    const { img, quad } = this.forPicture(img0, quad0, FACE_PX, size);
    const hom = planeHomography(FACE_CORNERS, quad, size, half);
    const hi = inv3(hom);
    const pts = facePose(FACE_CORNERS, quad, img.width, img.height).project(this.geom.centre).map(([x, y]) => apply3(hi, x, y));
    return [warp(img, hom, size), pts];
  }
}
