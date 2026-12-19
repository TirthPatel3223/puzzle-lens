/**
 * Photos of a Maltese Gear Cube in, a decoded cube out (scanner/maltese/vision.py). A face is in face coordinates: x
 * right, y up, the face [-1, 1]², tied to a photo by its four corners (top-left, top-right, bottom-right, bottom-left
 * as the picture shows them). It is read from 13 crops (4 corner stars, 4 gears, 4 edge halves, the centre). Six photos
 * may come in any order and any way up: every corner piece shows on three photos, and only one way of fitting them
 * together makes all eight real pieces (``findArrangement``). The cube's colour layout is worked out with it.
 */
import { type ColourLayout, PRIOR } from '../colours';
import { type M3, type P2, type Picture, inv3, mul3, perspectiveTransform, planeMap, warp } from '../cv';
import { mod, permutations, product, range } from '../util';
import { type Network, type NetworkLoader, Vision, meanLooks, preparePhoto, writeContext } from '../vision';
import { type DecodeResult, decodeProbs } from './decode';
import { FACE_NAMES, type MalteseLayout, N_CELLS, N_COLOURS, N_GEARS, loadLayout } from './layout';

const FACE_CORNERS: P2[] = [[-1, 1], [1, 1], [1, -1], [-1, -1]];
export const CROP = 96, CONTEXT = 96, CONTEXT_HALF = 1.25;
const CANON: Record<string, [[number, number], number]> = { star: [[-0.5, 0.5], 0.47], gear: [[0, 0.44], 0.38], edge: [[0, 0.86], 0.28], centre: [[0, 0], 0.3] };
const CROPS: [string, number][] = [...range(4).map((p) => ['star', p] as [string, number]), ...range(4).map((p) => ['gear', p] as [string, number]), ...range(4).map((p) => ['edge', p] as [string, number]), ['centre', 0]];
const COLOUR_CANDIDATES = 3;
export const DOUBT_NATS = 10.0;

const rotCw = (p: number): M3 => {
  const [c, s] = [[1, 0], [0, 1], [-1, 0], [0, -1]][mod(p, 4)];
  return [[c, s, 0], [-s, c, 0], [0, 0, 1]];
};

/** 3x3 map from crop pixels to face coordinates. */
function cropToFace(kind: string, position: number, size = CROP): M3 {
  const [[cx, cy], h] = CANON[kind];
  return mul3(rotCw(position), [[(2 * h) / size, 0, cx - h + h / size], [0, (-2 * h) / size, cy + h - h / size], [0, 0, 1]]);
}

export const faceToPhoto = (quad: readonly P2[]): M3 => perspectiveTransform(FACE_CORNERS, quad);

/** The quad from the corner that is top-left in the picture. */
export function pictureOrder(quad: readonly P2[]): P2[] {
  let k = 0;
  quad.forEach((p, i) => { if (p[0] + p[1] < quad[k][0] + quad[k][1]) k = i; });
  return range(4).map((i) => quad[(i + k) % 4]);
}

/** np.roll(quad, k, axis=0). */
export const roll = <T>(a: readonly T[], k: number): T[] => a.map((_, i) => a[mod(i - k, a.length)]);

interface FaceCells { star: number[]; edge: number[][]; centre: number[] }
let cellsCache: FaceCells | null = null;
/** Which of a face's 16 cells each crop reports: star (4), edge (4, 2) left to right, centre (4) TL TR BL BR. */
function faceCells(layout: MalteseLayout): FaceCells {
  if (cellsCache) return cellsCache;
  const pts = layout.geometry.cellPoints, grid = layout.grid;
  const inCrop = (kind: string, position: number, cell: number): P2 => {
    const m = inv3(cropToFace(kind, position, 1));
    const v = [pts[cell][0], pts[cell][1], 1];
    const u = m[0][0] * v[0] + m[0][1] * v[1] + m[0][2], w0 = m[1][0] * v[0] + m[1][1] * v[1] + m[1][2], z = m[2][0] * v[0] + m[2][1] * v[1] + m[2][2];
    return [u / z, w0 / z];
  };
  const corner = grid.cornerCells;
  const star = range(4).map((p) => {
    let best = corner[0];
    for (const c of corner) if (Math.hypot(...inCrop('star', p, c)) < Math.hypot(...inCrop('star', p, best))) best = c;
    return best;
  });
  const edge = range(4).map((p) => {
    const pair = grid.edgeCells.find((pr) => pr.every((c) => Math.max(...inCrop('edge', p, c).map(Math.abs)) < 0.5))!;
    return pair.slice().sort((a, b) => inCrop('edge', p, a)[0] - inCrop('edge', p, b)[0]);
  });
  const centre = new Array(4);
  for (const c of grid.centreCells) {
    const [u, v] = inCrop('centre', 0, c);
    centre[(u > 0 ? 1 : 0) + (v > 0 ? 2 : 0)] = c;
  }
  return (cellsCache = { star, edge, centre });
}

let turnsCache: { cells: number[][]; gears: number[][] } | null = null;
/** A face seen turned k quarter turns counterclockwise and read as if upright gives ``read``; its labels in its own
 * orientation are read[cells[k]]. */
function faceTurns(layout: MalteseLayout) {
  if (turnsCache) return turnsCache;
  const pts = layout.geometry.cellPoints, hubs = layout.geometry.gearPositions;
  const nearest = (set: number[][], x: number, y: number) => {
    let b = 0;
    set.forEach((p, i) => { if (Math.hypot(p[0] - x, p[1] - y) < Math.hypot(set[b][0] - x, set[b][1] - y)) b = i; });
    return b;
  };
  const cells: number[][] = [], gears: number[][] = [];
  for (let k = 0; k < 4; k++) {
    const r = rotCw(-k);
    cells.push(range(16).map((c) => nearest(pts, r[0][0] * pts[c][0] + r[0][1] * pts[c][1], r[1][0] * pts[c][0] + r[1][1] * pts[c][1])));
    gears.push(range(4).map((g) => nearest(hubs, r[0][0] * hubs[g][0] + r[0][1] * hubs[g][1], r[1][0] * hubs[g][0] + r[1][1] * hubs[g][1])));
  }
  return (turnsCache = { cells, gears });
}

const pickRows = (a: Float64Array, k: number, rows: readonly number[]) => {
  const out = new Float64Array(rows.length * k);
  rows.forEach((r, i) => out.set(a.subarray(r * k, r * k + k), i * k));
  return out;
};

/** What one photo shows, in the photo's orientation: (16, 6), (4, 6), (4, 4) probabilities. */
export class FaceReading {
  constructor(readonly cells: Float64Array, readonly gearColour: Float64Array, readonly gearQuarter: Float64Array) {}

  turned(k: number, layout: MalteseLayout = loadLayout()): FaceReading {
    const t = faceTurns(layout);
    k = mod(k, 4);
    return new FaceReading(pickRows(this.cells, 6, t.cells[k]), pickRows(this.gearColour, 6, t.gears[k]), pickRows(this.gearQuarter, 4, t.gears[k]));
  }

  coloured(colours: ColourLayout | null | undefined): FaceReading {
    if (!colours || colours.isDefault) return this;
    return new FaceReading(colours.modelColumns(this.cells, 6), colours.modelColumns(this.gearColour, 6), this.gearQuarter);
  }
}

/** Labels of a face seen turned k quarter turns, in its own orientation. */
export function turnFace(cells: number[], gc: number[], gq: number[], k: number, layout: MalteseLayout = loadLayout()): [number[], number[], number[]] {
  const t = faceTurns(layout);
  k = mod(k, 4);
  return [t.cells[k].map((i) => cells[i]), t.gears[k].map((i) => gc[i]), t.gears[k].map((i) => gq[i])];
}

export interface Arrangement {
  faces: number[];
  turns: number[];
  score: number;
  runnerUp: number;
  decode: DecodeResult | null;
}
export const margin = (a: Arrangement) => a.score - a.runnerUp;

export interface ScanResult {
  decode: DecodeResult;
  turns: number[];
  readings: FaceReading[];
  faces: number[];
  arrangement: Arrangement;
  colours: ColourLayout;
  alternatives: [ColourLayout, number][];
}

const sameObs = (a: DecodeResult['observation'], b: DecodeResult['observation']) =>
  !!a && !!b && a.cells.every((x, i) => x === b.cells[i]) && a.gearColour.every((x, i) => x === b.gearColour[i]) && a.gearQuarter.every((x, i) => x === b.gearQuarter[i]);

export class MalteseVision extends Vision {
  readonly key = 'maltese';
  readonly layout = loadLayout();

  constructor(loader: NetworkLoader) {
    super(loader);
    this.grow = 1.75;
  }

  async locate(img: Picture, passes = 2): Promise<{ quad: P2[]; confidence: number }> {
    const r = await super.locate(img, passes);
    return { quad: pictureOrder(r.quad), confidence: r.confidence };
  }

  private cut = (img: Picture, quad: P2[], crops: Uint8Array, cOff: number, context: Uint8Array, xOff: number) => {
    const h = faceToPhoto(quad);
    CROPS.forEach(([kind, p], j) => {
      const w = warp(img, mul3(h, cropToFace(kind, p)), CROP);
      const n = CROP * CROP, o = cOff + j * 3 * n;
      for (let i = 0; i < n; i++) {
        crops[o + i] = w.data[i * 3];
        crops[o + n + i] = w.data[i * 3 + 1];
        crops[o + 2 * n + i] = w.data[i * 3 + 2];
      }
    });
    writeContext(img, mul3(h, planeMap(CONTEXT, CONTEXT_HALF)), CONTEXT, context, xOff);
  };

  /** Probabilities for the face inside ``quad``, averaged over ``looks`` slightly nudged cut-outs. */
  async read(img: Picture, quad: readonly P2[], looks = 5): Promise<FaceReading> {
    const net: Network = await this.reader();
    const b = this.batch(img, quad, CROPS.length, CROP, CONTEXT, looks, 640, this.cut);
    const out = await net.run({ crops: b.crops, context: b.context });
    const star = meanLooks(out.star), edge = meanLooks(out.edge), centre = meanLooks(out.centre);
    const { star: sc, edge: ec, centre: cc } = faceCells(this.layout);
    const cells = new Float64Array(16 * N_COLOURS);
    sc.forEach((c, i) => cells.set(star.subarray(i * 6, i * 6 + 6), c * 6));
    ec.flat().forEach((c, i) => cells.set(edge.subarray(i * 6, i * 6 + 6), c * 6));
    cc.forEach((c, i) => cells.set(centre.subarray(i * 6, i * 6 + 6), c * 6));
    return new FaceReading(cells, meanLooks(out.gear_colour), meanLooks(out.gear_quarter));
  }

  assemble(readings: FaceReading[], turns: number[], faces: number[]): [Float64Array, Float64Array, Float64Array] {
    const cellP = new Float64Array(N_CELLS * 6), gcP = new Float64Array(N_GEARS * 6), gqP = new Float64Array(N_GEARS * 4);
    readings.forEach((reading, i) => {
      const r = reading.turned(turns[i], this.layout), f = faces[i];
      cellP.set(r.cells, 16 * f * 6);
      gcP.set(r.gearColour, 4 * f * 6);
      gqP.set(r.gearQuarter, 4 * f * 4);
    });
    return [cellP, gcP, gqP];
  }

  /** The arrangement and the cube's colour layout: the model's own unless another is legal, clear, and better by its
   * prior plus DOUBT_NATS. Returns (arrangement, layout, the closest other layouts with how much less likely). */
  findColours(readings: FaceReading[], candidates = 24): [Arrangement, ColourLayout, [ColourLayout, number][]] {
    const layouts = this.layout.colourLayouts;
    const usual = this.findArrangement(readings, candidates);
    const quick = layouts.slice(1).map((c) => [this.quick(readings.map((r) => r.coloured(c)), 1)[0][2] - PRIOR[c.kind], c] as [number, ColourLayout])
      .map((q, i) => [q, i] as const).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map((x) => x[0]);
    const tried = quick.slice(0, COLOUR_CANDIDATES).map(([, c]) => {
      const a = this.findArrangement(readings, candidates, c);
      return [a.score - PRIOR[c.kind], c, a] as [number, ColourLayout, Arrangement];
    }).map((t, i) => [t, i] as const).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map((x) => x[0]);
    const [bestScore, bestC, best] = tried[0];
    if (best.decode && best.decode.legal && margin(best) >= DOUBT_NATS && bestScore >= usual.score + DOUBT_NATS) {
      best.runnerUp = Math.max(best.runnerUp, usual.score + PRIOR[bestC.kind]);
      const others: [ColourLayout, number][] = [[layouts[0], bestScore - usual.score], ...tried.slice(1).map(([s, c]) => [c, bestScore - s] as [ColourLayout, number])];
      return [best, bestC, others.slice(0, COLOUR_CANDIDATES)];
    }
    return [usual, layouts[0], tried.map(([s, c]) => [c, usual.score - s] as [ColourLayout, number])];
  }

  /** Which face each photo shows and how it is turned: the best ``candidates`` by a quick slot-by-slot score are
   * decoded in full, and the one whose cube best explains the photos wins. */
  findArrangement(readings0: FaceReading[], candidates = 24, colours?: ColourLayout | null): Arrangement {
    const readings = readings0.map((r) => r.coloured(colours));
    const scored = this.quick(readings, candidates).map(([faces, turns]) => {
      const [c, gc, gq] = this.assemble(readings, turns, faces);
      const d = decodeProbs(c, gc, gq, this.layout);
      return { ll: this.loglik(d, c, gc, gq), faces, turns, d };
    }).map((s, i) => [s, i] as const).sort((a, b) => b[0].ll - a[0].ll || a[1] - b[1]).map((x) => x[0]);
    const best = scored[0];
    const key = best.d.observation;
    const runner = scored.slice(1).find((s) => s.d.observation === null || key === null || !sameObs(s.d.observation, key));
    return { faces: best.faces, turns: best.turns, score: best.ll, runnerUp: runner ? runner.ll : -Infinity, decode: best.d };
  }

  private loglik(d: DecodeResult, cellP: Float64Array, gcP: Float64Array, gqP: Float64Array): number {
    if (!d.observation) return -Infinity;
    const held = this.layout.rotations[this.layout.groupInv[d.rotation]].apply(d.observation);
    const lg = (x: number) => Math.log(Math.min(1, Math.max(1e-9, x)));
    let ll = 0;
    for (let i = 0; i < N_CELLS; i++) ll += lg(cellP[i * 6 + held.cells[i]]);
    for (let i = 0; i < N_GEARS; i++) ll += lg(gcP[i * 6 + held.gearColour[i]]) + lg(gqP[i * 4 + held.gearQuarter[i]]);
    return ll - (d.legal ? 0 : 1e3);
  }

  /** The ``top`` arrangements by how well each slot spanning two or three faces can hold some real piece:
   * [faces per photo, turn per photo, score]. Photo 0 is the F face, upright. */
  quick(readings: FaceReading[], top: number): [number[], number[], number][] {
    const layout = this.layout;
    const logp = new Float64Array(24 * 16 * 6);                // photo * 4 + turn, cell, colour
    readings.forEach((reading, p) => {
      for (let k = 0; k < 4; k++) {
        const c = reading.turned(k, layout).cells;
        for (let i = 0; i < 96; i++) logp[(4 * p + k) * 96 + i] = Math.log(Math.min(1, Math.max(1e-6, c[i])));
      }
    });
    const tables: { faces: number[]; table: Float64Array }[] = [];
    for (const slot of [...layout.corners, ...layout.radial]) {
      const faces = [...new Set(slot.cells.map((c) => Math.floor(c / 16)))].sort((a, b) => a - b);
      if (faces.length < 2) continue;
      const size = 24 ** faces.length;
      const best = new Float64Array(size).fill(-Infinity);
      for (const option of slot.options) {
        const parts = slot.cells.map((cell, t) => ({ axis: faces.indexOf(Math.floor(cell / 16)), cell: cell % 16, colour: option.colours[t] }));
        for (let idx = 0; idx < size; idx++) {
          let v = 0, rem = idx;
          const coord: number[] = [];
          for (let a = faces.length - 1; a >= 0; a--) {
            coord[a] = rem % 24;
            rem = Math.floor(rem / 24);
          }
          for (const pt of parts) v += logp[coord[pt.axis] * 96 + pt.cell * 6 + pt.colour];
          if (v > best[idx]) best[idx] = v;
        }
      }
      tables.push({ faces, table: best });
    }
    const F = FACE_NAMES.indexOf('F');
    const others = range(6).filter((f) => f !== F);
    const perms = permutations(5).map((p) => p.map((x) => x + 1));
    const turnsList = product(range(5).map(() => range(4)));
    const total = perms.length * turnsList.length;
    const score = new Float64Array(total);
    const a = new Int32Array(6);
    for (let pi = 0; pi < perms.length; pi++)
      for (let ti = 0; ti < turnsList.length; ti++) {
        a[F] = 0;
        others.forEach((f, j) => (a[f] = perms[pi][j] * 4 + turnsList[ti][j]));
        let s = 0;
        for (const { faces, table } of tables) {
          let idx = 0;
          for (const f of faces) idx = idx * 24 + a[f];
          s += table[idx];
        }
        score[pi * turnsList.length + ti] = s;
      }
    const n = Math.min(top, total);
    const order = range(total).sort((i, j) => score[j] - score[i] || i - j).slice(0, n);
    return order.map((i) => {
      const pi = Math.floor(i / turnsList.length), ti = i % turnsList.length;
      a[F] = 0;
      others.forEach((f, j) => (a[f] = perms[pi][j] * 4 + turnsList[ti][j]));
      const facesOf = new Array(6).fill(0), turnOf = new Array(6).fill(0);
      for (let f = 0; f < 6; f++) {
        facesOf[Math.floor(a[f] / 4)] = f;
        turnOf[Math.floor(a[f] / 4)] = a[f] % 4;
      }
      return [facesOf, turnOf, score[i]];
    });
  }

  /** Six photos in any order and any way up -> the legal cube they show (``colours``: the layout, if chosen). */
  async scan(images: Picture[], quads: P2[][], colours?: ColourLayout | null, progress?: (step: string) => void): Promise<ScanResult> {
    const readings: FaceReading[] = [];
    for (let i = 0; i < images.length; i++) {
      progress?.(`Reading photo ${i + 1} of 6`);
      readings.push(await this.read(images[i], quads[i]));
    }
    progress?.('Fitting the photos together');
    let arrangement: Arrangement, chosen: ColourLayout, alternatives: [ColourLayout, number][];
    if (!colours) [arrangement, chosen, alternatives] = this.findColours(readings);
    else {
      chosen = colours;
      arrangement = this.findArrangement(readings, 24, colours);
      const [best, found, others] = this.findColours(readings);
      const offered: [ColourLayout, number][] = [[found, 0], ...others];
      alternatives = offered.filter(([c]) => !c.equals(colours)).map(([c, d]) => [c, arrangement.score - (best.score - d)]);
      if (!colours.isDefault && alternatives.every(([c]) => !c.isDefault)) alternatives.unshift([this.layout.colourLayouts[0], 0]);
      alternatives = alternatives.slice(0, COLOUR_CANDIDATES);
    }
    return { decode: arrangement.decode!, turns: arrangement.turns, readings, faces: arrangement.faces, arrangement, colours: chosen, alternatives };
  }

  /** The face flattened upright, for the page. */
  flatten(img0: Picture, quad0: readonly P2[], size = 384): Picture {
    const { img, quad } = preparePhoto(img0, quad0, size);
    return warp(img, mul3(faceToPhoto(quad), planeMap(size, 1.15)), size);
  }
}
