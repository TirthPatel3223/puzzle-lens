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
import { type NetworkLoader, Vision, writeContext } from '../vision';
import { type DecodeResult, decodeProbs } from './decode';
import { FACE_NAMES, type MalteseLayout, N_CELLS, N_COLOURS, N_GEARS, loadLayout } from './layout';

const FACE_CORNERS: P2[] = [[-1, 1], [1, 1], [1, -1], [-1, -1]];
export const CROP = 96, CONTEXT = 96, CONTEXT_HALF = 1.25;
const CANON: Record<string, [[number, number], number]> = { star: [[-0.5, 0.5], 0.47], gear: [[0, 0.44], 0.38], edge: [[0, 0.86], 0.28], centre: [[0, 0], 0.3] };
const CROPS: [string, number][] = [...range(4).map((p) => ['star', p] as [string, number]), ...range(4).map((p) => ['gear', p] as [string, number]), ...range(4).map((p) => ['edge', p] as [string, number]), ['centre', 0]];
const COLOUR_CANDIDATES = 3;
/** Looks per photo when one is not enough (see ``scan``). */
const LOOKS = 5;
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

interface QuickTables {
  /** Slots spanning two or three faces: their faces (sorted), and per option its parts grouped by face in the order
   * the slot names them (each face's parts come together): the face's axis and each part's cell * 6 + colour. */
  slots: { faces: number[]; options: { axis: number; offs: number[] }[][] }[];
  perms: Int32Array; turnsList: Int32Array; F: number; others: number[];
  /** Per slot and turn tuple: the table offset the five turns add (the F face is upright). */
  turnOffset: Int32Array;
}
let quickCache: QuickTables | null = null;

function quickTables(layout: MalteseLayout): QuickTables {
  if (quickCache) return quickCache;
  const slots: QuickTables['slots'] = [];
  for (const slot of [...layout.corners, ...layout.radial]) {
    const faces = [...new Set(slot.cells.map((c) => Math.floor(c / 16)))].sort((a, b) => a - b);
    if (faces.length < 2) continue;
    if (faces.length > 3) throw new Error(`slot ${slot.name} spans ${faces.length} faces`);
    const options = slot.options.map((o) => {
      const groups: { axis: number; offs: number[] }[] = [];
      slot.cells.forEach((cell, t) => {
        const axis = faces.indexOf(Math.floor(cell / 16)), off = (cell % 16) * 6 + o.colours[t];
        if (groups.length && groups[groups.length - 1].axis === axis) groups[groups.length - 1].offs.push(off);
        else if (groups.some((g) => g.axis === axis)) throw new Error(`slot ${slot.name}: a face's cells are not together`);
        else groups.push({ axis, offs: [off] });
      });
      return groups;
    });
    slots.push({ faces, options });
  }
  const F = FACE_NAMES.indexOf('F'), others = range(6).filter((f) => f !== F);
  const turns = product(range(5).map(() => range(4)));
  const turnOffset = new Int32Array(slots.length * turns.length);
  slots.forEach(({ faces }, t) => turns.forEach((tt, ti) => {
    let idx = 0;
    for (const f of faces) idx = idx * 24 + (f === F ? 0 : tt[others.indexOf(f)]);
    turnOffset[t * turns.length + ti] = idx;
  }));
  return (quickCache = {
    slots,
    perms: Int32Array.from(permutations(5).flatMap((p) => p.map((x) => x + 1))),
    turnsList: Int32Array.from(turns.flat()),
    F, others, turnOffset,
  });
}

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
  async read(img: Picture, quad: readonly P2[], looks = LOOKS): Promise<FaceReading> {
    const out = await this.readLooks(img, quad, CROPS.length, CROP, CONTEXT, looks, 640, this.cut);
    const { star, edge, centre } = out;
    const { star: sc, edge: ec, centre: cc } = faceCells(this.layout);
    const cells = new Float64Array(16 * N_COLOURS);
    sc.forEach((c, i) => cells.set(star.subarray(i * 6, i * 6 + 6), c * 6));
    ec.flat().forEach((c, i) => cells.set(edge.subarray(i * 6, i * 6 + 6), c * 6));
    cc.forEach((c, i) => cells.set(centre.subarray(i * 6, i * 6 + 6), c * 6));
    return new FaceReading(cells, out.gear_colour, out.gear_quarter);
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
    const q = quickTables(layout);
    const logp = new Float64Array(24 * 16 * 6);                // photo * 4 + turn, cell, colour
    readings.forEach((reading, p) => {
      for (let k = 0; k < 4; k++) {
        const c = reading.turned(k, layout).cells;
        for (let i = 0; i < 96; i++) logp[(4 * p + k) * 96 + i] = Math.log(Math.min(1, Math.max(1e-6, c[i])));
      }
    });
    // Per slot, the best option's score for every way its faces can be shown: the parts are added in the slot's order,
    // as the Python side's broadcast sums are.
    const tables = q.slots.map(({ faces, options }) => {
      const D = faces.length, size = 24 ** D;
      const best = new Float64Array(size).fill(-Infinity);
      for (const groups of options) {
        // Nested loops over the faces in the order the parts name them; the innermost entry is the full sum.
        const [g0, g1, g2] = groups;
        const s0 = 24 ** (D - 1 - g0.axis), s1 = 24 ** (D - 1 - g1.axis), s2 = g2 ? 24 ** (D - 1 - g2.axis) : 0;
        for (let x = 0; x < 24; x++) {
          let v0 = 0;
          for (const o of g0.offs) v0 += logp[x * 96 + o];
          for (let y = 0; y < 24; y++) {
            let v1 = v0;
            for (const o of g1.offs) v1 += logp[y * 96 + o];
            if (!g2) {
              const idx = x * s0 + y * s1;
              if (v1 > best[idx]) best[idx] = v1;
              continue;
            }
            const base = x * s0 + y * s1, offs = g2.offs;
            for (let z = 0; z < 24; z++) {
              let v = v1;
              for (let t = 0; t < offs.length; t++) v += logp[z * 96 + offs[t]];
              if (v > best[base + z * s2]) best[base + z * s2] = v;
            }
          }
        }
      }
      return best;
    });
    // Every arrangement (photo 0 is the F face, upright), the best ``top`` kept by (score desc, index asc).
    const { perms, turnsList, F, others } = q;
    const T = turnsList.length / 5, total = (perms.length / 5) * T, n = Math.min(top, total);
    const keepI = new Int32Array(n), keepS = new Float64Array(n);
    let kept = 0;
    const a = new Int32Array(6);
    // A table's entry is base (from the photo order) + offset (from the turns): idx = sum over its faces of a[f] * stride.
    const nt = tables.length, base = new Int32Array(nt);
    for (let pi = 0, i = 0; pi < perms.length / 5; pi++) {
      a[F] = 0;
      for (let j = 0; j < 5; j++) a[others[j]] = perms[pi * 5 + j] * 4;
      for (let t = 0; t < nt; t++) {
        const faces = q.slots[t].faces;
        let idx = 0;
        for (let f = 0; f < faces.length; f++) idx = idx * 24 + a[faces[f]];
        base[t] = idx;
      }
      for (let ti = 0; ti < T; ti++, i++) {
        let s = 0;
        for (let t = 0; t < nt; t++) s += tables[t][base[t] + q.turnOffset[t * T + ti]];
        if (kept === n && !(s > keepS[n - 1])) continue;
        let at = kept < n ? kept++ : n - 1;
        while (at > 0 && keepS[at - 1] < s) {
          keepS[at] = keepS[at - 1];
          keepI[at] = keepI[at - 1];
          at--;
        }
        keepS[at] = s;
        keepI[at] = i;
      }
    }
    return Array.from(keepI.subarray(0, kept), (i, r) => {
      const pi = Math.floor(i / T), ti = i % T;
      a[F] = 0;
      for (let j = 0; j < 5; j++) a[others[j]] = perms[pi * 5 + j] * 4 + turnsList[ti * 5 + j];
      const facesOf = new Array(6).fill(0), turnOf = new Array(6).fill(0);
      for (let f = 0; f < 6; f++) {
        facesOf[Math.floor(a[f] / 4)] = f;
        turnOf[Math.floor(a[f] / 4)] = a[f] % 4;
      }
      return [facesOf, turnOf, keepS[r]];
    });
  }

  /** Six photos in any order and any way up -> the legal cube they show (``colours``: the layout, if chosen). */
  async scan(images: Picture[], quads: P2[][], colours?: ColourLayout | null, progress?: (step: string) => void): Promise<ScanResult> {
    // One look at each photo first; only an answer that is not legal and clear is read again with every look (the
    // first look is kept, so that costs no more than reading with every look at once).
    const quick = await this.scanLooks(images, quads, 1, colours, progress);
    if (quick.decode.legal && margin(quick.arrangement) >= DOUBT_NATS) return quick;
    return this.scanLooks(images, quads, LOOKS, colours, progress, ' more closely');
  }

  private async scanLooks(images: Picture[], quads: P2[][], looks: number, colours?: ColourLayout | null, progress?: (step: string) => void, how = ''): Promise<ScanResult> {
    const readings: FaceReading[] = [];
    for (let i = 0; i < images.length; i++) {
      progress?.(`Reading photo ${i + 1} of 6${how}`);
      readings.push(await this.read(images[i], quads[i], looks));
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
    const { img, quad } = this.forPicture(img0, quad0, 640, size);
    return warp(img, mul3(faceToPhoto(quad), planeMap(size, 1.15)), size);
  }
}
