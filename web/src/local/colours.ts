/**
 * Colour layouts (scanner/colours.py): which colour a particular cube shows where the model has each of its six.
 * ``paint[c]`` is the colour this cube shows where the model shows colour c. Layouts that differ by a symmetry of the
 * puzzle look the same to a scan, so one layout per class is kept. A layout other than the default must explain the
 * photos better by its prior, so a usual cube never reads as another.
 */
import type { ColoursInfo } from '../palette';
import { permutations, range } from './util';

export const N = 6;
export type Kind = 'default' | 'rearranged' | 'mirrored' | 'other';
const KINDS: Kind[] = ['default', 'rearranged', 'mirrored', 'other'];
/** Nats a layout of each kind must explain the photos better by than the default. */
export const PRIOR: Record<Kind, number> = { default: 0, rearranged: 12, mirrored: 16, other: 16 };

export type Vec3 = [number, number, number];
export type Mat3 = number[][];

export class ColourLayout {
  private readonly inv: number[];

  constructor(readonly paint: readonly number[], readonly kind: Kind) {
    this.inv = new Array(N);
    paint.forEach((p, c) => (this.inv[p] = c));
  }

  get isDefault(): boolean {
    return this.kind === 'default';
  }

  /** The cube's colour indices -> the model's (values >= 6 are kept). */
  toModel(values: readonly number[]): number[] {
    return values.map((v) => (v < N ? this.inv[v] : v));
  }

  /** Per-colour scores (rows of k columns) in the cube's colours -> the model's: column c is column paint[c]. */
  modelColumns(x: Float64Array, k: number): Float64Array {
    if (this.isDefault) return x;
    const out = new Float64Array(x.length);
    for (let r = 0; r < x.length; r += k) {
      for (let c = 0; c < k; c++) out[r + c] = x[r + (c < N ? this.paint[c] : c)];
    }
    return out;
  }

  equals(o: ColourLayout): boolean {
    return this.paint.every((p, i) => p === o.paint[i]);
  }

  static default(): ColourLayout {
    return new ColourLayout(range(N), 'default');
  }
}

const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const mulV = (m: Mat3, v: readonly number[]): Vec3 => [dot(m[0], v), dot(m[1], v), dot(m[2], v)];
const det3 = (m: Mat3) =>
  m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

/** How a whole-puzzle turn moves the colours: colour c goes where colour a[c]'s face was. */
export function colourAction(matrix: Mat3, normals: readonly Vec3[]): number[] {
  return range(N).map((c) => {
    const t = mulV(matrix, normals[c]);
    let best = 0;
    for (let j = 1; j < N; j++) if (dot(normals[j], t) > dot(normals[best], t)) best = j;
    return best;
  });
}

/** The 24 rotations of a cube, in itertools order (permutations of the axes, then signs). */
export function cubeRotations(): Mat3[] {
  const out: Mat3[] = [];
  for (const axes of permutations(3)) {
    for (const s of [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]]) {
      const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      axes.forEach((a, i) => (m[a][i] = s[i]));
      if (Math.round(det3(m)) === 1) out.push(m);
    }
  }
  return out;
}

const key = (p: readonly number[]) => p.join(',');

function kindOf(paint: readonly number[], normals: readonly Vec3[], defaultClass: Set<string>): Kind {
  if (defaultClass.has(key(paint))) return 'default';
  const opposite = range(N).map((c) => {
    let best = 0;
    for (let j = 1; j < N; j++) if (dot(normals[j], normals[c]) < dot(normals[best], normals[c])) best = j;
    return best;
  });
  if (range(N).some((c) => paint[opposite[c]] !== opposite[paint[c]])) return 'other';
  const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let c = 0; c < N; c++) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) m[i][j] += (normals[paint[c]][i] * normals[c][j]) / 2;
  return det3(m) > 0 ? 'rearranged' : 'mirrored';
}

/** Fewest colours changed, then swaps rather than longer cycles, then the permutation itself. */
function simplicity(p: readonly number[]): number[] {
  const seen = new Set<number>();
  let longCycles = 0;
  for (let c = 0; c < N; c++) {
    let k = 0, j = c;
    while (!seen.has(j)) {
      seen.add(j);
      j = p[j];
      k++;
    }
    if (k > 2) longCycles++;
  }
  return [range(N).filter((c) => p[c] !== c).length, longCycles, ...p];
}

const lexLess = (a: number[], b: number[]) => {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i];
  return false;
};

/** One layout per class a scan cannot tell apart (paint ~ paint ∘ a), the default first, then by kind. */
export function layoutClasses(actions: readonly (readonly number[])[], normals: readonly Vec3[]): ColourLayout[] {
  const acts = actions.map((a) => a.slice());
  const identity = range(N);
  if (!acts.some((a) => key(a) === key(identity))) acts.push(identity);
  const defaultClass = new Set(acts.map(key));
  const seen = new Set<string>();
  const reps: ColourLayout[] = [];
  for (const p of permutations(N)) {
    if (seen.has(key(p))) continue;
    const orbit = acts.map((a) => range(N).map((c) => p[a[c]]));
    orbit.forEach((o) => seen.add(key(o)));
    let rep = orbit.find((o) => key(o) === key(identity));
    if (!rep) rep = orbit.reduce((best, o) => (lexLess(simplicity(o), simplicity(best)) ? o : best));
    reps.push(new ColourLayout(rep, kindOf(rep, normals, defaultClass)));
  }
  reps.sort((a, b) => KINDS.indexOf(a.kind) - KINDS.indexOf(b.kind) || (lexLess(simplicity(a.paint), simplicity(b.paint)) ? -1 : lexLess(simplicity(b.paint), simplicity(a.paint)) ? 1 : 0));
  return reps;
}

/** The class representative of the layout a page asked for (null: the model's own). */
export function representative(layouts: readonly ColourLayout[], paint: readonly number[] | null | undefined, actions: readonly (readonly number[])[]): ColourLayout {
  if (paint == null) return layouts[0];
  if (paint.length !== N || [...paint].sort().some((x, i) => x !== i)) throw new Error('colours must list each of the six colours 0-5 once');
  const orbit = new Set([...actions, range(N)].map((a) => key(range(N).map((c) => paint[a[c]]))));
  const found = layouts.find((l) => orbit.has(key(l.paint)));
  if (!found) throw new Error('no such colour layout');
  return found;
}

export function pageJson(layout: ColourLayout, names: readonly string[], nats?: number): ColoursInfo {
  const out: ColoursInfo = {
    paint: [...layout.paint],
    kind: layout.kind,
    usual: layout.isDefault,
    changed: layout.paint.flatMap((p, i) => (p !== i ? [{ model: names[i], cube: names[p] }] : [])),
  };
  return nats === undefined ? out : { ...out, nats: Math.round(nats * 10) / 10 };
}
