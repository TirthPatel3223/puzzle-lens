/**
 * The Tangram Cube Extreme (scanner/tangram/layout.py), read from shared/tangram/layout.json. An observation is one
 * value per position (120): a colour 0-5 or EMPTY (6). A state is one orientation per piece (45, indices into the 12
 * rotations); the core piece stays at the identity.
 */
import raw from '../../../../shared/tangram/layout.json';
import { ColourLayout, colourAction, layoutClasses, type Mat3, type Vec3 } from '../colours';
import { mod, range, UserError } from '../util';

export const N_COLOURS = 6, EMPTY = 6;
export const AXES = ['U', 'D', 'F', 'R', 'L'] as const;

export interface Placement { piece: number; ori: number; cell: number; positions: number[] }

export class TangramLayout {
  readonly colourNames: string[];
  readonly groupIdentity: number;
  readonly groupMatrices: Mat3[];
  readonly groupMul: number[][];
  readonly groupInv: number[];
  readonly nPieces: number;
  readonly pieceColours: number[][];
  readonly core: number;
  readonly nCells: number;
  readonly nPositions: number;
  readonly centre: Vec3[];
  readonly normal: Vec3[];
  readonly polygons: number[][][];
  readonly onCube: boolean[];
  readonly placements: Map<number, Placement>[];
  readonly homePositions: number[][];
  readonly axisCells: Record<string, Set<number>>;
  readonly axisStep: Record<string, number>;
  readonly solved: number[];
  readonly faceIds: string[];
  readonly faceEnd: string[];
  readonly faceRows: Mat3[];
  readonly faceMinCos: number;
  readonly stickerHomes: number[];
  readonly symmetries: number[];
  readonly colourNormals: Vec3[];
  readonly colourActions: number[][];
  readonly colourLayouts: ColourLayout[];

  constructor(r: any) {
    this.colourNames = r.colours.map((c: any) => c.name);
    const g = r.group;
    this.groupIdentity = g.identity;
    const flat: number[] = g.matrices.flat(2);
    this.groupMatrices = range(flat.length / 9).map((i) => [0, 1, 2].map((a) => flat.slice(i * 9 + a * 3, i * 9 + a * 3 + 3)));
    this.groupMul = g.mul;
    this.groupInv = g.inv;
    this.nPieces = r.pieces.length;
    this.pieceColours = r.pieces.map((p: any) => p.colours);
    this.core = this.pieceColours.findIndex((c) => c.length === 0);
    this.nCells = r.cells.length;
    this.nPositions = r.positions.length;
    this.centre = r.positions.map((p: any) => p.centre);
    this.normal = r.positions.map((p: any) => p.normal);
    this.polygons = r.positions.map((p: any) => p.polygon);
    this.onCube = r.positions.map((p: any) => p.onCube);
    this.placements = range(this.nPieces).map(() => new Map());
    for (const pl of r.placements) this.placements[pl.piece].set(pl.ori, { piece: pl.piece, ori: pl.ori, cell: pl.cell, positions: pl.positions });
    this.homePositions = r.pieces.map((p: any) => p.homePositions);
    this.axisCells = Object.fromEntries(Object.entries(r.axes).map(([a, v]: [string, any]) => [a, new Set<number>(v.cells)]));
    this.axisStep = Object.fromEntries(Object.entries(r.axes).map(([a, v]: [string, any]) => [a, Number(v.step)]));
    this.solved = r.solved;
    this.faceIds = r.faces.map((f: any) => f.face);
    this.faceEnd = r.faces.map((f: any) => f.end);
    this.faceRows = r.faces.map((f: any) => [f.right, f.up, f.normal]);
    this.faceMinCos = Number(r.faceMinCos);
    this.stickerHomes = this.homePositions.flat();
    const m = this.groupMatrices;
    this.symmetries = range(m.length).filter((i) => [0, 1, 2].every((c) => Math.abs(Math.abs(m[i][0][c]) + Math.abs(m[i][1][c]) + Math.abs(m[i][2][c]) - 1) < 1e-8)
      && m[i].flat().every((x) => Math.abs(Math.abs(x) - Math.round(Math.abs(x))) < 1e-8));
    this.colourNormals = range(N_COLOURS).map((c) => {
      const s = [0, 0, 0];
      let n = 0;
      this.solved.forEach((v, p) => { if (v === c && this.onCube[p]) { for (let a = 0; a < 3; a++) s[a] += this.normal[p][a]; n++; } });
      const len = Math.hypot(s[0] / n, s[1] / n, s[2] / n);
      return s.map((x) => Math.round(x / n / len)) as Vec3;
    });
    this.colourActions = this.symmetries.map((i) => colourAction(this.groupMatrices[i], this.colourNormals));
    this.colourLayouts = layoutClasses(this.colourActions, this.colourNormals);
  }

  get solvedOrient(): number[] {
    return new Array(this.nPieces).fill(this.groupIdentity);
  }

  cellOf(orient: readonly number[]): number[] {
    return orient.map((o, i) => this.placements[i].get(o)!.cell);
  }

  observe(orient: readonly number[]): number[] {
    const out = new Array(this.nPositions).fill(EMPTY);
    orient.forEach((o, i) => {
      const pl = this.placements[i].get(o);
      if (!pl) throw new UserError(`piece ${i} cannot be at orientation ${o}`);
      pl.positions.forEach((p, k) => (out[p] = this.pieceColours[i][k]));
    });
    return out;
  }

  stickerPositions(orient: readonly number[]): number[] {
    return orient.flatMap((o, i) => this.placements[i].get(o)!.positions);
  }

  turned(orient: readonly number[], g: number): number[] {
    return orient.map((o) => this.groupMul[g][o]);
  }

  /** Apply moves in the simulator's notation ("U2' F D R") to a state. */
  apply(orient: readonly number[], word: string | [string, number][]): number[] {
    const moves = typeof word === 'string' ? parseWord(word) : word;
    const o = orient.slice();
    for (const [axis, amount] of moves) {
      const cells = this.axisCells[axis];
      const g = amount > 0 ? this.axisStep[axis] : this.groupInv[this.axisStep[axis]];
      for (let k = 0; k < Math.abs(amount); k++) {
        const inside = range(this.nPieces).filter((i) => cells.has(this.placements[i].get(o[i])!.cell));
        for (const i of inside) o[i] = this.groupMul[g][o[i]];
      }
    }
    return o;
  }
}

const TOKEN = /^([UDFRLudfrl])(\d*)(['’`]?)(\d*)$/;

/** "U2' D F" -> [["U", -2], ["D", 1], ["F", 1]]. A flip is its own inverse (F' = F). */
export function parseWord(word: string): [string, number][] {
  const out: [string, number][] = [];
  for (const token of word.replace(/,/g, ' ').split(/\s+/).filter(Boolean)) {
    const m = TOKEN.exec(token);
    if (!m || (m[2] && m[4])) throw new UserError(`cannot read move '${token}'`);
    const axis = m[1].toUpperCase();
    const n = Number(m[2] || m[4] || 1);
    if ('FRL'.includes(axis)) {
      if (n % 2 === 0) throw new UserError(`${token} is a full turn of a flip`);
      out.push([axis, 1]);
      continue;
    }
    const a = mod(m[3] ? -n : n, 6);
    if (a === 0) throw new UserError(`${token} is a full turn`);
    out.push([axis, a > 3 ? a - 6 : a]);
  }
  return out;
}

export function formatMove(axis: string, amount: number): string {
  if ('FRL'.includes(axis)) return axis;
  const n = Math.abs(amount);
  return axis + (n === 1 ? '' : String(n)) + (amount < 0 ? "'" : '');
}

let cached: TangramLayout | null = null;
export const loadLayout = () => (cached ??= new TangramLayout(raw));
