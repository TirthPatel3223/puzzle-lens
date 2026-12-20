/**
 * The Maltese Gear Cube (scanner/maltese/layout.py), read from shared/maltese/layout.json and solver_map.json. An
 * observation is, per face, a 4x4 grid of colour cells and 4 gears (colour and quarter turn). Colours 0-5: white,
 * yellow, green, blue, red, purple (the engine's faces U D F B L R).
 */
import layoutJson from '../../../../shared/maltese/layout.json';
import solverMap from '../../../../shared/maltese/solver_map.json';
import { ColourLayout, colourAction, cubeRotations, layoutClasses, type Vec3 } from '../colours';
import { mod, range, UserError } from '../util';

export const N_CELLS = 96, N_GEARS = 24, N_COLOURS = 6, STATE_DIM = 144;
export const FACE_NAMES = ['U', 'D', 'F', 'B', 'L', 'R'] as const;

export interface Observation {
  readonly cells: number[];
  readonly gearColour: number[];
  readonly gearQuarter: number[];
}

export const sameObservation = (a: Observation, b: Observation) =>
  a.cells.every((x, i) => x === b.cells[i]) && a.gearColour.every((x, i) => x === b.gearColour[i]) && a.gearQuarter.every((x, i) => x === b.gearQuarter[i]);

/** A move or whole-cube rotation: new.cells[i] = old.cells[cells[i]]; a gear comes from gears[i], quarter + dk[i]. */
export class Rearrangement {
  constructor(readonly cells: number[], readonly gears: number[], readonly dk: number[]) {}

  apply(o: Observation): Observation {
    return {
      cells: this.cells.map((c) => o.cells[c]),
      gearColour: this.gears.map((g) => o.gearColour[g]),
      gearQuarter: this.gears.map((g, i) => mod(o.gearQuarter[g] + this.dk[i], 4)),
    };
  }
}

export interface SlotOption {
  readonly piece: number;
  readonly turn: number;
  readonly colours: number[];
}

export interface Slot {
  readonly index: number;
  readonly name: string;
  readonly kind: string;
  readonly cells: number[];
  readonly options: SlotOption[];
}

type Raw = typeof layoutJson;

export class MalteseLayout {
  readonly colourNames: string[];
  readonly pieces: { id: number; kind: string; colours: number[] }[];
  readonly corners: Slot[];
  readonly radial: Slot[];
  readonly gearSlot: number[];
  readonly moves: Record<string, Rearrangement>;
  readonly rotations: Rearrangement[];
  readonly groupMul: number[][];
  readonly groupInv: number[];
  readonly pegged: { piece: number; ori: number; slot: number };
  readonly solved: Observation;
  readonly grid: { cornerCells: number[]; edgeCells: number[][]; centreCells: number[] };
  readonly geometry: { cellPoints: number[][]; gearPositions: number[][] };
  readonly colourCode: number[];
  readonly solverCell: number[];
  readonly solverGear: number[];
  readonly gearSign: number;
  readonly gearOffset: number[];
  /** The solver's moves (U, U', L, ...) as engine moves: the face (named by solved colour) and its signed quarter turns. */
  readonly solverMoves: Record<string, { face: string; amount: number }>;
  readonly colourNormals: Vec3[];
  readonly colourActions: number[][];
  readonly colourLayouts: ColourLayout[];

  constructor(raw: Raw, sm: typeof solverMap) {
    const r = raw as unknown as Record<string, any>;
    this.colourNames = r.colours.map((c: { name: string }) => c.name);
    this.pieces = r.pieces;
    const slots = (items: any[], turn: string, kind?: string): Slot[] =>
      items.map((s) => ({ index: s.slot, name: s.name, kind: kind ?? s.kind, cells: s.cells, options: s.options.map((o: any) => ({ piece: o.piece, turn: o[turn], colours: o.colours })) }));
    this.corners = slots(r.corners, 'ori', 'corner');
    this.radial = slots(r.radial, 'k');
    this.gearSlot = r.gears.map((g: { slot: number }) => g.slot);
    const rearr = (m: any) => new Rearrangement(m.cells, m.gears, m.dk);
    this.moves = Object.fromEntries(Object.entries(r.moves).map(([k, m]) => [k, rearr(m)]));
    this.rotations = r.rotations.map(rearr);
    this.groupMul = r.cubeGroup.mul;
    this.groupInv = r.cubeGroup.inv;
    this.pegged = r.pegged;
    this.solved = { cells: r.solved.cells, gearColour: r.solved.gearColour, gearQuarter: r.solved.gearQuarter };
    this.grid = r.grid;
    this.geometry = r.geometry;
    const s = sm as unknown as Record<string, any>;
    this.colourCode = s.colourCode;
    this.solverCell = s.cell;
    this.solverGear = s.gear;
    this.gearSign = Number(s.gearSign);
    this.gearOffset = s.gearOffset;
    this.solverMoves = s.moves;

    const faceDir: Record<string, Vec3> = { U: [0, 1, 0], D: [0, -1, 0], F: [0, 0, 1], B: [0, 0, -1], L: [-1, 0, 0], R: [1, 0, 0] };
    this.colourNormals = range(N_COLOURS).map(() => [0, 0, 0] as Vec3);
    FACE_NAMES.forEach((name, f) => {
      const count = new Array(N_COLOURS).fill(0);
      for (let i = 16 * f; i < 16 * f + 16; i++) count[this.solved.cells[i]]++;
      this.colourNormals[count.indexOf(Math.max(...count))] = faceDir[name];
    });
    this.colourActions = cubeRotations().map((m) => colourAction(m, this.colourNormals));
    this.colourLayouts = layoutClasses(this.colourActions, this.colourNormals);
  }

  /** The solver's 144-entry array (the observation in the solver's frame). */
  toSolver(o: Observation): number[] {
    const out = new Array(STATE_DIM).fill(0);
    this.solverCell.forEach((s, i) => (out[s] = this.colourCode[o.cells[i]]));
    this.solverGear.forEach((s, i) => {
      out[96 + s] = this.colourCode[o.gearColour[i]];
      out[120 + s] = mod(this.gearSign * o.gearQuarter[i] + this.gearOffset[i], 4);
    });
    return out;
  }

  fromSolver(state: readonly number[]): Observation {
    if (state.length !== STATE_DIM || state.slice(0, 120).some((x) => x < 0 || x > 5) || state.slice(120).some((x) => x < 0 || x > 3))
      throw new UserError('the solver array is 144 entries: colour codes 0-5, then gear rotations 0-3');
    const back = new Array(6);
    this.colourCode.forEach((code, c) => (back[code] = c));
    return {
      cells: this.solverCell.map((s) => back[state[s]]),
      gearColour: this.solverGear.map((s) => back[state[96 + s]]),
      gearQuarter: this.solverGear.map((s, i) => mod(this.gearSign * (state[120 + s] - this.gearOffset[i]), 4)),
    };
  }

  /** A solver word ("U L'3 F2") as engine moves [(face, signed quarter turns)]. */
  solverWordToEngine(word: string): [string, number][] {
    return word.split(/\s+/).filter(Boolean).map((token) => {
      const m = /^([A-Za-z])(\d*)('?)(\d*)$/.exec(token);
      const move = m && this.solverMoves[m[1].toUpperCase() + m[3]];
      if (!m || !move) throw new UserError(`cannot read the solver's move '${token}'`);
      return [move.face, move.amount * Number(m[2] || m[4] || 1)];
    });
  }
}

let cached: MalteseLayout | null = null;
export const loadLayout = () => (cached ??= new MalteseLayout(layoutJson, solverMap));
