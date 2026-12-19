import { type Mat3, mat3Mul } from '../puzzle/vec';
import { CORNER_SLOTS, type Face, GEAR_SLOTS, RADIAL_SLOTS, RZ, inFaceLayer, inRingOf } from './geometry';
import { CORNER_SLOT_OF_ORI, CUBE_GROUP, PIECES } from './model';
import { quarterTable, wholeCubeTable } from './moves';
import type { Move } from './notation';

interface MovingParts {
  /** Pieces that turn 90° with the face. */
  readonly layer: number[];
  /** Pieces of the middle ring that follow 45° (gears also spin). */
  readonly ring: number[];
}

/**
 * Puzzle state: for every piece, its slot and orientation.
 * - Corners: `slot` = corner slot, `ori` = CUBE_GROUP index (rotation applied to the UFR prototype).
 * - Centres, edges (radial slots) and gears: `ori` = k, quarter turns about the slot's outward axis.
 */
export class MalteseState {
  private constructor(
    readonly slot: Int8Array,
    readonly ori: Int8Array,
  ) {}

  static solved(): MalteseState {
    const slot = new Int8Array(PIECES.length);
    const ori = new Int8Array(PIECES.length);
    for (const p of PIECES) {
      slot[p.id] = p.home;
      ori[p.id] = p.kind === 'corner' ? p.homeOri : 0;
    }
    return new MalteseState(slot, ori);
  }

  clone(): MalteseState {
    return new MalteseState(this.slot.slice(), this.ori.slice());
  }

  /**
   * A state from explicit poses (Cube Scanner addition): `slot[id]` and `ori[id]` for all 50 pieces, in
   * the encoding described on the class. The arrays are copied. Nothing checks that the arrangement
   * can be reached by moves; see `poseProblems` for the checks that can be made piece by piece.
   */
  static fromPoses(slot: ArrayLike<number>, ori: ArrayLike<number>): MalteseState {
    if (slot.length !== PIECES.length || ori.length !== PIECES.length) {
      throw new Error(`fromPoses needs ${PIECES.length} slots and orientations`);
    }
    return new MalteseState(Int8Array.from(slot), Int8Array.from(ori));
  }

  /** The same arrangement after turning the whole puzzle by CUBE_GROUP element `rot` (Cube Scanner addition). */
  rotated(rot: number): MalteseState {
    const t = wholeCubeTable(rot);
    const out = this.clone();
    for (const p of PIECES) {
      const i = p.id;
      if (p.kind === 'corner') {
        const o = CUBE_GROUP.mul(rot, this.ori[i]);
        out.ori[i] = o;
        out.slot[i] = CORNER_SLOT_OF_ORI[o];
        continue;
      }
      const st = p.kind === 'gear' ? t.gear[this.slot[i]] : t.radial[this.slot[i]];
      out.slot[i] = st.to;
      out.ori[i] = (this.ori[i] + st.dk) % 4;
    }
    return out;
  }

  /** One quarter turn of a face (dir +1 = clockwise seen from outside). */
  applyQuarter(face: Face, dir: 1 | -1): void {
    const t = quarterTable(face, dir);
    for (const p of PIECES) {
      const i = p.id;
      if (p.kind === 'corner') {
        if (!inFaceLayer(CORNER_SLOTS[this.slot[i]].dir, face)) continue;
        const o = CUBE_GROUP.mul(t.cornerRot, this.ori[i]);
        this.ori[i] = o;
        this.slot[i] = CORNER_SLOT_OF_ORI[o];
        continue;
      }
      const st = p.kind === 'gear' ? t.gear[this.slot[i]] : t.radial[this.slot[i]];
      if (!st) continue;
      this.slot[i] = st.to;
      this.ori[i] = (this.ori[i] + st.dk) % 4;
    }
  }

  apply(move: Move): void {
    const dir = move.amount > 0 ? 1 : -1;
    for (let q = 0; q < Math.abs(move.amount); q++) this.applyQuarter(move.face, dir);
  }

  /** Rotation taking the piece's prototype (built in its slot frame / the UFR position) to where it is now. */
  matrix(id: number): Mat3 {
    const p = PIECES[id];
    if (p.kind === 'corner') return CUBE_GROUP.elements[this.ori[id]];
    const frame = p.kind === 'gear' ? GEAR_SLOTS[this.slot[id]].frame : RADIAL_SLOTS[this.slot[id]].frame;
    return mat3Mul(frame, RZ[this.ori[id]]);
  }

  /** Pieces that move when `face` turns: its face layer (90°) and its middle ring (45°). */
  movingParts(face: Face): MovingParts {
    const layer: number[] = [];
    const ring: number[] = [];
    for (const p of PIECES) {
      const dir =
        p.kind === 'corner'
          ? CORNER_SLOTS[this.slot[p.id]].dir
          : p.kind === 'gear'
            ? GEAR_SLOTS[this.slot[p.id]].dir
            : RADIAL_SLOTS[this.slot[p.id]].dir;
      if (inFaceLayer(dir, face)) layer.push(p.id);
      else if (p.kind !== 'corner' && inRingOf(dir, face)) ring.push(p.id);
    }
    return { layer, ring };
  }

  /**
   * Solved as it looks: every sticker on its own face and every piece flush. Gears of one colour are
   * interchangeable, and a centre's square sticker looks the same turned in place.
   */
  isSolved(): boolean {
    for (const p of PIECES) {
      const s = this.slot[p.id];
      const k = this.ori[p.id];
      switch (p.kind) {
        case 'corner':
          if (k !== p.homeOri) return false;
          break;
        case 'centre':
          if (s !== p.home) return false;
          break;
        case 'edge':
          if (s !== p.home || k !== 0) return false;
          break;
        case 'gear':
          if (GEAR_SLOTS[s].face !== GEAR_SLOTS[p.home].face || k !== 0) return false;
          break;
      }
    }
    return true;
  }
}

