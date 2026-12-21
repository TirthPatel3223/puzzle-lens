/**
 * The puzzle's position: how every piece has been rotated from its solved place, as an index into the
 * 60-element rotation group (geometry.ts), so turns never drift however long a scramble is.
 *
 * Nothing ever blocks, so any move applies to any state. Only face turns exist, so the centres stay
 * where they are; "solved" still means 12 single-coloured faces, scored the best of the 60 ways of
 * holding the puzzle (with the centres fixed that is the way it is held).
 */

import { type Mat3, type Vec3, mat3Vec } from './lib/vec';
import { FACES, FACE_COUNT, GROUP, GROUP_SIZE, type Move, MUL, carries, faceOfPoint, moveElement } from './geometry';
import { PIECES, PIECE_COUNT } from './pieces';

/** Home face of every sticker, per piece. */
const HOME: readonly (readonly number[])[] = PIECES.map((p) => p.stickers.map((s) => s.face));

/** SPOT[g * 12 + f]: the face that face f's normal is turned to by group element g. */
const SPOT: Int8Array = (() => {
  const t = new Int8Array(GROUP_SIZE * FACE_COUNT);
  for (let g = 0; g < GROUP_SIZE; g++) {
    for (let f = 0; f < FACE_COUNT; f++) t[g * FACE_COUNT + f] = faceOfPoint(mat3Vec(GROUP[g], FACES[f].n));
  }
  return t;
})();

export class MegaminxState {
  private constructor(
    /** Group element of every piece: its rotation from the solved place. */
    private readonly poses: Int16Array,
    /** Current representative point of every piece. */
    private readonly points: Vec3[],
  ) {}

  static solved(): MegaminxState {
    return new MegaminxState(
      new Int16Array(PIECE_COUNT),
      PIECES.map((p) => p.rep),
    );
  }

  clone(): MegaminxState {
    return new MegaminxState(this.poses.slice(), [...this.points]);
  }

  /** Group element index of the piece's rotation from its solved place. */
  poseIndex(piece: number): number {
    return this.poses[piece];
  }

  /** Rotation of the piece from its solved place. */
  pose(piece: number): Mat3 {
    return GROUP[this.poses[piece]];
  }

  point(piece: number): Vec3 {
    return this.points[piece];
  }

  /** The pieces a move carries. */
  members(move: Pick<Move, 'face'>): number[] {
    const out: number[] = [];
    for (let i = 0; i < PIECE_COUNT; i++) if (carries(this.points[i], move)) out.push(i);
    return out;
  }

  apply(move: Move): void {
    const g = moveElement(move);
    const r = GROUP[g];
    for (const i of this.members(move)) {
      this.poses[i] = MUL[g * GROUP_SIZE + this.poses[i]];
      this.points[i] = mat3Vec(r, this.points[i]);
    }
  }

  /** Is every face a single colour, however the puzzle is held? */
  isSolved(): boolean {
    return this.wrongStickers() === 0;
  }

  /** Stickers off their face, with the puzzle held whichever of its 60 ways makes that fewest. */
  wrongStickers(): number {
    // seen[at * 12 + home]: stickers now facing `at` that belong on `home`
    const seen = new Int16Array(FACE_COUNT * FACE_COUNT);
    let total = 0;
    for (let i = 0; i < PIECE_COUNT; i++) {
      const g = this.poses[i] * FACE_COUNT;
      for (const home of HOME[i]) {
        seen[SPOT[g + home] * FACE_COUNT + home]++;
        total++;
      }
    }
    let best = 0;
    for (let r = 0; r < GROUP_SIZE; r++) {
      let right = 0;
      for (let home = 0; home < FACE_COUNT; home++) right += seen[SPOT[r * FACE_COUNT + home] * FACE_COUNT + home];
      best = Math.max(best, right);
    }
    return total - best;
  }
}
