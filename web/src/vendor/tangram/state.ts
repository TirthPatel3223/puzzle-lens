import type { PuzzleModel } from './model';
import { type Axis, type Move, inRegion } from './moves';
import { type Mat3, type Vec3, mat3Vec } from '../puzzle/vec';

/**
 * Puzzle state: one rotation-group element per piece. Every turning axis passes through the
 * centre, so a piece's orientation fully determines where it is.
 */
export class PuzzleState {
  private constructor(
    readonly model: PuzzleModel,
    readonly orient: Int32Array,
  ) {}

  static solved(model: PuzzleModel): PuzzleState {
    return new PuzzleState(model, new Int32Array(model.pieces.length).fill(model.group.identity));
  }

  clone(): PuzzleState {
    return new PuzzleState(this.model, this.orient.slice());
  }

  pieceMatrix(i: number): Mat3 {
    return this.model.group.elements[this.orient[i]];
  }

  worldCentroid(i: number): Vec3 {
    return mat3Vec(this.pieceMatrix(i), this.model.pieces[i].poly.centroid);
  }

  /** Is piece i currently inside the region that the given axis turns? */
  isInPart(i: number, axis: Axis): boolean {
    return inRegion(this.model.axes[axis].region, this.worldCentroid(i));
  }

  movingPieces(move: Move): number[] {
    const out: number[] = [];
    for (let i = 0; i < this.model.pieces.length; i++) if (this.isInPart(i, move.axis)) out.push(i);
    return out;
  }

  /** Apply a move; returns the indices of the pieces that moved. */
  apply(move: Move): number[] {
    const moving = this.movingPieces(move);
    const g = this.model.moveElement(move);
    for (const i of moving) this.orient[i] = this.model.group.mul(g, this.orient[i]);
    return moving;
  }

  /** Every piece back in its home position and orientation. */
  isSolved(): boolean {
    return this.orient.every((g) => g === this.model.group.identity);
  }
}
