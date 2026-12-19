import type { EdgeName } from './geometry';
import type { Turn } from './state';

/**
 * Notation (TwistyPuzzles forum convention for jumbling copters):
 *   UF    turn the UF edge 180°
 *   UF+   turn UF clockwise (seen from outside, looking at the edge) to its next jumble stop
 *   UF-   turn UF anticlockwise to its next stop
 * A stop is where the turning part lines up with a neighbouring edge's cut (70.5°, 109.5°, … from
 * a cube), so + and - depend on the current state; a turn keeps the exact angle it resolved to.
 */
export interface AppliedTurn extends Turn {
  readonly edge: EdgeName;
  readonly kind: 'half' | 'stop';
  /** +1 clockwise. */
  readonly dir: 1 | -1;
}

export function formatTurn(t: AppliedTurn): string {
  return t.kind === 'half' ? t.edge : `${t.edge}${t.dir > 0 ? '+' : '-'}`;
}
