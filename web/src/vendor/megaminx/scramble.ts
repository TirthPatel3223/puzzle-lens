/**
 * Scrambling: random face turns, played move by move from solved and listed line by line. Each turn
 * is one of the 12 faces turned one or two fifths either way. A face never follows itself (the two
 * would merge into one turn), and A B A is never played when A and B are opposite faces (they commute,
 * so it would be A2 B). Nothing ever blocks, so no search is needed; tools/megaminx/mixing.gen.ts
 * measures how far it mixes and sets the number of lines.
 */

import { TIMING } from './config';
import { FACE_COUNT, type Move, opposite } from './geometry';

export type Rng = () => number;

export const MOVES_PER_LINE = 10;

const AMOUNTS = [1, -1, 2, -2] as const;

export function scrambleLines(rng: Rng = Math.random, lines: number = TIMING.scrambleLines): Move[][] {
  const out: Move[][] = [];
  let last = -1;
  let before = -1;
  for (let l = 0; l < lines; l++) {
    const line: Move[] = [];
    for (let j = 0; j < MOVES_PER_LINE; j++) {
      let face: number;
      do face = Math.floor(rng() * FACE_COUNT);
      while (face === last || (face === before && opposite(face) === last));
      line.push({ face, k: AMOUNTS[Math.floor(rng() * AMOUNTS.length)] });
      before = last;
      last = face;
    }
    out.push(line);
  }
  return out;
}

export const scrambleMoves = (rng: Rng = Math.random, lines?: number): Move[] => scrambleLines(rng, lines).flat();

/** A small seeded generator for tests and reproducible scrambles. */
export function seeded(seed: number): Rng {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 0x100000000;
  };
}
