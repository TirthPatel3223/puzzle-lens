/**
 * Notation. A face is named U F R BR BL L D DR DBR B DBL DL and turns clockwise as seen from outside
 * it by a fifth of a revolution: R, with ' for counter-clockwise and 2, 3, 4 for that many fifths (so
 * R3 is R2', R4 is R'). Names are read longest first, so write "B R" for the two faces B and R, not "BR".
 * Face turns are the only moves: there are no whole-puzzle turns and no Pochmann R++ / D++ moves.
 *
 * Brackets group: (R U)3 repeats, (...)' undoes a group, and [X, Y] is the commutator X Y X' Y'.
 */

import { FACE_NAMES, type Move, faceIndex, invertMove } from './geometry';

export const formatMove = (m: Move): string => FACE_NAMES[m.face] + amount(m.k);

const amount = (k: number): string => (k === 1 ? '' : k === -1 ? "'" : k > 0 ? String(k) : `${-k}'`);

export const invertSequence = (moves: readonly Move[]): Move[] => [...moves].reverse().map(invertMove);

const NAME = [...FACE_NAMES].sort((a, b) => b.length - a.length).join('|');
const TOKEN = new RegExp(
  `\\s*(?:(${NAME})([1-5]?)\\s*('?)|([([])|(\\))\\s*('?)\\s*(?:[Xx×]\\s*)?(\\d*)\\s*('?)|(\\])\\s*(\\d*)\\s*('?)|(,))`,
  'iy',
);

/** `moves` repeated `times`, undone if `undo`. */
function power(moves: Move[], times: number, undo: boolean): Move[] {
  const group = undo ? invertSequence(moves) : moves;
  return Array.from({ length: times }, () => group).flat();
}

interface Frame {
  readonly kind: '(' | '[' | '';
  parts: Move[][];
}

/** Parse a sequence. Throws on anything it does not understand. */
export function parseSequence(text: string): Move[] {
  const src = text.replace(/[’′]/g, "'").replace(/[−–]/g, '-').trim();
  const stack: Frame[] = [{ kind: '', parts: [[]] }];
  const top = () => stack[stack.length - 1];
  const push = (moves: Move[]) => top().parts[top().parts.length - 1].push(...moves);
  TOKEN.lastIndex = 0;
  while (TOKEN.lastIndex < src.length) {
    const at = TOKEN.lastIndex;
    const t = TOKEN.exec(src);
    if (!t) throw new Error(`cannot read "${src.slice(at).trim()}": the Megaminx turns faces only (R, R', R2; no R++, D++ or y)`);
    const [, name, suffix, prime, open, close, undoFirst, times, undo, end, endTimes, endUndo, comma] = t;
    if (name !== undefined) {
      const face = faceIndex(name.toUpperCase());
      const n = (suffix ? Number(suffix) : 1) % 5;
      const k = n === 0 ? 0 : n === 3 ? -2 : n === 4 ? -1 : n;
      if (k) push([{ face, k: prime ? -k : k }]);
    } else if (open !== undefined) {
      stack.push({ kind: open as '(' | '[', parts: [[]] });
    } else if (comma !== undefined) {
      if (top().kind !== '[' || top().parts.length > 1) throw new Error('unexpected ","');
      top().parts.push([]);
    } else if (close !== undefined) {
      const frame = stack.pop()!;
      if (frame.kind !== '(') throw new Error('unmatched ")"');
      push(power(frame.parts[0], times ? Number(times) : 1, !!(undoFirst || undo)));
    } else if (end !== undefined) {
      const frame = stack.pop()!;
      if (frame.kind !== '[') throw new Error('unmatched "]"');
      const [x, y] = frame.parts;
      const body = y ? [...x, ...y, ...invertSequence(x), ...invertSequence(y)] : x;
      push(power(body, endTimes ? Number(endTimes) : 1, !!endUndo));
    }
  }
  if (stack.length !== 1) throw new Error('unmatched bracket');
  return stack[0].parts[0];
}
