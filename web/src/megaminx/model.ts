import { FACE_COLORS } from '../vendor/megaminx/config';
import { GROUP } from '../vendor/megaminx/geometry';
import { type Vec3, dot, mat3Vec } from '../vendor/megaminx/lib/vec';
import { PIECES } from '../vendor/megaminx/pieces';
import type { MegaminxState } from '../vendor/megaminx/state';
import { FACE_MIN_COS, buildMegaminxLayout } from './layout';

/**
 * The Megaminx as the scanner sees it (see layout.ts): what each of the 132 positions shows in a state, and the
 * twelve photo views.
 */

export const LAYOUT = buildMegaminxLayout();
export const COLOUR_HEX: readonly string[] = FACE_COLORS;
export { FACE_MIN_COS };
/** White's colour index (U). */
export const WHITE = 0;

export interface FaceView {
  readonly face: number;
  readonly name: string;
  readonly normal: Vec3;
  /** The five corners, clockwise from outside, numbered alike on every face. */
  readonly vertices: readonly Vec3[];
}

export const FACE_VIEWS: readonly FaceView[] = LAYOUT.faces.map((f, face) => ({ face, name: f.name, normal: f.normal, vertices: f.vertices }));

/** POSITION_OF[piece][g * k + s]: the position sticker s (engine order) of piece ``piece`` is at when the piece is turned by group element g. */
const POSITION_OF: Int16Array[] = (() => {
  const P = LAYOUT.positions;
  const find = (c: Vec3, n: Vec3) => P.findIndex((x) => Math.hypot(x.centre[0] - c[0], x.centre[1] - c[1], x.centre[2] - c[2]) < 2e-4 && dot(x.normal, n) > 0.9999);
  return LAYOUT.pieces.map((piece, i) => {
    const mine = P.map((p, idx) => ({ p, idx })).filter(({ p }) => p.piece === i).sort((a, b) => a.p.sticker - b.p.sticker);
    const out = new Int16Array(GROUP.length * mine.length);
    GROUP.forEach((m, g) => {
      mine.forEach(({ p }, s) => {
        const q = find(mat3Vec(m, p.centre), mat3Vec(m, p.normal));
        if (q < 0) throw new Error(`piece ${i} turned by ${g} leaves the surface`);
        out[g * mine.length + s] = q;
      });
    });
    void piece;
    return out;
  });
})();

/** The position sticker ``k`` (engine order) of piece ``piece`` is at when the piece has pose ``g``. */
export const stickerAt = (piece: number, g: number, k: number): number => POSITION_OF[piece][g * PIECES[piece].stickers.length + k];

/** The colour (face index) every position shows in ``state`` (an engine state, or the pose of every piece). */
export function observe(state: MegaminxState | readonly number[]): number[] {
  const out = new Array<number>(LAYOUT.positions.length).fill(-1);
  LAYOUT.pieces.forEach((_, i) => {
    const g = Array.isArray(state) ? (state as readonly number[])[i] : (state as MegaminxState).poseIndex(i);
    const st = PIECES[i].stickers;
    st.forEach((s, k) => {
      out[POSITION_OF[i][g * st.length + k]] = s.face;
    });
  });
  if (out.some((x) => x < 0)) throw new Error('a position shows nothing');
  return out;
}

/** The positions whose normal faces the photo of the face with normal ``n``. */
export const facing = (n: Vec3): number[] => LAYOUT.positions.flatMap((p, i) => (dot(p.normal, n) >= FACE_MIN_COS ? [i] : []));

/** PLACE[piece]: "slot:ori" -> the group element that puts the piece in that slot turned that way (see layout.ts). */
const PLACE: Map<string, number>[] = LAYOUT.pieces.map((piece, i) => {
  const out = new Map<string, number>();
  const n = piece.positions.length;
  const stickerOf = piece.positions.map((p) => LAYOUT.positions[p].sticker);
  GROUP.forEach((_, g) => {
    const to = stickerOf.map((s) => POSITION_OF[i][g * n + s]);
    const slot = LAYOUT.positions[to[0]].piece;
    const target = LAYOUT.pieces[slot].positions;
    const ori = target.indexOf(to[0]);
    if (to.every((q, k) => target[(k + ori) % n] === q) && !out.has(`${slot}:${ori}`)) out.set(`${slot}:${ori}`, g);
  });
  return out;
});

/** The pose (group element) of piece ``piece`` standing in ``slot`` turned ``ori`` (0..stickers-1). */
export function poseFor(piece: number, slot: number, ori: number): number {
  const g = PLACE[piece].get(`${slot}:${ori}`);
  if (g === undefined) throw new Error(`piece ${piece} cannot stand in slot ${slot} turned ${ori}`);
  return g;
}
