import { FACE_COLORS } from '../vendor/megaminx/config';
import { FACES, FACE_COUNT, FACE_NAMES, GROUP, adjacent, moveElement } from '../vendor/megaminx/geometry';
import { type Vec3, cross, dot, mat3Vec, normalize, sub } from '../vendor/megaminx/lib/vec';
import { PIECES } from '../vendor/megaminx/pieces';

/**
 * Everything the Python side (and the app) needs to know about the Megaminx, built from the 3D engine
 * (web/src/vendor/megaminx, vendored from Cube_Modeling). Written to shared/megaminx/layout.json by
 * tools/export-shared.gen.ts.
 *
 * **Positions.** The 132 stickers of the solved puzzle, in the engine's order (piece by piece, each piece's
 * stickers in turn), which is also the order of the solver's export (Cube_Modeling tools/export, megaminx-faces):
 * 12 centres, then 30 edges (2 stickers), then 20 corners (3). Nothing ever leaves the dodecahedron's surface,
 * so every sticker of every state is at one of these positions. An observation is one colour per position, a
 * face index 0-11 (the colour of that face's centre in the model's scheme).
 *
 * **Slots.** Piece i's home is slot i; a slot's positions are its home piece's stickers, listed (``pieces[i].positions``)
 * counter-clockwise round the piece as seen from outside. A piece can stand in
 * any slot of its kind, turned any of the ways that keep its stickers' cyclic order (2 for an edge, 3 for a
 * corner): ``ori`` o puts the piece's sticker k at the slot's position (k + o) mod n.
 *
 * **Faces.** A photo is taken straight at one face. Its keypoints are the face's five corners (the
 * dodecahedron's vertices), clockwise as seen from outside; vertex 0 of face f is the image of U's vertex 0
 * under the first rotation of the solid (GROUP order) that takes U to f, so every face's corners are numbered
 * alike. The pentagon looks the same every fifth of a turn, so which way up a photo was held is found later,
 * from its stickers.
 *
 * **Moves.** The 24 face turns by a fifth (U, U', F, ... in the solver's token order), each as where every
 * position's sticker goes: perm[p] = q means the sticker at p moves to q.
 */

export const COLOUR_NAMES = ['white', 'green', 'red', 'blue', 'yellow', 'purple', 'gray', 'cream', 'pink', 'lime', 'orange', 'light blue'] as const;
/** A position takes part in a face's photo when its normal is within this cosine of the face's: the face itself
 * (cos 1) and its five neighbours (cos 0.447), not the six faces beyond (cos -0.447 and -1). */
export const FACE_MIN_COS = 0.3;
const KIND_INDEX = { centre: 0, edge: 1, corner: 2 } as const;

export interface MegaminxLayoutJson {
  readonly colours: { name: string; hex: string }[];
  readonly kinds: string[];
  readonly faces: { name: string; normal: Vec3; vertices: Vec3[]; neighbours: number[] }[];
  readonly positions: { piece: number; sticker: number; face: number; kind: number; centre: Vec3; normal: Vec3; polygon: Vec3[] }[];
  readonly pieces: { kind: number; faces: number[]; positions: number[] }[];
  readonly moves: { name: string; face: number; k: number; perm: number[] }[];
  readonly faceMinCos: number;
  /** Inradius 1: the face planes are n·x = 1. */
  readonly edge: number;
}

const r5 = (v: readonly number[]): Vec3 => v.map((x) => Math.round(x * 1e5) / 1e5 + 0) as unknown as Vec3;

function centroid(poly: readonly Vec3[]): Vec3 {
  // Area centroid of a planar polygon (fan from its first vertex), as Cube_Modeling's export helper does.
  let a = 0;
  let c: Vec3 = [0, 0, 0];
  for (let i = 1; i + 1 < poly.length; i++) {
    const w = Math.hypot(...cross(sub(poly[i], poly[0]), sub(poly[i + 1], poly[0])));
    const m = [0, 1, 2].map((k) => (poly[0][k] + poly[i][k] + poly[i + 1][k]) / 3);
    c = [c[0] + w * m[0], c[1] + w * m[1], c[2] + w * m[2]];
    a += w;
  }
  return [c[0] / a, c[1] / a, c[2] / a];
}

/** The dodecahedron's vertex shared by three mutually adjacent faces (n_a·v = n_b·v = n_c·v = 1). */
function vertexOf(a: number, b: number, c: number): Vec3 {
  const [na, nb, nc] = [FACES[a].n, FACES[b].n, FACES[c].n];
  const bc = cross(nb, nc);
  const det = dot(na, bc);
  const s = cross(nc, na);
  const t = cross(na, nb);
  return [0, 1, 2].map((k) => (bc[k] + s[k] + t[k]) / det) as unknown as Vec3;
}

/** The face's five corners, clockwise seen from outside, starting anywhere. */
function cornersOf(f: number): Vec3[] {
  const n = FACES[f].n;
  const out: Vec3[] = [];
  for (let a = 0; a < FACE_COUNT; a++) {
    for (let b = a + 1; b < FACE_COUNT; b++) {
      if (a === f || b === f || !adjacent(f, a) || !adjacent(f, b) || !adjacent(a, b)) continue;
      out.push(vertexOf(f, a, b));
    }
  }
  if (out.length !== 5) throw new Error(`face ${f} has ${out.length} corners`);
  const ref = normalize(sub(out[0], n));
  const side = cross(n, ref);
  // Clockwise seen from outside (looking along -n): angle measured from ref towards -side.
  const angle = (v: Vec3) => {
    const d = sub(v, n);
    const a = Math.atan2(-dot(d, side), dot(d, ref));
    return a < -1e-9 ? a + 2 * Math.PI : a;
  };
  return out.sort((p, q) => angle(p) - angle(q));
}

const near = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-6;

export function buildMegaminxLayout(): MegaminxLayoutJson {
  // ----- positions and pieces (the core, which has no sticker, is left out)
  const positions: MegaminxLayoutJson['positions'] = [];
  const pieces: MegaminxLayoutJson['pieces'] = [];
  PIECES.forEach((p, i) => {
    if (p.kind === 'core') return;
    if (i !== pieces.length) throw new Error('the core is not last');
    const kind = KIND_INDEX[p.kind];
    // Stickers in counter-clockwise order round the piece's outward axis (as seen from outside), so that the
    // cyclic order is the same for every piece of a kind and turning a piece in its slot keeps it.
    const axis = normalize(p.stickers.reduce<Vec3>((s, st) => [s[0] + FACES[st.face].n[0], s[1] + FACES[st.face].n[1], s[2] + FACES[st.face].n[2]], [0, 0, 0]));
    const ref = p.stickers.length > 1 ? normalize(sub(FACES[p.stickers[0].face].n, axis)) : axis;
    const side = cross(axis, ref);
    const ang = (f: number) => {
      const d = sub(FACES[f].n, axis);
      const a = Math.atan2(dot(d, side), dot(d, ref));
      return a < -1e-9 ? a + 2 * Math.PI : a;
    };
    const first = positions.length;
    p.stickers.forEach((s, k) => {
      positions.push({ piece: i, sticker: k, face: s.face, kind, centre: r5(centroid(s.polygon)), normal: r5(FACES[s.face].n), polygon: s.polygon.map(r5) });
    });
    const mine = p.stickers.map((_, k) => k).sort((a, b) => ang(p.stickers[a].face) - ang(p.stickers[b].face)).map((k) => first + k);
    pieces.push({ kind, faces: [...p.layers], positions: mine });
  });
  if (positions.length !== 132 || pieces.length !== 62) throw new Error(`${positions.length} positions, ${pieces.length} pieces`);

  // ----- where each position's sticker goes under a group element
  const where = (g: number, p: number): number => {
    const m = GROUP[g];
    const c = mat3Vec(m, positions[p].centre);
    const n = mat3Vec(m, positions[p].normal);
    const q = positions.findIndex((x) => Math.hypot(x.centre[0] - c[0], x.centre[1] - c[1], x.centre[2] - c[2]) < 2e-4 && dot(x.normal, n) > 0.9999);
    if (q < 0) throw new Error('a turned sticker lands on no position');
    return q;
  };

  // ----- the 24 face turns: the pieces in the face's layer turn with it
  const moves: MegaminxLayoutJson['moves'] = [];
  for (let f = 0; f < FACE_COUNT; f++) {
    for (const k of [1, -1]) {
      const g = moveElement({ face: f, k });
      const perm = positions.map((_, p) => p);
      for (const piece of pieces) {
        if (!piece.faces.includes(f)) continue;
        for (const p of piece.positions) perm[p] = where(g, p);
      }
      if (new Set(perm).size !== perm.length) throw new Error('a move is not a permutation');
      moves.push({ name: FACE_NAMES[f] + (k === 1 ? '' : "'"), face: f, k, perm });
    }
  }

  // ----- faces: corners numbered alike on every face (by the rotations of the solid)
  const u = cornersOf(0);
  const faces = FACES.map((face, f) => {
    const g = GROUP.findIndex((m) => near(mat3Vec(m, FACES[0].n), face.n));
    const v0 = mat3Vec(GROUP[g], u[0]);
    const cs = cornersOf(f);
    const start = cs.findIndex((c) => near(c, v0));
    if (start < 0) throw new Error(`face ${f}: U's corner 0 does not land on a corner`);
    const vertices = [0, 1, 2, 3, 4].map((t) => r5(cs[(start + t) % 5]));
    const neighbours = FACES.map((_, h) => h).filter((h) => adjacent(f, h));
    return { name: face.name, normal: r5(face.n), vertices, neighbours };
  });

  return {
    colours: COLOUR_NAMES.map((name, i) => ({ name, hex: FACE_COLORS[i] })),
    kinds: ['centre', 'edge', 'corner'],
    faces,
    positions,
    pieces,
    moves,
    faceMinCos: FACE_MIN_COS,
    edge: Math.hypot(...sub(u[0], u[1])),
  };
}
