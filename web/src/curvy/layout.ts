import header from '../../../shared/curvy/facts_header.json';
import { COLORS, OVERLAP_TOL } from '../vendor/curvy/config';
import { type CubeFace, EDGES, FACES, FACE_NORMAL, pieceValue } from '../vendor/curvy/geometry';
import { CUBE_ROTATIONS, buildModel } from '../vendor/curvy/pieces';
import { defaultCsgOptions, loadManifold, stickerOutlines } from '../vendor/curvy/render/csg';
import { sampleShape } from '../vendor/curvy/samples';
import { type Mat3, type Vec3, add, cross, dot, mat3Transpose, mat3Vec, scale, sub } from '../vendor/puzzle/vec';

/**
 * Everything the Python side (and the app at run time) needs to know about the Curvy Copter Plus, built from
 * the 3D engine and the solver's pose table (shared/curvy/facts_header.json, copied from the curvy-facts/2
 * export the solver's legality oracle reads). Written to shared/curvy/layout.json by
 * tools/export-shared.gen.ts; web/src/curvy/model.ts reads it back.
 *
 * **Poses.** The solver's state is one *pose* per piece: a piece kind (edge, corner, petal, triangle) at an
 * exact orientation. There are 696, found by play; their rotation matrices are exact multiples of 1/729.
 * A *placement* is the space a pose fills (a twisted corner is another pose in the same placement).
 *
 * **Positions.** Every sticker of every pose lies in one of 696 **positions** (a centre, an outward normal
 * and the sticker's outline). 96 are on the cube's surface (the solved puzzle's stickers); the other 600
 * are where a jumble leaves a sticker, all tilted 22-48° from the nearest face. A flipped edge puts its
 * other sticker exactly where the first was, so its 2 x 72 sticker frames are 72 positions. An
 * observation is one value per position: colour 0-5 or EMPTY (6).
 *
 * **Conflicts.** Two placements conflict when their pieces would overlap (deeper than CONFLICT_TOL): no
 * state fills both. The decoder packs the pieces into non-conflicting placements.
 *
 * **Faces.** Six face-on photos, one per cube face. A face's frame has x right, y up as seen from outside;
 * its four keypoints are the midpoints of its four edges (top, right, bottom, left). An edge piece only
 * ever spins about its own axis, so those points never move, whatever shape the puzzle is in. The square
 * they make is the same every quarter turn, so a photo's way up is found later, from its stickers.
 *
 * Colours are the cube faces in the order U D F B R L: white, yellow, green, blue, red, orange (the
 * solver's order too).
 */

export const EMPTY = 6;
export const COLOUR_NAMES = ['white', 'yellow', 'green', 'blue', 'red', 'orange'] as const;
/** A position takes part in a face's photo when its normal is within this angle's cosine of the face's. */
export const FACE_MIN_COS = 0.6;
/** Two placements conflict when one pokes deeper than this into the other (units: half the edge). */
export const CONFLICT_TOL = 3 * OVERLAP_TOL;
const MERGE_CENTRE = 0.02;
const OUTLINE_POINTS = 32;

interface HeaderPose {
  kind: number;
  rotation: number[][];
  placement: number;
  twist: number;
}

const H = header as unknown as {
  signature: string;
  denominator: number;
  kinds: { name: string; stickers: CubeFace[]; symmetry: number }[];
  pieces: { id: number; kind: number; kind_name: string; slot: string; home_pose: number; home_placement: number }[];
  poses: HeaderPose[];
  placements: { kind: number; rotation: number[][] }[];
};

const mat = (rows: number[][]): Mat3 => rows.flat().map((v) => v / H.denominator) as unknown as Mat3;

/** A closed outline resampled to n points evenly spaced along it. */
function resample(loop: readonly Vec3[], n: number): Vec3[] {
  const seg = loop.map((p, i) => Math.hypot(...sub(loop[(i + 1) % loop.length], p)));
  const total = seg.reduce((a, b) => a + b, 0);
  const out: Vec3[] = [];
  let i = 0;
  let acc = 0;
  for (let k = 0; k < n; k++) {
    const t = (k * total) / n;
    while (acc + seg[i] < t) acc += seg[i++];
    const f = seg[i] ? (t - acc) / seg[i] : 0;
    out.push(add(loop[i], scale(sub(loop[(i + 1) % loop.length], loop[i]), f)));
  }
  return out;
}

const mean = (pts: readonly Vec3[]): Vec3 => scale(pts.reduce((a, p) => add(a, p), [0, 0, 0] as Vec3), 1 / pts.length);
const close = (a: Vec3, b: Vec3, tol: number) => Math.abs(a[0] - b[0]) < tol && Math.abs(a[1] - b[1]) < tol && Math.abs(a[2] - b[2]) < tol;
const round = (x: number) => Math.round(x * 1e6) / 1e6 + 0;
const vec = (v: Vec3): Vec3 => [round(v[0]), round(v[1]), round(v[2])];

export interface FaceView {
  readonly face: CubeFace;
  readonly normal: Vec3;
  readonly right: Vec3;
  readonly up: Vec3;
  /** Model points of the face's edge midpoints: top, right, bottom, left (as the face is seen from outside). */
  readonly keypoints: readonly Vec3[];
}

/** Each face's frame: the cube rotation that takes F (right +x, up +y) to it, chosen once. */
export function faceViews(): FaceView[] {
  const ups: Record<CubeFace, Vec3> = { U: [0, 0, -1], D: [0, 0, 1], F: [0, 1, 0], B: [0, 1, 0], R: [0, 1, 0], L: [0, 1, 0] };
  return FACES.map((face) => {
    const normal = FACE_NORMAL[face];
    const up = ups[face];
    const right = cross(up, normal);
    const keypoints = [add(normal, up), add(normal, right), sub(normal, up), sub(normal, right)];
    return { face, normal, right, up, keypoints };
  });
}

export async function buildCurvyLayout() {
  const model = buildModel('plus');
  if (model.shapes.map((s) => s.kind).join() !== H.kinds.map((k) => k.name).join()) throw new Error('the engine and the facts disagree on the piece kinds');
  model.pieces.forEach((p, i) => {
    const hp = H.pieces[i];
    if (p.kind !== hp.kind_name || p.slot !== hp.slot) throw new Error(`piece ${i}: engine ${p.kind} ${p.slot}, facts ${hp.kind_name} ${hp.slot}`);
    const R = mat(H.poses[hp.home_pose].rotation);
    if (R.some((v, k) => Math.abs(v - p.home[k]) > 1e-9)) throw new Error(`piece ${i}: its home pose is not where the engine puts it`);
  });

  // Sticker outlines of each kind, in the kind's own frame.
  const wasm = await loadManifold();
  const opts = { ...defaultCsgOptions(), fillet: null };
  const outlines = model.shapes.map((shape, k) =>
    stickerOutlines(wasm, shape, opts).map((s, j) => {
      if (s.face !== H.kinds[k].stickers[j]) throw new Error(`kind ${k}: sticker order differs from the facts`);
      if (s.loops.length !== 1) throw new Error(`kind ${k} sticker ${s.face}: ${s.loops.length} outlines`);
      return { face: s.face, loop: resample(s.loops[0], OUTLINE_POINTS) };
    }),
  );

  // Positions: every sticker frame of every pose, frames in the same place merged.
  type Raw = { centre: Vec3; normal: Vec3; polygon: Vec3[]; kind: number; home: { piece: number; sticker: number } | null };
  const raw: Raw[] = [];
  const homeOfPose = new Map(H.pieces.map((p) => [p.home_pose, p.id]));
  const poseRaw: number[][] = H.poses.map((p, x) => {
    const R = mat(p.rotation);
    return outlines[p.kind].map((s, j) => {
      const polygon = s.loop.map((q) => mat3Vec(R, q));
      const centre = mean(polygon);
      const normal = mat3Vec(R, FACE_NORMAL[s.face]);
      const piece = homeOfPose.get(x);
      const home = piece !== undefined ? { piece, sticker: j } : null;
      let r = raw.findIndex((q) => close(q.normal, normal, 1e-6) && close(q.centre, centre, MERGE_CENTRE));
      if (r < 0) {
        raw.push({ centre, normal, polygon, kind: p.kind, home });
        r = raw.length - 1;
      } else {
        if (raw[r].kind !== p.kind) throw new Error(`a position is shared by two kinds of piece`);
        if (home) raw[r].home = home;
      }
      return r;
    });
  });
  const key = (r: Raw) => [...r.normal, ...r.centre].map((v) => v.toFixed(4)).join(',');
  const order = raw.map((_, i) => i).sort((a, b) => {
    const ha = raw[a].home;
    const hb = raw[b].home;
    if (ha && hb) return ha.piece - hb.piece || ha.sticker - hb.sticker;
    if (ha || hb) return ha ? -1 : 1;
    const ka = key(raw[a]);
    const kb = key(raw[b]);
    return ka < kb ? -1 : ka > kb ? 1 : 0;
  });
  const index = new Map(order.map((r, i) => [r, i]));
  const positions = order.map((r) => {
    const q = raw[r];
    const onCube = Math.max(...q.normal.map(Math.abs)) > 1 - 1e-6 && Math.abs(dot(q.centre, q.normal)) > 1 - 1e-3;
    return { ...q, onCube };
  });

  // Every cube rotation must carry positions onto positions (so all faces show the same ones in their frames).
  for (const g of CUBE_ROTATIONS) {
    for (const p of positions) {
      const c = mat3Vec(g, p.centre);
      const n = mat3Vec(g, p.normal);
      if (!positions.some((q) => close(q.normal, n, 1e-6) && close(q.centre, c, MERGE_CENTRE))) throw new Error('the positions are not symmetric under the cube rotations');
    }
  }

  // Placement conflicts, from each kind's surface samples.
  const shapes = model.shapes.map((s) => ({ cons: s.constraints, samples: sampleShape(s.constraints, 0.04) }));
  const placements = H.placements.map((p) => {
    const R = mat(p.rotation);
    const s = shapes[p.kind].samples;
    const pts: number[] = [];
    for (let k = 0; k < s.count; k++) pts.push(...mat3Vec(R, [s.pts[3 * k], s.pts[3 * k + 1], s.pts[3 * k + 2]]));
    return { kind: p.kind, R, Rt: mat3Transpose(R), pts, centre: mat3Vec(R, s.center), radius: s.radius };
  });
  const pokesInto = (a: (typeof placements)[number], b: (typeof placements)[number]) => {
    const cons = shapes[b.kind].cons;
    const m = b.Rt;
    for (let k = 0; k < a.pts.length; k += 3) {
      const x = a.pts[k];
      const y = a.pts[k + 1];
      const z = a.pts[k + 2];
      if (pieceValue(cons, m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z) < -CONFLICT_TOL) return true;
    }
    return false;
  };
  const conflicts: number[][] = placements.map(() => []);
  for (let a = 0; a < placements.length; a++) {
    for (let b = a + 1; b < placements.length; b++) {
      const A = placements[a];
      const B = placements[b];
      if (Math.hypot(...sub(A.centre, B.centre)) > A.radius + B.radius) continue;
      if (pokesInto(A, B) || pokesInto(B, A)) {
        conflicts[a].push(b);
        conflicts[b].push(a);
      }
    }
  }
  // Every piece's home placement must be compatible with every other's.
  const homes = H.pieces.map((p) => p.home_placement);
  for (const a of homes) for (const b of homes) if (conflicts[a].includes(b)) throw new Error(`home placements ${a} and ${b} conflict`);

  const posesOfPlacement: number[][] = H.placements.map(() => []);
  H.poses.forEach((p, x) => posesOfPlacement[p.placement].push(x));
  const views = faceViews();
  const colourOf = (f: CubeFace) => FACES.indexOf(f);
  const solved = new Array(positions.length).fill(EMPTY);
  model.pieces.forEach((p, i) => poseRaw[H.pieces[i].home_pose].forEach((r, j) => (solved[index.get(r)!] = colourOf(p.stickers[j].color))));

  return {
    version: 1,
    puzzle: 'curvy-copter-plus',
    factsSignature: H.signature,
    empty: EMPTY,
    colours: FACES.map((f, i) => ({ name: COLOUR_NAMES[i], hex: COLORS[f], face: f })),
    kinds: H.kinds.map((k) => ({ name: k.name, stickers: k.stickers, symmetry: k.symmetry })),
    edges: [...EDGES],
    pieces: model.pieces.map((p, i) => ({ id: i, kind: H.pieces[i].kind, slot: p.slot, colours: p.stickers.map((s) => colourOf(s.color)), homePose: H.pieces[i].home_pose })),
    poses: H.poses.map((p, x) => ({ kind: p.kind, placement: p.placement, twist: p.twist, rotation: p.rotation.flat(), positions: poseRaw[x].map((r) => index.get(r)!) })),
    denominator: H.denominator,
    placements: H.placements.map((p, i) => ({ kind: p.kind, poses: posesOfPlacement[i], conflicts: conflicts[i] })),
    positions: positions.map((p) => ({ centre: vec(p.centre), normal: vec(p.normal), polygon: p.polygon.map(vec), kind: p.kind, onCube: p.onCube, home: p.home })),
    solved,
    faces: views.map((v) => ({ face: v.face, normal: vec(v.normal), right: vec(v.right), up: vec(v.up), keypoints: v.keypoints.map(vec) })),
    faceMinCos: FACE_MIN_COS,
  };
}

export type CurvyLayoutJson = Awaited<ReturnType<typeof buildCurvyLayout>>;
