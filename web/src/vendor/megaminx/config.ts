/**
 * Constants of the Megaminx. Change them here only. docs/megaminx.md says where each number comes from.
 *
 * Model units: the dodecahedron's inscribed sphere has radius 1, so a face plane is n·x = 1.
 */

export const PUZZLE_INFO = {
  name: 'Megaminx',
  sizeMm: 'about 62',
} as const;

/** Edge length of the dodecahedron in model units (inradius 1 → edge 0.8982). */
export const EDGE = 0.8981;
/** Millimetres per model unit: one inradius is about 31 mm on a speedcube Megaminx. */
export const MM = 1 / 31;
/** Model units to scene units (the camera frames a puzzle about 2.2 wide). */
export const SCENE_SCALE = 1.2;

/**
 * Depth of every cut: the plane n_f·x = CUT is parallel to face f, with 1 the face itself. The layer
 * of face f is what lies beyond it. It fixes how large the centre pentagon is next to the edge and
 * corner stickers (the centre's inradius is (CUT·√5 - 1)/(√5 - 1) = 0.40 of the face's).
 *
 * Fitted to photos of three real stickered Megaminxes (tools/megaminx/fit.py: the sticker outlines under
 * a fitted homography against the face's colour mask, for every depth 0.62-0.72). Dice peaks at 0.67 on a
 * flat Rubik's-style Megaminx (0.890) and on a ridged one (0.936), and at 0.69-0.70 on a third, held-out
 * one that is oblique and partly covered by a thumb (0.861). 0.68 is the pooled value, and the only one
 * that gives all three at least 0.85 (0.884, 0.923, 0.851); the curve is flat to about +/-0.01 around it.
 * The topology (62 pieces + core, no other cell) holds for 0.60-0.83. docs/megaminx.md has the curves.
 */
export const CUT = 0.68;

/**
 * Colours of the standard 12-colour scheme, by face index (see geometry.ts FACES). Opposite pairs: white
 * and gray, green and lime, red and orange, blue and light blue, yellow and pale yellow, purple and
 * pink. Around white, clockwise seen from outside: red, green, purple, yellow, blue.
 */
export const FACE_COLORS: readonly string[] = [
  '#f4f4f1', // U   white
  '#10a64e', // F   green
  '#d51c2f', // R   red
  '#1c5fd0', // BR  blue
  '#ffd21f', // BL  yellow
  '#7b3fb8', // L   purple
  '#8d9096', // D   gray
  '#fff3a0', // DR  pale yellow
  '#ec6fb0', // DBR pink
  '#9be34a', // B   lime
  '#ff7417', // DBL orange
  '#5cc8f0', // DL  light blue
];

export const LOOK = {
  bodyColor: '#131315',
  /** Space between neighbouring pieces. */
  gapMm: 0.3,
  /** Rounding of the plastic along the cuts: on the outer faces, and on the cut faces inside. */
  bevelOuterMm: 0.7,
  bevelInnerMm: 0.12,
  /** Black from a cut line to the sticker. */
  stickerMarginMm: 1.2,
  /** How far in from the dodecahedron's own edges the flat of a face stops (the edges are rounded). */
  edgeRoundMm: 1,
  stickerRadiusMm: 1.5,
  /** Corner stickers are small rhombi and take a tighter corner. */
  cornerRadiusMm: 1,
  stickerLiftMm: 0.06,
} as const;

export const TIMING = {
  turnMs: 320,
  /** Scramble: 7 lines of 10 random face turns (on the plateau by 6, tools/megaminx/mixing.gen.ts), and how fast each plays. */
  scrambleLines: 7,
  scrambleMoveMs: 45,
} as const;
