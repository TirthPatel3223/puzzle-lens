/**
 * The Curvy Copter Plus (scanner/curvy/layout.py), from shared/curvy/layout.json (exported from the 3D engine and the
 * solver's pose table). A state is one pose per piece (68 numbers, indices into the 696 poses), exactly the solver's
 * state. An observation is one value per position (696): a colour 0-5 or EMPTY (6).
 */
import { ColourLayout, colourAction, layoutClasses, type Mat3, type Vec3 } from '../colours';
import { range } from '../util';

export const N_COLOURS = 6, EMPTY = 6;
export const EDGE = 0, CORNER = 1, PETAL = 2, TRIANGLE = 3;

const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const matT = (m: Mat3): Mat3 => [0, 1, 2].map((i) => [m[0][i], m[1][i], m[2][i]]);
const matMul = (a: Mat3, b: Mat3): Mat3 => [0, 1, 2].map((i) => [0, 1, 2].map((j) => a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]));
export const mulV = (m: Mat3, v: readonly number[]): Vec3 => [dot(m[0], v), dot(m[1], v), dot(m[2], v)];

export class CurvyLayout {
  readonly colourNames: string[];
  readonly kindNames: string[];
  readonly nPieces: number;
  readonly pieceKind: number[];
  readonly pieceColours: number[][];
  readonly homePoses: number[];
  readonly nPoses: number;
  readonly poseKind: number[];
  readonly posePlacement: number[];
  readonly poseTwist: number[];
  readonly poseRotation: Mat3[];
  /** The position of each sticker of a pose (-1 past the kind's stickers), 3 per pose. */
  readonly posePositions: number[][];
  readonly nPlacements: number;
  readonly placementPoses: number[][];
  readonly conflicts: number[][];
  readonly nPositions: number;
  readonly centre: Vec3[];
  readonly normal: Vec3[];
  readonly polygons: number[][][];
  readonly onCube: boolean[];
  readonly solved: number[];
  readonly faceNames: string[];
  readonly faceRows: Mat3[];
  readonly faceKeypoints: Vec3[][];
  readonly faceMinCos: number;
  readonly homePlacements: Set<number>;
  readonly twistedTriangles: Map<number, number>;
  readonly twistStep: number[];
  readonly homeTwist: number;
  readonly colourNormals: Vec3[];
  readonly colourActions: number[][];
  readonly colourLayouts: ColourLayout[];

  constructor(raw: any) {
    this.colourNames = raw.colours.map((c: any) => c.name);
    this.kindNames = raw.kinds.map((k: any) => k.name);
    const pieces = raw.pieces;
    this.nPieces = pieces.length;
    this.pieceKind = pieces.map((p: any) => p.kind);
    this.pieceColours = pieces.map((p: any) => p.colours);
    this.homePoses = pieces.map((p: any) => p.homePose);
    const poses = raw.poses;
    this.nPoses = poses.length;
    this.poseKind = poses.map((p: any) => p.kind);
    this.posePlacement = poses.map((p: any) => p.placement);
    this.poseTwist = poses.map((p: any) => p.twist);
    this.poseRotation = poses.map((p: any) => {
      const f: number[] = p.rotation.flat();
      return [0, 1, 2].map((r) => f.slice(r * 3, r * 3 + 3).map((x) => x / raw.denominator));
    });
    this.posePositions = poses.map((p: any) => [...p.positions, -1, -1, -1].slice(0, 3));
    this.nPlacements = raw.placements.length;
    this.placementPoses = raw.placements.map((p: any) => p.poses);
    this.conflicts = raw.placements.map((p: any) => p.conflicts);
    this.nPositions = raw.positions.length;
    this.centre = raw.positions.map((p: any) => p.centre);
    this.normal = raw.positions.map((p: any) => p.normal);
    this.polygons = raw.positions.map((p: any) => p.polygon);
    this.onCube = raw.positions.map((p: any) => p.onCube);
    this.solved = raw.solved;
    this.faceNames = raw.faces.map((f: any) => f.face);
    this.faceRows = raw.faces.map((f: any) => [f.right, f.up, f.normal]);
    this.faceKeypoints = raw.faces.map((f: any) => f.keypoints);
    this.faceMinCos = Number(raw.faceMinCos);
    this.homePlacements = new Set(this.homePoses.map((x) => this.posePlacement[x]));

    // Small triangles twisted in a small triangle's home slot -> that slot's home placement.
    const home = new Map<number, number>();
    for (const x of this.homePoses) if (this.poseKind[x] === TRIANGLE) home.set(this.posePositions[x][0], this.posePlacement[x]);
    const hp = [...home.keys()].sort((a, b) => a - b);
    this.twistedTriangles = new Map();
    for (let x = 0; x < this.nPoses; x++) {
      if (this.poseKind[x] !== TRIANGLE) continue;
      const p = this.posePositions[x][0];
      if (this.onCube[p]) continue;
      let k = 0, best = Infinity;
      hp.forEach((h, i) => {
        const d = Math.hypot(this.centre[h][0] - this.centre[p][0], this.centre[h][1] - this.centre[p][1], this.centre[h][2] - this.centre[p][2]);
        if (d < best) [best, k] = [d, i];
      });
      if (best < 0.15 && dot(this.normal[p], this.normal[hp[k]]) > Math.cos((35 * Math.PI) / 180)) this.twistedTriangles.set(x, home.get(hp[k])!);
    }
    this.twistStep = new Array(this.nPoses).fill(0);
    for (let x = 0; x < this.nPoses; x++) if (this.poseKind[x] === CORNER) this.twistStep[x] = this.poseTwist[x];
    const axis = [1, 1, 5].map((v) => v / Math.sqrt(27));
    for (const [x, pl] of this.twistedTriangles) {
      const hx = this.homePoses.find((h) => this.posePlacement[h] === pl)!;
      const r = matMul(this.poseRotation[x], matT(this.poseRotation[hx]));
      const a = mulV(this.poseRotation[hx], axis);
      const ang = (Math.atan2(dot(a, [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]]), r[0][0] + r[1][1] + r[2][2] - 1) * 180) / Math.PI;
      this.twistStep[x] = ((Math.round(ang / 120) % 3) + 3) % 3;
    }
    this.homeTwist = this.homePoses.reduce((s, x) => s + this.twistStep[x], 0) % 3;

    this.colourNormals = range(N_COLOURS).map((c) => {
      const s = [0, 0, 0];
      let n = 0;
      this.solved.forEach((v, p) => { if (v === c && this.onCube[p]) { for (let i = 0; i < 3; i++) s[i] += this.normal[p][i]; n++; } });
      const len = Math.hypot(s[0] / n, s[1] / n, s[2] / n);
      return s.map((x) => Math.round(x / n / len)) as Vec3;
    });
    const rotations: Mat3[] = [];
    for (const perm of [[0, 1, 2], [1, 2, 0], [2, 0, 1], [1, 0, 2], [0, 2, 1], [2, 1, 0]])
      for (let s = 0; s < 8; s++) {
        const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        perm.forEach((c, r) => (m[r][c] = (s >> (2 - r)) & 1 ? -1 : 1));
        const det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if (det > 0) rotations.push(m);
      }
    this.colourActions = rotations.map((g) => colourAction(g, this.colourNormals));
    this.colourLayouts = layoutClasses(this.colourActions, this.colourNormals);
  }

  observe(poses: readonly number[]): number[] {
    const out = new Array(this.nPositions).fill(EMPTY);
    poses.forEach((x, i) => this.posePositions[x].forEach((p, k) => { if (p >= 0) out[p] = this.pieceColours[i][k]; }));
    return out;
  }

  /** What is physically wrong with a state (wrong kinds, two pieces in one place, overlapping pieces). */
  checkState(poses: readonly number[]): string[] {
    if (poses.length !== this.nPieces) return [`a state is ${this.nPieces} poses`];
    if (poses.some((x) => !Number.isInteger(x) || x < 0 || x >= this.nPoses)) return ['a pose is out of range'];
    const out: string[] = [];
    const bad = poses.filter((x, i) => this.poseKind[x] !== this.pieceKind[i]).length;
    if (bad) out.push(`${bad} pieces are in poses of another kind of piece`);
    const pl = poses.map((x) => this.posePlacement[x]);
    const occupied = new Set(pl);
    if (occupied.size !== pl.length) out.push('two pieces are in the same place');
    if ([...occupied].some((p) => this.conflicts[p].some((c) => occupied.has(c)))) out.push('two pieces overlap');
    return out;
  }

  isCubeShape(poses: readonly number[]): boolean {
    return poses.every((x) => this.homePlacements.has(this.posePlacement[x]));
  }

  piecesOutOfShape(poses: readonly number[]): number {
    return poses.filter((x) => !this.homePlacements.has(this.posePlacement[x])).length;
  }

  pieceName(piece: number): string {
    const kind = this.kindNames[this.pieceKind[piece]];
    const cols = this.pieceColours[piece].map((c) => this.colourNames[c]).join('-');
    return kind === 'edge' || kind === 'corner' ? `the ${cols} ${kind}` : `a ${cols} ${kind === 'triangle' ? 'small triangle' : kind}`;
  }

  /** Cube-shaped but for small triangles twisted in their own slots. */
  isNearCube(poses: readonly number[]): boolean {
    return poses.every((x) => this.homePlacements.has(this.posePlacement[x]) || this.twistedTriangles.has(x));
  }

  twistsAddUp(poses: readonly number[]): boolean {
    return poses.reduce((s, x) => s + this.twistStep[x], 0) % 3 === this.homeTwist;
  }
}

let cached: Promise<CurvyLayout> | null = null;
/** The layout JSON is large (0.9 MB), so it is a separate chunk, fetched when the Curvy Copter Plus is first used. */
export const loadLayout = () => (cached ??= import('../../../../shared/curvy/layout.json').then((m) => new CurvyLayout(m.default)));
