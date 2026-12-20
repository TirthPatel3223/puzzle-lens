/**
 * From what the Curvy Copter Plus shows to the most likely physical state of its 68 pieces (scanner/curvy/decode.py).
 * A jumble moves pieces into places of other shapes, so the best state is a 0/1 linear program (HiGHS, compiled to
 * WebAssembly): every piece in one of its kind's poses, no two pieces in one placement or in overlapping ones; edges
 * stay in their slots, petals and small triangles are placed by colour. Cube-shaped (and near-cube) states are legal
 * exactly when the corners' twists plus the twisted triangles' turns add up mod 3; if not, the cheapest single piece
 * turned in place is taken, or the scan is flagged. Jumbled states are checked by the solver's shape walk (server).
 */
import highsLoader, { type Highs } from 'highs';
import { CORNER, type CurvyLayout, EDGE, EMPTY, N_COLOURS, PETAL, TRIANGLE, loadLayout, mulV } from './layout';
import { range } from '../util';

const SURE = 1 - 1e-9;
export const MAX_REPAIR_NATS = 8.0;
const TIME_LIMIT = 20;
const EDGE_AXIS = [0, 1 / Math.SQRT2, 1 / Math.SQRT2];
const K = N_COLOURS + 1;

export interface Problem { code: string; message: string; positions: number[] }
export interface Correction { position: number; read: number; decoded: number; probability: number }

export interface CurvyDecode {
  poses: number[] | null;
  observation: number[] | null;
  legal: boolean;
  problems: Problem[];
  corrections: Correction[];
  confidence: number[];
  loglik: number;
  repairs: string[];
  cubeShape: boolean;
  /** How legality was established: "twists" (cube shape), "shape walk" (the solver), or "" (not yet). */
  checked: string;
}

export const decodeJson = (d: CurvyDecode) => ({
  ...d,
  corrections: d.corrections.map((c) => ({ ...c, probability: Math.round(c.probability * 1e6) / 1e6 })),
  confidence: d.confidence.map((x) => Math.round(x * 1e4) / 1e4),
  loglik: Number.isFinite(d.loglik) ? Math.round(d.loglik * 1e3) / 1e3 : null,
});

let highsPromise: Promise<Highs> | null = null;
let highsLocate: ((file: string) => string) | undefined;
/** Where the page serves highs.wasm (set by the browser backend; Node finds it by itself). */
export function setHighsLocator(locate: (file: string) => string): void {
  highsLocate = locate;
}
const getHighs = () => (highsPromise ??= highsLoader(highsLocate ? { locateFile: highsLocate } : undefined));
/** Start loading the solver (its WebAssembly takes a moment to compile), so the first decode does not wait for it. */
export const warmSolver = (): Promise<unknown> => getHighs();

/** The integer program's variables and constraints (they do not depend on the evidence). */
export class Program {
  readonly edges: number[];
  readonly corners: number[];
  readonly triangles: number[];
  readonly groupPieces: number[][];
  readonly demand: number[];
  readonly varGroup: number[] = [];
  readonly varPose: number[] = [];
  readonly varPos: number[][] = [];
  readonly varCol: number[][] = [];
  readonly nVars: number;
  /** Constraint rows as CSR: first one per group (= demand), then placements and conflicting pairs (<= 1). */
  private readonly starts: Int32Array;
  private readonly indices: Int32Array;
  private readonly nEq: number;
  private readonly nRows: number;

  constructor(readonly lay: CurvyLayout) {
    const kinds = lay.pieceKind;
    this.edges = range(lay.nPieces).filter((i) => kinds[i] === EDGE);
    this.corners = range(lay.nPieces).filter((i) => kinds[i] === CORNER);
    this.triangles = range(lay.nPieces).filter((i) => kinds[i] === TRIANGLE);
    const groupPieces = [...this.edges.map((i) => [i]), ...this.corners.map((i) => [i])];
    const groupKind = [...this.edges.map(() => EDGE), ...this.corners.map(() => CORNER)];
    const groupColour = groupPieces.map(() => -1);
    for (const k of [PETAL, TRIANGLE])
      for (let c = 0; c < N_COLOURS; c++) {
        groupPieces.push(range(lay.nPieces).filter((i) => kinds[i] === k && lay.pieceColours[i][0] === c));
        groupKind.push(k);
        groupColour.push(c);
      }
    this.groupPieces = groupPieces;
    this.demand = groupPieces.map((g) => g.length);
    const slotAxis = new Map(this.edges.map((i) => [i, mulV(lay.poseRotation[lay.homePoses[i]], EDGE_AXIS)]));
    groupPieces.forEach((pieces, g) => {
      const k = groupKind[g];
      let poses = range(lay.nPoses).filter((x) => lay.poseKind[x] === k);
      if (k === EDGE) {
        const a = slotAxis.get(pieces[0])!;
        poses = poses.filter((x) => {
          const v = mulV(lay.poseRotation[x], EDGE_AXIS);
          return v[0] * a[0] + v[1] * a[1] + v[2] * a[2] > 0.999;
        });
      }
      for (const x of poses) {
        this.varGroup.push(g);
        this.varPose.push(x);
        this.varPos.push(lay.posePositions[x]);
        const colours = groupColour[g] < 0 ? lay.pieceColours[pieces[0]] : [groupColour[g]];
        this.varCol.push([0, 1, 2].map((s) => colours[s] ?? 0));
      }
    });
    const nv = (this.nVars = this.varPose.length);
    // Rows: groups (equalities), then each placement, then each conflicting pair of placements.
    const rows: number[][] = groupPieces.map(() => []);
    range(nv).forEach((v) => rows[this.varGroup[v]].push(v));
    this.nEq = rows.length;
    const byPl = new Map<number, number[]>();
    range(nv).forEach((v) => {
      const p = lay.posePlacement[this.varPose[v]];
      if (!byPl.has(p)) byPl.set(p, []);
      byPl.get(p)!.push(v);
    });
    for (let p = 0; p < lay.nPlacements; p++) rows.push(byPl.get(p) ?? []);
    for (let p = 0; p < lay.nPlacements; p++)
      for (const q of lay.conflicts[p]) {
        if (q <= p || !byPl.has(p) || !byPl.has(q)) continue;
        rows.push([...byPl.get(p)!, ...byPl.get(q)!]);
      }
    this.nRows = rows.length;
    this.starts = new Int32Array(rows.length + 1);
    rows.forEach((r, i) => (this.starts[i + 1] = this.starts[i] + r.length));
    this.indices = Int32Array.from(rows.flat());
  }

  scores(logp: Float64Array): Float64Array {
    return Float64Array.from(this.varPos, (ps, v) => ps.reduce((s, p, k) => (p >= 0 ? s + logp[p * K + this.varCol[v][k]] - logp[p * K + EMPTY] : s), 0));
  }

  /** The best packing as chosen variables, or null. */
  async solve(score: Float64Array): Promise<number[] | null> {
    const highs = await getHighs();
    const nv = this.nVars;
    const rowLower = new Float64Array(this.nRows).fill(-highs.infinity);
    const rowUpper = new Float64Array(this.nRows).fill(1);
    for (let g = 0; g < this.nEq; g++) rowLower[g] = rowUpper[g] = this.demand[g];
    const model = highs.createModel({
      numCols: nv, numRows: this.nRows, sense: highs.constants.objectiveSense.maximize, colCost: score,
      colLower: new Float64Array(nv), colUpper: new Float64Array(nv).fill(1), rowLower, rowUpper,
      matrix: { format: 'csr', numRows: this.nRows, numCols: nv, starts: this.starts, indices: this.indices, values: new Float64Array(this.indices.length).fill(1) },
      integrality: new Int32Array(nv).fill(highs.constants.variableType.integer as unknown as number),
    });
    try {
      model.options.set({ output_flag: false, time_limit: TIME_LIMIT });
      model.run();
      const x = model.getSolution().colValue;
      const chosen = range(nv).filter((v) => x[v] > 0.5);
      return chosen.length ? chosen : null;
    } catch {
      return null;
    } finally {
      model.dispose();
    }
  }

  posesOf(chosen: number[]): number[] {
    const poses = new Array(this.lay.nPieces).fill(-1);
    this.groupPieces.forEach((pieces, g) => {
      const vs = chosen.filter((v) => this.varGroup[v] === g).map((v) => this.varPose[v]).sort((a, b) => a - b);
      if (vs.length !== pieces.length) throw new Error('the packing does not fill a group');
      pieces.forEach((p, i) => (poses[p] = vs[i]));
    });
    return poses;
  }
}

const programs = new WeakMap<CurvyLayout, Program>();
export function program(lay: CurvyLayout): Program {
  let p = programs.get(lay);
  if (!p) programs.set(lay, (p = new Program(lay)));
  return p;
}

export function poseScore(lay: CurvyLayout, logp: Float64Array, piece: number, pose: number): number {
  let s = 0;
  lay.posePositions[pose].forEach((p, k) => { if (p >= 0) s += logp[p * K + lay.pieceColours[piece][k]] - logp[p * K + EMPTY]; });
  return s;
}

export function stateLoglik(lay: CurvyLayout, logp: Float64Array, poses: readonly number[]): number {
  let s = 0;
  for (let p = 0; p < lay.nPositions; p++) s += logp[p * K + EMPTY];
  return poses.reduce((a, x, i) => a + poseScore(lay, logp, i, x), s);
}

/** The other poses a piece can take without leaving its place. */
function turnedInPlace(lay: CurvyLayout, piece: number, pose: number): number[] {
  if (lay.pieceKind[piece] === CORNER) return lay.placementPoses[lay.posePlacement[pose]].filter((y) => y !== pose);
  if (lay.pieceKind[piece] === TRIANGLE) {
    const tw = lay.twistedTriangles;
    const slot = tw.get(pose) ?? lay.posePlacement[pose];
    if (!lay.homePlacements.has(slot)) return [];
    const twisted = [...tw].filter(([, pl]) => pl === slot).map(([x]) => x);
    return [...lay.placementPoses[slot], ...twisted].filter((y) => y !== pose);
  }
  return [];
}

function twistRepair(prog: Program, lay: CurvyLayout, logp: Float64Array, poses: number[]): [number[], number, string] | null {
  let best: [number[], number, string] | null = null;
  for (const i of [...prog.corners, ...prog.triangles]) {
    const x = poses[i];
    for (const y of turnedInPlace(lay, i, x)) {
      const p2 = poses.slice();
      p2[i] = y;
      if (!lay.twistsAddUp(p2) || lay.checkState(p2).length) continue;
      const cost = poseScore(lay, logp, i, x) - poseScore(lay, logp, i, y);
      if (!best || cost < best[1]) {
        const kind = lay.pieceKind[i] === CORNER ? 'turned in its place' : lay.twistedTriangles.has(y) ? 'twisted in its place' : 'flat in its place';
        best = [p2, cost, `${lay.pieceName(i)} ${kind}`];
      }
    }
  }
  return best;
}

const positionsChanged = (lay: CurvyLayout, a: number[], b: number[]) => {
  const oa = lay.observe(a), ob = lay.observe(b);
  return range(lay.nPositions).filter((p) => oa[p] !== ob[p]);
};

/** The most likely state under per-position log-probabilities logp (696 × 7): colours 0-5, empty. */
export async function decodeLogp(logp: Float64Array, lay?: CurvyLayout, maxRepair = MAX_REPAIR_NATS): Promise<CurvyDecode> {
  lay ??= await loadLayout();
  const prog = program(lay);
  if (logp.length !== lay.nPositions * K) throw new Error(`need (${lay.nPositions}, ${K}) log-probabilities`);
  const chosen = await prog.solve(prog.scores(logp));
  if (!chosen)
    return { poses: null, observation: null, legal: false, problems: [{ code: 'no-packing', message: 'No arrangement of the pieces fits what the photos show.', positions: [] }], corrections: [], confidence: new Array(lay.nPositions).fill(0), loglik: -Infinity, repairs: [], cubeShape: false, checked: '' };
  let poses = prog.posesOf(chosen);
  const problems: Problem[] = [];
  let repairs: string[] = [];
  const cube = lay.isCubeShape(poses);
  let legal = true, checked = '';
  if (lay.isNearCube(poses)) {
    checked = 'twists';
    if (!lay.twistsAddUp(poses)) {
      const fix = twistRepair(prog, lay, logp, poses);
      if (fix && fix[1] <= maxRepair) {
        poses = fix[0];
        repairs = [fix[2]];
      } else {
        legal = false;
        problems.push({ code: 'twist', message: 'The twists do not add up: one corner, or one small triangle, is turned in its place. ' + (fix ? `The likeliest fix is ${fix[2]}; check the marked stickers.` : ''), positions: fix ? positionsChanged(lay, poses, fix[0]) : [] });
      }
    }
  }
  const obs = lay.observe(poses);
  const conf = obs.map((v, p) => Math.exp(logp[p * K + v]));
  const corrections: Correction[] = [];
  for (let p = 0; p < lay.nPositions; p++) {
    let r = 0;
    for (let k = 1; k < K; k++) if (logp[p * K + k] > logp[p * K + r]) r = k;
    if (r !== obs[p]) corrections.push({ position: p, read: r, decoded: obs[p], probability: conf[p] });
  }
  return { poses, observation: obs, legal, problems, corrections, confidence: conf, loglik: stateLoglik(lay, logp, poses), repairs, cubeShape: cube, checked };
}

export function exactLogp(observation: readonly number[], lay: CurvyLayout): Float64Array {
  const logp = new Float64Array(lay.nPositions * K).fill(Math.log((1 - SURE) / N_COLOURS));
  observation.forEach((v, p) => (logp[p * K + v] = Math.log(SURE)));
  return logp;
}

/** A hand-edited observation (696 values): legal exactly when it is a physical state as given (cube-shaped ones also
 * with the twists adding up; jumbled ones are checked by the solver's shape walk). */
export async function decodeExact(obs: readonly number[], lay?: CurvyLayout): Promise<CurvyDecode> {
  lay ??= await loadLayout();
  if (obs.length !== lay.nPositions || obs.some((v) => v < 0 || v > EMPTY || !Number.isInteger(v)))
    throw new Error(`an observation is ${lay.nPositions} values, colours 0-5 or ${EMPTY} for empty`);
  const d = await decodeLogp(exactLogp(obs, lay), lay, 0);
  const problems: Problem[] = [];
  const names = lay.colourNames;
  for (let c = 0; c < N_COLOURS; c++) {
    const where = range(obs.length).filter((p) => obs[p] === c);
    if (where.length !== 16) problems.push({ code: 'colour-count', message: `There are ${where.length} ${names[c]} stickers; a Curvy Copter Plus has 16 of each colour.`, positions: where.length > 16 ? where : [] });
  }
  if (d.observation && d.observation.some((v, p) => v !== obs[p])) {
    const wrong = range(obs.length).filter((p) => d.observation![p] !== obs[p]);
    problems.push({ code: 'no-piece', message: `${wrong.length} position${wrong.length !== 1 ? 's' : ''} cannot be what is marked: no arrangement of the real pieces shows that (a sticker where nothing can be, a gap where a sticker must be, or colours no piece has together).`, positions: wrong });
  } else if (!d.legal) problems.push(...d.problems);
  return { ...d, legal: !problems.length && d.legal, problems, corrections: [], confidence: new Array(lay.nPositions).fill(1), repairs: [] };
}
