/**
 * Each puzzle's in-browser endpoints, answering exactly what the Python server's do (scanner/<puzzle>/__init__.py):
 * a live webcam check, a scan of six photos, a decode of a hand-edited state, and the puzzle's own extras. Solving is
 * not here: the solver still runs on the server.
 */
import { type ColourLayout, pageJson, representative } from './colours';
import type { P2, Picture } from './cv';
import { decodeJson as curvyJson, decodeExact as curvyExact, type CurvyDecode } from './curvy/decode';
import { loadLayout as curvyLayout } from './curvy/layout';
import { CurvyVision, DOUBT_NATS as CURVY_DOUBT, pictureOrder as curvyOrder } from './curvy/vision';
import { decodeExact as malteseExact, decodeJson as malteseJson } from './maltese/decode';
import { FACE_NAMES, N_CELLS, N_GEARS, STATE_DIM } from './maltese/layout';
import { MalteseVision, margin as arrangementMargin, roll, turnFace } from './maltese/vision';
import { decodeExact as tangramExact, decodeJson as tangramJson } from './tangram/decode';
import { EMPTY, formatMove, loadLayout as tangramLayout, parseWord } from './tangram/layout';
import { TangramVision } from './tangram/vision';
import { UserError, round } from './util';
import { type NetworkLoader, assemble, evidence, rowArgmax, rowMax } from './vision';

export interface Shot { image: Picture; name: string; quad: P2[]; confidence: number }
export interface Page { dataUrl(img: Picture, quality?: number): string; progress(step: string): void }
/** Asks the server's solver whether a jumbled Curvy state is reachable (null when there is no solver to ask). */
export type CurvyCheck = (poses: number[]) => Promise<{ reachable: boolean; twists: boolean } | null>;

export interface PuzzleService {
  /** Load the networks (and anything else the scan needs). */
  load(): Promise<unknown>;
  locate(img: Picture): Promise<{ quad: P2[]; confidence: number }>;
  live(img: Picture, quad: P2[]): Promise<Record<string, unknown>>;
  scan(shots: Shot[], colours: readonly number[] | null, page: Page): Promise<Record<string, unknown>>;
  /** decode and the puzzle's extras (from-array, from-moves, from-poses). */
  post(path: string, body: any): Promise<unknown>;
}

const fractions = (pts: readonly P2[], img: Picture) => pts.map(([x, y]) => [round(x / img.width, 5), round(y / img.height, 5)]);
const rounded = (a: number[]) => a.map((x) => round(x, 4));

function ints(body: any, key: string, n: number, lo: number, hi: number, what = ''): number[] {
  const v = body?.[key];
  if (!Array.isArray(v) || v.length !== n || !v.every((x) => Number.isInteger(x) && x >= lo && x <= hi)) throw new UserError(`${key} must be ${n} whole numbers ${lo}-${hi}${what}`);
  return v;
}

function chosenColours(layouts: ColourLayout[], actions: number[][], paint: readonly number[] | null): ColourLayout | null {
  if (!paint) return null;
  try {
    return representative(layouts, paint, actions);
  } catch (err) {
    throw new UserError(`colours must be a list of the six colours: ${(err as Error).message}`);
  }
}

// ------------------------------------------------------------------------------------------ Maltese Gear Cube

const HOLD_POSITION: Record<string, string> = { B: 'top', D: 'front', R: 'left', L: 'right', U: 'back', F: 'bottom' };
const MALTESE_SURE = 0.9;

export function malteseService(loader: NetworkLoader): PuzzleService {
  const v = new MalteseVision(loader);
  const lay = v.layout;
  return {
    load: () => v.load(),
    locate: (img) => v.locate(img),
    async live(img, quad) {
      const r = await v.read(img, quad, 1);
      const cellP = rowMax(r.cells, 6), gc = rowMax(r.gearColour, 6), gq = rowMax(r.gearQuarter, 4);
      const gearP = gc.map((x, i) => Math.min(x, gq[i]));
      const labels = rowArgmax(r.cells, 6), gcl = rowArgmax(r.gearColour, 6), gql = rowArgmax(r.gearQuarter, 4);
      return {
        unsure: cellP.filter((p) => p < MALTESE_SURE).length + gearP.filter((p) => p < MALTESE_SURE).length,
        minProb: round(Math.min(...cellP, ...gearP), 4),
        cellTurns: [0, 1, 2, 3].map((k) => turnFace(labels, gcl, gql, k, lay)[0]),
      };
    },
    async scan(shots, paint, page) {
      const res = await v.scan(shots.map((s) => s.image), shots.map((s) => s.quad), chosenColours(lay.colourLayouts, lay.colourActions, paint), page.progress);
      const [cellP, gcP, gqP] = v.assemble(res.readings.map((r) => r.coloured(res.colours)), res.turns, res.faces);
      const d = res.decode, a = res.arrangement;
      const held = d.observation ? lay.rotations[lay.groupInv[d.rotation]].apply(d.observation) : null;
      const rot = lay.rotations[d.rotation];
      const heldOf = [0, 1, 2, 3, 4, 5].map((g) => Math.floor(rot.cells[16 * g + 5] / 16));
      const solverFace = [0, 1, 2, 3, 4, 5].map((f) => heldOf.indexOf(f));
      const m = arrangementMargin(a);
      return {
        observation: held, decode: malteseJson(d), turns: res.turns,
        colours: pageJson(res.colours, lay.colourNames),
        alternatives: res.alternatives.map(([c, nats]) => pageJson(c, lay.colourNames, nats)),
        arrangement: { margin: round(m, 2), doubtful: m < 10 },
        reading: {
          cells: rowArgmax(cellP, 6), cellProb: rounded(rowMax(cellP, 6)), gearColour: rowArgmax(gcP, 6), gearColourProb: rounded(rowMax(gcP, 6)),
          gearQuarter: rowArgmax(gqP, 4), gearQuarterProb: rounded(rowMax(gqP, 4)),
        },
        faces: res.faces.map((f, i) => ({
          shot: i, name: shots[i].name, face: FACE_NAMES[f], solvedColour: lay.colourNames[solverFace[f]], holdPosition: HOLD_POSITION[FACE_NAMES[solverFace[f]]],
          quad: fractions(shots[i].quad, shots[i].image), locateConfidence: round(shots[i].confidence, 4), turn: res.turns[i],
          flat: page.dataUrl(v.flatten(shots[i].image, roll(shots[i].quad, res.turns[i]))),
        })),
      };
    },
    async post(path, body) {
      if (path === 'decode') return malteseJson(malteseExact({ cells: ints(body, 'cells', N_CELLS, 0, 5), gearColour: ints(body, 'gearColour', N_GEARS, 0, 5), gearQuarter: ints(body, 'gearQuarter', N_GEARS, 0, 3) }, lay));
      if (path === 'from-array') return malteseJson(malteseExact(lay.fromSolver(ints(body, 'state144', STATE_DIM, 0, 255)), lay));
      throw new UserError(`No such request: ${path}`, 404);
    },
  };
}

// ------------------------------------------------------------------------------------------ Tangram Cube Extreme

const TANGRAM_SURE = 0.85;

export function tangramService(loader: NetworkLoader): PuzzleService {
  const v = new TangramVision(loader);
  const lay = tangramLayout();
  return {
    load: () => v.load(),
    locate: (img) => v.locate(img),
    async live(img, quad) {
      const probs = await v.read(img, quad, 1);
      const p = rowMax(probs, 8);
      return { unsure: p.filter((x) => x < TANGRAM_SURE).length, minProb: round(Math.min(...p), 4), labels: rowArgmax(probs, 8) };
    },
    async scan(shots, paint, page) {
      const geom = v.geom;
      const res = await v.scan(shots.map((s) => s.image), shots.map((s) => s.quad), chosenColours(lay.colourLayouts, lay.colourActions, paint), page.progress);
      const cl = res.colours, d = res.decode;
      const rows = geom.positionOf as number[][];
      const logp = assemble(res.readings.map((r) => cl.modelColumns(evidence(r), 7)), res.faces.map((f) => rows[f]), lay.nPositions);
      const photos = res.faces.map((f, i) => {
        const [flat, pts] = v.flatten(shots[i].image, res.quads[i]);
        const probs = res.readings[i];
        const shown = cl.toModel(rowArgmax(probs, 8));
        const best = rowMax(probs, 8);
        return {
          shot: i, name: shots[i].name, face: lay.faceIds[f], faceIndex: f, end: lay.faceEnd[f], colour: lay.colourNames[f],
          quad: fractions(res.quads[i], shots[i].image), locateConfidence: round(shots[i].confidence, 4), turned: res.returned.get(i) ?? 0, flat: page.dataUrl(flat),
          positions: rows[f].map((position, j) => ({ position, x: round(pts[j][0] / 448, 4), y: round(pts[j][1] / 448, 4), flat: geom.flat[j], read: shown[j], prob: round(best[j], 4) })),
        };
      });
      return {
        decode: tangramJson(d), margin: Number.isFinite(res.margin) ? round(res.margin, 2) : null, doubtful: res.margin < 10,
        read: rowArgmax(logp, 7), readProb: rowMax(logp, 7).map((x) => round(Math.exp(x), 4)),
        colours: pageJson(cl, lay.colourNames), alternatives: res.alternatives.map(([c, n]) => pageJson(c, lay.colourNames, n)), photos,
      };
    },
    async post(path, body) {
      if (path === 'decode') return tangramJson(tangramExact(ints(body, 'observation', lay.nPositions, 0, EMPTY), lay));
      if (path === 'from-moves') {
        const text = String(body?.moves ?? '').slice(0, 4000);
        const orient = lay.apply(lay.solvedOrient, text);
        return { orient, observation: lay.observe(orient), moves: parseWord(text).length };
      }
      throw new UserError(`No such request: ${path}`, 404);
    },
  };
}
export { formatMove };

// ------------------------------------------------------------------------------------------ Curvy Copter Plus

const CURVY_SURE = 0.85;

export function curvyService(loader: NetworkLoader, serverCheck: CurvyCheck): PuzzleService {
  let vision: Promise<CurvyVision> | null = null;
  const get = () => (vision ??= CurvyVision.create(loader));

  /** A jumbled state is checked with the server's shape walk when its solver is there (cube-shaped ones are checked by
   * their twists already); without it the state stays unverified (``checked`` empty). */
  async function verify(d: CurvyDecode): Promise<CurvyDecode> {
    if (!d.poses || d.checked === 'twists' || !d.legal) return d;
    const c = await serverCheck(d.poses).catch(() => null);
    if (!c) return d;
    d.checked = 'shape walk';
    if (!c.reachable) {
      d.legal = false;
      d.problems.push({ code: 'shape', message: 'No way back to the cube shape was found from this shape: some piece is probably read in the wrong place. Check the stickers sticking out.', positions: [] });
    } else if (!c.twists) {
      d.legal = false;
      d.problems.push({ code: 'twist', message: "The corners' twists do not add up: one corner (or a small triangle in a corner's place) is turned in its place.", positions: [] });
    }
    return d;
  }

  return {
    load: async () => (await get()).load(),
    locate: async (img) => (await get()).locate(img),
    async live(img, quad) {
      const probs = await (await get()).read(img, quad, 1);
      const p = rowMax(probs, 8);
      return { unsure: p.filter((x) => x < CURVY_SURE).length, minProb: round(Math.min(...p), 4), labels: rowArgmax(probs, 8) };
    },
    async scan(shots, paint, page) {
      const v = await get();
      const lay = v.layout, geom = v.geom;
      const points = shots.map((s) => curvyOrder(s.quad));
      const readings: Float64Array[] = [];
      for (let i = 0; i < shots.length; i++) {
        page.progress(`Reading photo ${i + 1} of 6`);
        readings.push(await v.read(shots[i].image, points[i]));
      }
      page.progress('Fitting the photos together');
      const ans = await v.find(readings, chosenColours(lay.colourLayouts, lay.colourActions, paint));
      const cl = ans.colours;
      const logp = v.assemble(readings.map((r) => cl.modelColumns(evidence(r), 7)), ans.faces, ans.turns);
      const d = await verify(ans.decode);
      const rows = geom.positionOf as number[][][];
      return {
        decode: curvyJson(d), margin: Number.isFinite(ans.margin) ? round(ans.margin, 2) : null, doubtful: ans.margin < CURVY_DOUBT,
        read: rowArgmax(logp, 7), readProb: rowMax(logp, 7).map((x) => round(Math.exp(x), 4)),
        colours: pageJson(cl, lay.colourNames), alternatives: ans.alternatives.map(([c, n]) => pageJson(c, lay.colourNames, n)),
        photos: ans.faces.map((f, i) => {
          const t = ans.turns[i];
          const shown = cl.toModel(rowArgmax(readings[i], 8));
          const best = rowMax(readings[i], 8);
          const [flat, pts] = v.flatten(shots[i].image, points[i], t);
          return {
            shot: i, name: shots[i].name, face: lay.faceNames[f], faceIndex: f, turn: t, quad: fractions(points[i], shots[i].image), locateConfidence: round(shots[i].confidence, 4), flat: page.dataUrl(flat),
            positions: rows[f][t].map((position, j) => ({ position, x: round(pts[j][0] / 448, 4), y: round(pts[j][1] / 448, 4), flat: geom.flat[j], read: shown[j], prob: round(best[j], 4) })),
          };
        }),
      };
    },
    async post(path, body) {
      const lay = await curvyLayout();
      if (path === 'decode') return curvyJson(await verify(await curvyExact(ints(body, 'observation', lay.nPositions, 0, EMPTY), lay)));
      if (path === 'from-poses') {
        const poses = ints(body, 'poses', lay.nPieces, 0, lay.nPoses - 1);
        const problems = lay.checkState(poses);
        if (problems.length) throw new UserError(problems.join('; '));
        return { poses, observation: lay.observe(poses), cubeShape: lay.isCubeShape(poses), outOfShape: lay.piecesOutOfShape(poses) };
      }
      throw new UserError(`No such request: ${path}`, 404);
    },
  };
}
