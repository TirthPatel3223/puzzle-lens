/**
 * Each puzzle's in-browser endpoints, answering exactly what the Python server's did (scanner/<puzzle>/__init__.py):
 * a live webcam check, a scan of six photos, a decode of a hand-edited state, the puzzle's own extras, and the solve
 * (./solver: the ladder solvers on their exported tables and networks). Nothing goes to a server.
 */
import { type ColourLayout, pageJson, representative } from './colours';
import type { P2, Picture } from './cv';
import { decodeJson as curvyJson, decodeExact as curvyExact, type CurvyDecode } from './curvy/decode';
import { loadLayout as curvyLayout } from './curvy/layout';
import { CurvyVision, DOUBT_NATS as CURVY_DOUBT, LOOKS as CURVY_LOOKS, pictureOrder as curvyOrder } from './curvy/vision';
import { decodeExact as malteseExact, decodeJson as malteseJson } from './maltese/decode';
import { MissingFiles, NotSolvable, Refused, type SolverEnv, type SolverStatus, curvySolver, malteseSolver, megaminxSolver, tangramSolver } from './solver';
import { decodeExact as megaminxExact, decodeJson as megaminxJson, loadLayout as megaminxLayout } from './megaminx/layout';
import { MegaminxVision, DOUBT_NATS as MEGAMINX_DOUBT, LOOKS as MEGAMINX_LOOKS, assemble as megaminxAssemble, evidence as megaminxEvidence, pictureOrder as megaminxOrder } from './megaminx/vision';
import { FACE_NAMES, N_CELLS, N_GEARS, STATE_DIM } from './maltese/layout';
import { MalteseVision, margin as arrangementMargin, roll, turnFace } from './maltese/vision';
import { decodeExact as tangramExact, decodeJson as tangramJson } from './tangram/decode';
import { EMPTY, formatMove, loadLayout as tangramLayout, parseWord } from './tangram/layout';
import { TangramVision } from './tangram/vision';
import { UserError, round } from './util';
import { type NetworkLoader, assemble, evidence, rowArgmax, rowMax } from './vision';

export interface Shot { image: Picture; name: string; quad: P2[]; confidence: number }
export interface Page { dataUrl(img: Picture, quality?: number): string; progress(step: string): void }

export interface PuzzleService {
  /** Load the networks (and anything else the scan needs). */
  load(): Promise<unknown>;
  locate(img: Picture): Promise<{ quad: P2[]; confidence: number }>;
  live(img: Picture, quad: P2[]): Promise<Record<string, unknown>>;
  scan(shots: Shot[], colours: readonly number[] | null, page: Page): Promise<Record<string, unknown>>;
  /** Read a photo as a scan first will (one look, at ``quad``), so the scan finds the reading done. */
  warm(img: Picture, quad: P2[]): Promise<unknown>;
  /** decode, solve and the puzzle's extras (from-array, from-moves, from-poses, check). */
  post(path: string, body: any): Promise<unknown>;
  solverStatus(): SolverStatus;
  /** Load the solver's tables (its networks load on the first solve that needs them). */
  loadSolver(): Promise<unknown>;
}

/** A solve's failures as the server answered them: unreachable 409, files missing 503, a refused answer 500. */
async function solving<T>(job: () => Promise<T>): Promise<T> {
  try {
    return await job();
  } catch (err) {
    if (err instanceof NotSolvable) throw new UserError(`The solver cannot reach this state: ${err.message}`, 409);
    if (err instanceof MissingFiles) throw new UserError(err.message, 503);
    if (err instanceof Refused) throw new UserError(`The solver's answer was refused: ${err.message}`, 500);
    throw err;
  }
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

export function malteseService(loader: NetworkLoader, env: SolverEnv): PuzzleService {
  const v = new MalteseVision(loader);
  const lay = v.layout;
  const solver = malteseSolver(env, (word) => lay.solverWordToEngine(word));
  return {
    load: () => v.load(),
    solverStatus: () => solver.status(),
    loadSolver: () => solving(() => solver.load()),
    locate: (img) => v.locate(img),
    warm: (img, quad) => v.read(img, quad, 1),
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
      if (path === 'solve') {
        const state = ints(body, 'state144', STATE_DIM, 0, 255);
        return solving(() => solver.solve(state));
      }
      throw new UserError(`No such request: ${path}`, 404);
    },
  };
}

// ------------------------------------------------------------------------------------------ Tangram Cube Extreme

const TANGRAM_SURE = 0.85;

export function tangramService(loader: NetworkLoader, env: SolverEnv): PuzzleService {
  const v = new TangramVision(loader);
  const lay = tangramLayout();
  const solver = tangramSolver(env, lay, parseWord, formatMove);
  return {
    load: () => v.load(),
    solverStatus: () => solver.status(),
    loadSolver: () => solving(() => solver.load()),
    locate: (img) => v.locate(img),
    warm: (img, quad) => v.read(img, quad, 1),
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
      if (path === 'solve') {
        const orient = ints(body, 'orient', lay.nPieces, 0, 1000);
        if (orient.some((o, i) => !lay.placements[i].has(o))) throw new UserError('Some piece is at an orientation it can never have.');
        return solving(() => solver.solve(orient));
      }
      throw new UserError(`No such request: ${path}`, 404);
    },
  };
}
export { formatMove };

// ------------------------------------------------------------------------------------------ Curvy Copter Plus

const CURVY_SURE = 0.85;

export function curvyService(loader: NetworkLoader, env: SolverEnv): PuzzleService {
  let vision: Promise<CurvyVision> | null = null;
  const get = () => (vision ??= CurvyVision.create(loader));
  const solver = curvySolver(env);

  /** A jumbled state is checked with the solver's shape walk (cube-shaped ones are checked by their twists already);
   * when the solver cannot be loaded the state stays unverified (``checked`` empty). */
  async function verify(d: CurvyDecode): Promise<CurvyDecode> {
    if (!d.poses || d.checked === 'twists' || !d.legal) return d;
    const c = await solver.check(d.poses).catch((err) => (console.warn('the Curvy shape check failed', err), null));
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

  const poses = (body: any, lay: Awaited<ReturnType<typeof curvyLayout>>) => {
    const p = ints(body, 'poses', lay.nPieces, 0, lay.nPoses - 1);
    const problems = lay.checkState(p);
    if (problems.length) throw new UserError(problems.join('; '));
    return p;
  };

  return {
    load: async () => (await get()).load(),
    solverStatus: () => solver.status(),
    loadSolver: () => solving(() => solver.load()),
    locate: async (img) => (await get()).locate(img),
    warm: async (img, quad) => (await get()).read(img, curvyOrder(quad), 1),
    async live(img, quad) {
      const probs = await (await get()).read(img, quad, 1);
      const p = rowMax(probs, 8);
      return { unsure: p.filter((x) => x < CURVY_SURE).length, minProb: round(Math.min(...p), 4), labels: rowArgmax(probs, 8) };
    },
    async scan(shots, paint, page) {
      const v = await get();
      const lay = v.layout, geom = v.geom;
      const points = shots.map((s) => curvyOrder(s.quad));
      const chosen = chosenColours(lay.colourLayouts, lay.colourActions, paint);
      // One look at each photo first; only an answer that is not legal and clear is read again with every look (the
      // first look is kept, so that costs no more than reading with every look at once).
      const readAll = async (looks: number, how: string) => {
        const out: Float64Array[] = [];
        for (let i = 0; i < shots.length; i++) {
          page.progress(`Reading photo ${i + 1} of 6${how}`);
          out.push(await v.read(shots[i].image, points[i], looks));
        }
        page.progress('Fitting the photos together');
        return out;
      };
      let readings = await readAll(1, '');
      let ans = await v.find(readings, chosen);
      if (!(ans.decode.legal && ans.margin >= CURVY_DOUBT)) {
        readings = await readAll(CURVY_LOOKS, ' more closely');
        ans = await v.find(readings, chosen);
      }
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
        const p = poses(body, lay);
        return { poses: p, observation: lay.observe(p), cubeShape: lay.isCubeShape(p), outOfShape: lay.piecesOutOfShape(p) };
      }
      if (path === 'check') {
        const p = poses(body, lay);
        return solving(() => solver.check(p));
      }
      if (path === 'solve') {
        const p = poses(body, lay);
        return solving(() => solver.solve(p));
      }
      throw new UserError(`No such request: ${path}`, 404);
    },
  };
}

// ------------------------------------------------------------------------------------------ Megaminx

const MEGAMINX_SURE = 0.85;

/** The Megaminx: twelve photos, one per face. Values are one colour (face index 0-11) per position (132); the colour
 * scheme comes from the centres, so a scan says it (``colours.paint``) and the page paints with it. */
export function megaminxService(loader: NetworkLoader, env: SolverEnv): PuzzleService {
  let vision: Promise<MegaminxVision> | null = null;
  const get = () => (vision ??= MegaminxVision.create(loader));
  const solver = megaminxSolver(env);
  const coloursJson = (paint: readonly number[], names: readonly string[]) => {
    const changed = paint.flatMap((c, m) => (c === m ? [] : [{ model: names[m], cube: names[c] }]));
    return { paint: paint.slice(), kind: changed.length ? 'other' : 'default', usual: !changed.length, changed };
  };
  return {
    load: async () => (await get()).load(),
    solverStatus: () => solver.status(),
    loadSolver: () => solving(() => solver.load()),
    locate: async (img) => (await get()).locate(img),
    warm: async (img, quad) => (await get()).read(img, megaminxOrder(quad), 1),
    async live(img, quad) {
      const probs = await (await get()).read(img, quad, 1);
      const p = rowMax(probs, 13);
      return { unsure: p.filter((x) => x < MEGAMINX_SURE).length, minProb: round(Math.min(...p), 4), labels: rowArgmax(probs, 13) };
    },
    async scan(shots, _paint, page) {
      const v = await get();
      const lay = v.layout, geom = v.geom;
      const points = shots.map((s) => megaminxOrder(s.quad));
      const readAll = async (looks: number, how: string) => {
        const out: Float64Array[] = [];
        for (let i = 0; i < shots.length; i++) {
          page.progress(`Reading photo ${i + 1} of ${shots.length}${how}`);
          out.push(await v.read(shots[i].image, points[i], looks));
        }
        page.progress('Fitting the photos together');
        return out;
      };
      let readings = await readAll(1, '');
      let ans = v.find(readings);
      if (!(ans.decode.legal && ans.margin >= MEGAMINX_DOUBT)) {
        readings = await readAll(MEGAMINX_LOOKS, ' more closely');
        ans = v.find(readings);
      }
      const logp = megaminxAssemble(readings.map(megaminxEvidence), ans.frames, geom, lay.nPositions);
      // what was read, in the model's colours (the puzzle shows paint[c] where the model has c)
      const toModel = new Array<number>(12);
      ans.paint.forEach((c, m) => (toModel[c] = m));
      const rows = geom.positionOf as number[][][];
      const modelRead = rowArgmax(logp, 12).map((c) => toModel[c]);
      return {
        decode: megaminxJson(ans.decode), margin: Number.isFinite(ans.margin) ? round(ans.margin, 2) : null, doubtful: ans.margin < MEGAMINX_DOUBT,
        read: modelRead, readProb: rowMax(logp, 12).map((x) => round(Math.exp(x), 4)),
        colours: coloursJson(ans.paint, lay.colourNames), alternatives: [],
        photos: ans.frames.map((k, i) => {
          const f = Math.floor(k / 5), t = k % 5;
          const shown = rowArgmax(readings[i], 13).map((c) => (c < 12 ? toModel[c] : c));
          const best = rowMax(readings[i], 13);
          const [flat, pts] = v.flatten(shots[i].image, points[i]);
          return {
            shot: i, name: shots[i].name, face: lay.faceNames[f], faceIndex: f, turn: t, quad: fractions(points[i], shots[i].image),
            locateConfidence: round(shots[i].confidence, 4), flat: page.dataUrl(flat),
            positions: rows[f][t].map((position, j) => ({ position, x: round(pts[j][0] / 448, 4), y: round(pts[j][1] / 448, 4), flat: geom.flat[j], read: shown[j], prob: round(best[j], 4) })),
          };
        }),
      };
    },
    async post(path, body) {
      const lay = await megaminxLayout();
      if (path === 'decode') return megaminxJson(megaminxExact(ints(body, 'observation', lay.nPositions, 0, 11), lay));
      if (path === 'from-moves') {
        const text = String(body?.moves ?? '').slice(0, 4000);
        const word = text.split(/\s+/).filter(Boolean).flatMap((tok) => {
          const m = /^([A-Z]+)(2?)('?)$/.exec(tok.toUpperCase().replace('’', "'"));
          const face = m ? lay.moveNames.indexOf(m[1]) : -1;
          if (!m || face < 0) throw new UserError(`Not a Megaminx move: ${tok}`);
          const idx = face + (m[3] ? 1 : 0);
          return Array(m[2] ? 2 : 1).fill(idx);
        });
        const observation = lay.apply(lay.solved, word);
        return { observation, moves: word.length };
      }
      if (path === 'solve') {
        const obs = ints(body, 'observation', lay.nPositions, 0, 11);
        const d = megaminxExact(obs, lay);
        if (!d.legal) throw new UserError(`This is not a state the moves can reach: ${d.problems.map((p) => p.message).join(' ')}`, 409);
        return solving(() => solver.solve(obs));
      }
      throw new UserError(`No such request: ${path}`, 404);
    },
  };
}
