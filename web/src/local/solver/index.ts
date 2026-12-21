/**
 * Every puzzle's solver, in the browser: the answers the Python server's ``solve`` (and the Curvy Copter Plus's
 * ``check``) gave, from the files in web/public/solver/<puzzle id>/ (made by tools/export_solver.py on branch slim-app). Each solution is
 * replayed on the solver's own tables and on the scanner's model of the puzzle (the Curvy Copter Plus: move by move
 * on its legality oracle) before it is returned; one that fails is never shown.
 */
import { CurvyOracle, makeHasher, shapeWalk } from './curvy';
import { Ladder, NotSolvable, type QnetInfo, readSolver } from './ladder';
import type { QvNet } from './qsearch';

export { NotSolvable };

/** Where the solver's files come from, and how a network is run (ONNX Runtime Web in the app, Node in tests). */
export interface SolverEnv {
  json(puzzle: string, file: string): Promise<any>;
  bin(puzzle: string, file: string): Promise<ArrayBuffer>;
  net(puzzle: string, files: { fp32: string; int8: string }): Promise<QvNet>;
  /** Seconds a search may take before it gives up (default 120). */
  seconds?: number;
  progress?: (step: string) => void;
}

export type SolverState = 'not-loaded' | 'loading' | 'ready' | 'missing' | 'error';
export interface SolverStatus { state: SolverState; detail: string }

/** A solution that does not replay is a bug, never an answer. */
export class Refused extends Error {}

const sameAs = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.from(a).every((x, i) => x === b[i]);
const secondsSince = (t0: number) => Math.round((performance.now() - t0) / 10) / 100;

/** A puzzle's solver files, loaded once; the status says how that went. */
class Loaded<T> {
  status: SolverStatus = { state: 'not-loaded', detail: '' };
  private value: Promise<T> | null = null;

  constructor(private readonly make: () => Promise<T>) {}

  get(): Promise<T> {
    if (!this.value) {
      this.status = { state: 'loading', detail: '' };
      const t0 = performance.now();
      this.value = this.make().then(
        (v) => ((this.status = { state: 'ready', detail: `Loaded in ${secondsSince(t0)} s` }), v),
        (err) => {
          this.value = null;
          const missing = err instanceof MissingFiles;
          this.status = { state: missing ? 'missing' : 'error', detail: err instanceof Error ? err.message : String(err) };
          throw err;
        },
      );
    }
    return this.value;
  }
}

export class MissingFiles extends Error {}

async function ladderOf(env: SolverEnv, puzzle: string) {
  let head: any;
  try {
    head = await env.json(puzzle, 'solver.json');
  } catch {
    throw new MissingFiles(`This puzzle's solver is not in solver/${puzzle}/: make it with tools/export_solver.py on branch slim-app (see the README).`);
  }
  const { blobs } = readSolver(head, await env.bin(puzzle, head.bin));
  return { head, blobs, ladder: new Ladder(head.ladder, blobs) };
}

/** The networks of a ladder's learned rungs, made on first use. */
function nets(env: SolverEnv, puzzle: string) {
  const made = new Map<string, Promise<QvNet>>();
  return (rung: string, info: QnetInfo) => {
    let n = made.get(rung);
    if (!n) made.set(rung, (n = env.net(puzzle, info.onnx)));
    return n;
  };
}

function solveOptions(env: SolverEnv, puzzle: string) {
  const net = nets(env, puzzle);
  return {
    net,
    deadline: () => performance.now() + 1000 * (env.seconds ?? 120),
    progress: (rung: string, i: number, total: number) => env.progress?.(`Solving: stage ${i + 1} of ${total} (${rung})`),
  };
}

// ------------------------------------------------------------------------------------------ Maltese Gear Cube

export function malteseSolver(env: SolverEnv, toEngine: (word: string) => [string, number][]) {
  const id = 'maltese-gear-cube';
  const files = new Loaded(() => ladderOf(env, id));
  let opts: ReturnType<typeof solveOptions> | null = null;
  return {
    status: () => files.status,
    load: () => files.get(),
    async solve(state144: number[]) {
      const { ladder } = await files.get();
      opts ??= solveOptions(env, id);
      const t0 = performance.now();
      const { word, perRung } = await ladder.solve(state144, opts);
      if (!sameAs(ladder.apply(state144, word), ladder.goal)) throw new Refused("the solution does not solve the state on the solver's tables");
      const names = ladder.names, inv = ladder.inverse;
      const runs = ladder.alg.runs(word);
      const text = runs.map(([b, e]) => (e > 0 ? names[b] : names[inv[b]]) + (Math.abs(e) > 1 ? String(Math.abs(e)) : '')).join(' ');
      return {
        word: text, moves: runs.map(([b, e]) => ({ name: names[b], amount: e })), quarterTurns: word.length,
        faceTurns: runs.reduce((s, [, e]) => s + (Math.abs(e) <= 2 ? 1 : 2), 0),
        perRung: Object.fromEntries(ladder.rungs.map((r, i) => [r.name, perRung[i]])), seconds: secondsSince(t0), verified: true,
        // the same moves on the 3D model (faces named by solved colour: the solver's U, L, F are the model's B, R, D)
        engineMoves: toEngine(text).map(([face, amount]) => ({ face, amount })),
      };
    },
  };
}

// ------------------------------------------------------------------------------------------ Tangram Cube Extreme

export interface TangramModel {
  observe(orient: readonly number[]): number[];
  apply(orient: readonly number[], word: [string, number][]): number[];
  readonly solvedOrient: number[];
}

export function tangramSolver(env: SolverEnv, lay: TangramModel, parse: (w: string) => [string, number][], format: (axis: string, n: number) => string) {
  const id = 'tangram-cube-extreme';
  const files = new Loaded(() => ladderOf(env, id));
  let opts: ReturnType<typeof solveOptions> | null = null;
  return {
    status: () => files.status,
    load: () => files.get(),
    async solve(orient: number[]) {
      const { head, ladder } = await files.get();
      opts ??= solveOptions(env, id);
      const obs = lay.observe(orient), positions: number[] = head.positions;
      const theirs = new Uint8Array(obs.length);
      positions.forEach((p, i) => (theirs[p] = obs[i]));
      const t0 = performance.now();
      const { word, perRung } = await ladder.solve(theirs, opts);
      if (!sameAs(ladder.apply(theirs, word), ladder.goal)) throw new Refused("the solution does not solve the state on the solver's own tables");
      const names = ladder.names;
      const text = ladder.alg.runs(word).map(([b, e]) => names[b] + (Math.abs(e) > 1 ? String(Math.abs(e)) : '') + (e < 0 ? "'" : '')).join(' ');
      const moves = parse(text);
      if (!sameAs(lay.apply(orient, moves), lay.solvedOrient)) throw new Refused("the solution does not solve the state on the scanner's model of the puzzle");
      return {
        word: moves.map(([a, n]) => format(a, n)).join(' '), moves: moves.map(([axis, amount]) => ({ axis, amount, token: format(axis, amount) })),
        turns: moves.length, steps: moves.reduce((s, [, n]) => s + Math.abs(n), 0), seconds: secondsSince(t0), verified: true, source: 'solver',
        detail: { perRung: Object.fromEntries(ladder.rungs.map((r, i) => [r.name, perRung[i]])), ladder: 'browser' },
      };
    },
  };
}

// ------------------------------------------------------------------------------------------ Curvy Copter Plus

/** The 96 sticker colours of a cube-shape state, in the home puzzle's order (scanner/curvy/solver.py ``Stickers``). */
class Stickers {
  private readonly nst: number;

  constructor(
    private readonly face: Int8Array, private readonly placement: Int16Array, private readonly pos: Int16Array,
    private readonly colour: Uint8Array, private readonly valid: Uint8Array, readonly goal: number[], nst: number,
  ) {
    this.nst = nst;
  }

  colours(pieces: ArrayLike<number>): Uint8Array {
    const out = new Uint8Array(this.goal.length), nst = this.nst;
    for (let i = 0; i < pieces.length; i++) {
      const x = pieces[i];
      for (let s = 0; s < nst; s++) {
        if (!this.valid[i * nst + s]) continue;
        const f = this.face[x * nst + s];
        const p = f < 0 ? -1 : this.pos[this.placement[x] * 6 + f];
        if (p < 0) throw new Error('a state is not at the cube shape');
        out[p] = this.colour[i * nst + s];
      }
    }
    return out;
  }
}

async function curvyFiles(env: SolverEnv) {
  const id = 'curvy-copter-plus';
  const { head, blobs, ladder } = await ladderOf(env, id);
  const [oh, ob] = await Promise.all([env.json(id, head.shape.oracle.json), env.bin(id, head.shape.oracle.bin)]);
  const st = head.stickers;
  const stickers = new Stickers(blobs.get(st.face), blobs.get(st.placement), blobs.get(st.pos), blobs.get(st.colour), blobs.get(st.valid), st.goal, blobs.shape(st.face)[1]);
  const oracle = new CurvyOracle(oh, ob);
  return { head, ladder, oracle, stickers, hasher: makeHasher(oracle.X), shapeNet: env.net(id, head.shape.onnx) };
}

export function curvySolver(env: SolverEnv) {
  const id = 'curvy-copter-plus';
  const files = new Loaded(() => curvyFiles(env));
  let opts: ReturnType<typeof solveOptions> | null = null;
  const walks = new Map<string, Promise<number[] | null>>();

  /** The turns back to the cube shape (null: none found), remembered for the last few states. */
  async function walkOf(f: Awaited<ReturnType<typeof curvyFiles>>, poses: number[]): Promise<number[] | null> {
    const k = poses.join(',');
    let w = walks.get(k);
    if (!w) {
      const s = f.head.shape;
      env.progress?.('Finding the way back to the cube shape');
      w = (async () => shapeWalk(await f.shapeNet, f.oracle, poses, {
        width: s.width, rerank: s.rerank, restarts: s.restarts, wide: s.wide, maxSteps: s.maxSteps, hasher: f.hasher,
        deadline: performance.now() + 1000 * (env.seconds ?? 120),
      }))();
      walks.set(k, w);
      w.catch(() => walks.delete(k));
      while (walks.size > 4) walks.delete(walks.keys().next().value!);
    }
    return w;
  }

  /** Each turn with the token that makes it there and its exact angle. */
  function describe(f: Awaited<ReturnType<typeof curvyFiles>>, start: number[], word: number[]) {
    const { oracle, head } = f;
    let s: Int16Array = Int16Array.from(start);
    return word.map((m) => {
      const made = oracle.resolve(s);
      const which = [...made.keys()].filter((k) => made[k] === m);
      const t = head.turns[m];
      const k = which.find((k) => head.tokens[k] === t.name) ?? which[0];
      s = oracle.apply(s, m);
      return { turn: m, token: head.tokens[k], edge: head.edges[t.axis], angle: t.angle, cos: t.cos, sin: t.sin };
    });
  }

  return {
    status: () => files.status,
    load: () => files.get(),
    /** Can moves reach this state? The shape walk reaches the cube shape, and there the corners' twists add up. */
    async check(poses: number[]) {
      const f = await files.get();
      const t0 = performance.now();
      let walk: number[] | null = [], end: Int16Array | null = Int16Array.from(poses);
      if (!f.oracle.isHomeShape(poses)) {
        walk = await walkOf(f, poses);
        end = null;
        if (walk) {
          const [e, k] = f.oracle.replay(poses, walk);
          if (k >= 0) walk = null;
          else end = e;
        }
      }
      const tw = f.head.twist;
      const twists = walk === null || !end ? null : tw.corners.reduce((s: number, c: number) => s + tw.pose[end![c]], 0) % 3 === tw.home;
      return { reachable: walk !== null, walk: walk?.length ?? null, twists, legal: !!(walk !== null && twists), seconds: secondsSince(t0) };
    },
    async solve(poses: number[]) {
      const f = await files.get();
      opts ??= solveOptions(env, id);
      const { oracle, ladder, stickers } = f;
      const t0 = performance.now();
      const walk = await walkOf(f, poses);
      if (!walk) throw new NotSolvable('no way back to the cube shape was found');
      const [cube, k] = oracle.replay(poses, walk);
      if (k >= 0 || !oracle.isHomeShape(cube)) throw new Refused('the shape walk does not replay to the cube shape');
      const inner = await ladder.solve(stickers.colours(cube), opts);
      const words: number[][] = f.head.words;
      const physical = inner.word.flatMap((h) => words[h]);
      const word: number[] = [];
      for (const m of walk.concat(physical)) {          // drop a turn followed by its inverse
        if (word.length && oracle.turnInverse[word[word.length - 1]] === m) word.pop();
        else word.push(m);
      }
      const [end, bad] = oracle.replay(poses, word);
      if (bad >= 0 || !oracle.isHomeShape(end) || !sameAs(stickers.colours(end), stickers.goal)) throw new Refused('the solution does not replay to solved');
      const moves = describe(f, poses, word);
      return {
        word: moves.map((m) => m.token).join(' '), moves, turns: moves.length, shapeMoves: walk.length, seconds: secondsSince(t0), verified: true,
        source: 'solver', detail: { perRung: [walk.length, ...inner.perRung], homeMoves: physical.length },
      };
    },
  };
}

// ------------------------------------------------------------------------------------------ Megaminx

/** The Megaminx: the solver's state is the colour (face index) at each of the 132 positions, in the scanner's own
 * order (both are the engine's sticker order; tools/export_solver.py checks every move). */
export function megaminxSolver(env: SolverEnv) {
  const id = 'megaminx';
  const files = new Loaded(() => ladderOf(env, id));
  let opts: ReturnType<typeof solveOptions> | null = null;
  return {
    status: () => files.status,
    load: () => files.get(),
    async solve(observation: number[]) {
      const { ladder } = await files.get();
      opts ??= solveOptions(env, id);
      const t0 = performance.now();
      const { word, perRung } = await ladder.solve(observation, opts);
      if (!sameAs(ladder.apply(observation, word), ladder.goal)) throw new Refused("the solution does not solve the state on the solver's tables");
      const names = ladder.names, inv = ladder.inverse;
      const runs = ladder.alg.runs(word);
      // a run of a face's turns: R, R2, R' or R2' (fifths, clockwise seen from outside the face)
      const moves = runs.map(([b, e]) => {
        const name = e > 0 ? names[b] : names[inv[b]];
        return { face: name.replace("'", ''), amount: name.endsWith("'") ? -Math.abs(e) : Math.abs(e) };
      });
      return {
        word: moves.map((m) => m.face + (Math.abs(m.amount) === 2 ? '2' : '') + (m.amount < 0 ? "'" : '')).join(' '),
        moves, turns: moves.length, fifths: word.length, seconds: secondsSince(t0), verified: true, source: 'solver',
        detail: { perRung: Object.fromEntries(ladder.rungs.map((r, i) => [r.name, perRung[i]])) },
      };
    },
  };
}
