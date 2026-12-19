/**
 * From what the Maltese Gear Cube shows to a legal arrangement of its 50 pieces, in the solver's frame
 * (scanner/maltese/decode.py). A visible arrangement is reachable exactly when every piece appears once, the corner
 * twists add up to 0 mod 3, the permutation of the 18 centre and edge pieces is even, and the gear quarter turns add
 * up to 0 mod 4. Pieces go into slots by the Hungarian algorithm; each invariant is then repaired at the lowest cost,
 * or reported.
 */
import { assignMax } from '../hungarian';
import { argmax, mod, range } from '../util';
import { type MalteseLayout, N_CELLS, N_COLOURS, N_GEARS, type Observation, type Slot, loadLayout } from './layout';

const SURE = 1 - 1e-9;
export const MAX_REPAIR_NATS = 6.0;
const EPS = 1e-12;

export interface Problem { code: string; message: string; cells: number[]; gears: number[] }
export interface Correction { kind: 'cell' | 'gearColour' | 'gearQuarter'; index: number; read: number; decoded: number; probability: number }

export interface DecodeResult {
  observation: Observation | null;
  rotation: number;
  slot: number[] | null;
  ori: number[] | null;
  state144: number[] | null;
  legal: boolean;
  problems: Problem[];
  corrections: Correction[];
  cellConfidence: number[];
  gearConfidence: number[];
  cellSource: number[];
  gearSource: number[];
}

const r4 = (x: number) => Math.round(x * 1e4) / 1e4;
const r6 = (x: number) => Math.round(x * 1e6) / 1e6;

export function decodeJson(d: DecodeResult) {
  return {
    observation: d.observation, rotation: d.rotation, slot: d.slot, ori: d.ori, state144: d.state144, legal: d.legal, problems: d.problems,
    corrections: d.corrections.map((c) => ({ ...c, probability: r6(c.probability) })),
    cellConfidence: d.cellConfidence.map(r4), gearConfidence: d.gearConfidence.map(r4), cellSource: d.cellSource, gearSource: d.gearSource,
  };
}

/** Twist bookkeeping and home slots, derived from the layout's moves and solved state. */
class Structure {
  readonly cornerTwist: number[][] = [];
  readonly pieceHomeSlot = new Map<number, number>();

  constructor(layout: MalteseLayout) {
    const solved = layout.solved.cells;
    const slotOfCell = new Map<number, number>();
    for (const s of layout.corners) for (const c of s.cells) slotOfCell.set(c, s.index);
    const cyc = new Map<number, number[]>([[layout.corners[0].index, layout.corners[0].cells.slice()]]);
    let grew = true;
    while (grew) {
      grew = false;
      for (const m of Object.values(layout.moves)) {
        const to = new Array(N_CELLS);
        m.cells.forEach((c, i) => (to[c] = i));
        for (const order of [...cyc.values()]) {
          const img = order.map((c) => to[c]);
          const s2 = slotOfCell.get(img[0])!;
          if (!cyc.has(s2)) {
            cyc.set(s2, img);
            grew = true;
          }
        }
      }
    }
    if (cyc.size !== layout.corners.length) throw new Error('the moves do not connect all corner slots');
    for (const s of layout.corners) for (const o of s.options) if (s.cells.every((c, i) => solved[c] === o.colours[i])) this.pieceHomeSlot.set(o.piece, s.index);
    for (const s of layout.radial)
      for (const o of s.options) if (o.turn === 0 && s.cells.every((c, i) => solved[c] === o.colours[i]) && !this.pieceHomeSlot.has(o.piece)) this.pieceHomeSlot.set(o.piece, s.index);
    for (const s of layout.corners) {
      const order = cyc.get(s.index)!;
      const pos = order.map((c) => s.cells.indexOf(c));
      this.cornerTwist.push(s.options.map((o) => {
        const shown = pos.map((i) => o.colours[i]);
        const home = cyc.get(this.pieceHomeSlot.get(o.piece)!)!.map((c) => solved[c]);
        return [0, 1, 2].find((j) => [0, 1, 2].every((i) => shown[(i + j) % 3] === home[i]))!;
      }));
    }
  }
}

const structures = new WeakMap<MalteseLayout, Structure>();
const structure = (l: MalteseLayout) => {
  let s = structures.get(l);
  if (!s) structures.set(l, (s = new Structure(l)));
  return s;
};

function parity(perm: number[]): number {
  const seen = new Array(perm.length).fill(false);
  let odd = 0;
  for (let i = 0; i < perm.length; i++) {
    let n = 0, j = i;
    while (!seen[j]) {
      seen[j] = true;
      j = perm[j];
      n++;
    }
    if (n && n % 2 === 0) odd ^= 1;
  }
  return odd;
}

/** score[slot * P + piece] = best log-probability of that piece in that slot, and the option that gives it. */
function slotScores(slots: Slot[], logp: Float64Array, pieces: number[]) {
  const col = new Map(pieces.map((p, j) => [p, j]));
  const P = pieces.length;
  const score = new Float64Array(slots.length * P).fill(-Infinity);
  const best = new Int32Array(slots.length * P).fill(-1);
  slots.forEach((s, i) => s.options.forEach((o, k) => {
    let v = 0;
    s.cells.forEach((c, t) => (v += logp[c * N_COLOURS + o.colours[t]]));
    const j = col.get(o.piece)!;
    if (v > score[i * P + j]) {
      score[i * P + j] = v;
      best[i * P + j] = k;
    }
  }));
  return { score, best, P };
}

/** Cheapest changes d_i (0..m-1) with sum = need (mod m); costs[i][d] is the price of d_i. */
function residueRepair(costs: number[][], need: number, m: number): [number, number[]] {
  const n = costs.length;
  const best = range(n + 1).map(() => new Array(m).fill(Infinity));
  const choice = range(n + 1).map(() => new Array(m).fill(0));
  best[0][0] = 0;
  for (let i = 0; i < n; i++)
    for (let r = 0; r < m; r++) {
      if (!Number.isFinite(best[i][r])) continue;
      for (let d = 0; d < m; d++) {
        const c = best[i][r] + costs[i][d];
        const r2 = (r + d) % m;
        if (c < best[i + 1][r2]) {
          best[i + 1][r2] = c;
          choice[i + 1][r2] = d;
        }
      }
    }
  const d = new Array(n).fill(0);
  let r = mod(need, m);
  const total = best[n][r];
  for (let i = n; i > 0; i--) {
    d[i - 1] = choice[i][r];
    r = mod(r - d[i - 1], m);
  }
  return [total, d];
}

const logOf = (p: Float64Array) => p.map((x) => Math.log(Math.min(1, Math.max(EPS, x))));

/** Most likely legal arrangement for probabilities given in any whole-cube orientation: cell (96·6), gear colour (24·6),
 * gear quarter (24·4), rows sum to 1. With ``strict`` nothing is overruled: every disagreement becomes a problem. */
export function decodeProbs(cellP0: Float64Array, gcP0: Float64Array, gqP0: Float64Array, layout: MalteseLayout = loadLayout(), strict = false): DecodeResult {
  const st = structure(layout);
  const read: Observation = {
    cells: range(N_CELLS).map((i) => argmax(cellP0, i * 6, i * 6 + 6)),
    gearColour: range(N_GEARS).map((i) => argmax(gcP0, i * 6, i * 6 + 6)),
    gearQuarter: range(N_GEARS).map((i) => argmax(gqP0, i * 4, i * 4 + 4)),
  };
  const cornerPieces = layout.pieces.filter((p) => p.kind === 'corner').map((p) => p.id);
  const radialPieces = layout.pieces.filter((p) => p.kind === 'centre' || p.kind === 'edge').map((p) => p.id);
  const gearPieces = layout.pieces.filter((p) => p.kind === 'gear').map((p) => p.id);
  const gearColourOf = gearPieces.map((i) => layout.pieces[i].colours[0]);

  // 1. Find the white-green-red corner in the frame given, and turn the cube to bring it home.
  let logp = logOf(cellP0);
  const rotation = (() => {
    const { score, best, P } = slotScores(layout.corners, logp, cornerPieces);
    const pick = assignMax(score, layout.corners.length);
    const pj = cornerPieces.indexOf(layout.pegged.piece);
    const pegSlot = pick.indexOf(pj);
    const pegOri = layout.corners[pegSlot].options[best[pegSlot * P + pj]].turn;
    return layout.groupMul[layout.pegged.ori][layout.groupInv[pegOri]];
  })();
  const rot = layout.rotations[rotation];
  const cellSource = rot.cells, gearSource = rot.gears;
  const cellP = new Float64Array(N_CELLS * 6);
  cellSource.forEach((s, i) => cellP.set(cellP0.subarray(s * 6, s * 6 + 6), i * 6));
  const gcP = new Float64Array(N_GEARS * 6);
  gearSource.forEach((s, i) => gcP.set(gcP0.subarray(s * 6, s * 6 + 6), i * 6));
  const gqP = new Float64Array(N_GEARS * 4);
  gearSource.forEach((g, i) => { for (let q = 0; q < 4; q++) gqP[i * 4 + mod(q + rot.dk[i], 4)] = gqP0[g * 4 + q]; });
  logp = logOf(cellP);
  const logGc = logOf(gcP), logGq = logOf(gqP);
  let problems: Problem[] = [];
  const srcCells = (cells: number[]) => cells.map((c) => cellSource[c]);

  // 2. Pieces into slots.
  const C = slotScores(layout.corners, logp, cornerPieces);
  const cPick = assignMax(C.score, layout.corners.length);
  const cOpt = range(layout.corners.length).map((i) => C.best[i * C.P + cPick[i]]);
  const R = slotScores(layout.radial, logp, radialPieces);
  const rPick = Array.from(assignMax(R.score, layout.radial.length));
  const gScore = new Float64Array(N_GEARS * N_GEARS);
  for (let i = 0; i < N_GEARS; i++) for (let j = 0; j < N_GEARS; j++) gScore[i * N_GEARS + j] = logGc[i * 6 + gearColourOf[j]];
  const gPick = assignMax(gScore, N_GEARS);
  let quarter = range(N_GEARS).map((i) => argmax(logGq, i * 4, i * 4 + 4));

  const unlikely = (cost: number) => strict || cost > MAX_REPAIR_NATS;
  const optScore = (s: Slot, k: number) => s.cells.reduce((v, c, t) => v + logp[c * 6 + s.options[k].colours[t]], 0);

  // 3a. corner twists add up to 0 mod 3
  const twist = mod(layout.corners.reduce((a, _, i) => a + st.cornerTwist[i][cOpt[i]], 0), 3);
  if (twist) {
    const costs = layout.corners.map(() => [Infinity, Infinity, Infinity]);
    const alt = new Map<string, number>();
    layout.corners.forEach((s, i) => {
      const piece = cornerPieces[cPick[i]];
      const base = st.cornerTwist[i][cOpt[i]];
      const here = optScore(s, cOpt[i]);
      s.options.forEach((o, k) => {
        if (o.piece !== piece) return;
        const d = mod(st.cornerTwist[i][k] - base, 3);
        costs[i][d] = here - optScore(s, k);
        alt.set(`${i},${d}`, k);
      });
    });
    if (layout.pegged.slot < layout.corners.length) costs[layout.pegged.slot][1] = costs[layout.pegged.slot][2] = Infinity;
    const [cost, d] = residueRepair(costs, -twist, 3);
    if (unlikely(cost))
      problems.push({ code: 'corner-twist', message: `The corner twists do not add up: one corner is turned ${twist === 1 ? 'a third' : 'two thirds'} of a turn too far. Check each corner's three stars (or a photo that was taken rotated).`, cells: srcCells(layout.corners.flatMap((s) => s.cells)), gears: [] });
    else layout.corners.forEach((_, i) => { if (d[i]) cOpt[i] = alt.get(`${i},${d[i]}`)!; });
  }

  // 3b. the centre/edge permutation is even
  const homeOf = layout.radial.map((_, i) => st.pieceHomeSlot.get(radialPieces[rPick[i]])!);
  if (parity(homeOf)) {
    let bestSwap: [number, number] | null = null, bestCost = Infinity;
    const P = R.P, n = layout.radial.length;
    for (let a = 0; a < n; a++)
      for (let b = a + 1; b < n; b++) {
        const c = R.score[a * P + rPick[a]] + R.score[b * P + rPick[b]] - R.score[a * P + rPick[b]] - R.score[b * P + rPick[a]];
        if (c < bestCost) {
          bestSwap = [a, b];
          bestCost = c;
        }
      }
    if (bestSwap === null || unlikely(bestCost))
      problems.push({ code: 'ring-parity', message: 'Two centre or edge pieces are swapped: no sequence of moves swaps just two of them. Check the small square stickers on the centres and edges.', cells: srcCells(layout.radial.flatMap((s) => s.cells)), gears: [] });
    else {
      const [a, b] = bestSwap;
      [rPick[a], rPick[b]] = [rPick[b], rPick[a]];
    }
  }
  const rOpt = range(layout.radial.length).map((i) => R.best[i * R.P + rPick[i]]);

  // 3c. the gear quarter turns add up to 0 mod 4
  const qSum = quarter.reduce((a, b) => a + b, 0);
  const total = qSum % 4;
  if (total) {
    const costs = range(N_GEARS).map((i) => range(4).map((d) => logGq[i * 4 + quarter[i]] - logGq[i * 4 + ((quarter[i] + d) % 4)]));
    const [cost, d] = residueRepair(costs, -total, 4);
    if (unlikely(cost))
      problems.push({ code: 'gear-sum', message: `The gear quarter turns add up to ${qSum}, which is not a multiple of 4: at least one gear is turned differently from what is shown.`, cells: [], gears: [...gearSource] });
    else quarter = quarter.map((q, i) => (q + d[i]) % 4);
  }

  // 4. What that arrangement shows, and whether it is what was read.
  const cells = new Array(N_CELLS).fill(-1);
  const slot = new Array(layout.pieces.length).fill(-1);
  const ori = new Array(layout.pieces.length).fill(0);
  layout.corners.forEach((s, i) => {
    const o = s.options[cOpt[i]];
    s.cells.forEach((c, t) => (cells[c] = o.colours[t]));
    slot[o.piece] = s.index;
    ori[o.piece] = o.turn;
  });
  layout.radial.forEach((s, i) => {
    const o = s.options[rOpt[i]];
    s.cells.forEach((c, t) => (cells[c] = o.colours[t]));
    slot[o.piece] = s.index;
    ori[o.piece] = o.turn;
  });
  const gearColour = Array.from(gPick, (j) => gearColourOf[j]);
  for (let i = 0; i < N_GEARS; i++) {
    const piece = gearPieces[gPick[i]];
    slot[piece] = layout.gearSlot[i];
    ori[piece] = quarter[i];
  }
  const decoded: Observation = { cells, gearColour, gearQuarter: quarter };

  const corrections: Correction[] = [];
  for (let i = 0; i < N_CELLS; i++) {
    const src = cellSource[i];
    if (decoded.cells[i] !== read.cells[src]) corrections.push({ kind: 'cell', index: src, read: read.cells[src], decoded: decoded.cells[i], probability: cellP[i * 6 + decoded.cells[i]] });
  }
  for (let i = 0; i < N_GEARS; i++) {
    const src = gearSource[i];
    if (decoded.gearColour[i] !== read.gearColour[src])
      corrections.push({ kind: 'gearColour', index: src, read: read.gearColour[src], decoded: decoded.gearColour[i], probability: gcP[i * 6 + decoded.gearColour[i]] });
    const readQ = mod(read.gearQuarter[src] + rot.dk[i], 4);
    if (decoded.gearQuarter[i] !== readQ)
      corrections.push({ kind: 'gearQuarter', index: src, read: read.gearQuarter[src], decoded: mod(decoded.gearQuarter[i] - rot.dk[i], 4), probability: gqP[i * 4 + decoded.gearQuarter[i]] });
  }

  if (strict) {
    const missing = explain(layout, read);
    if (missing.length) problems = missing;
    else if (corrections.length && !problems.length)
      problems.push({ code: 'impossible', message: 'These stickers cannot be a real cube.', cells: corrections.filter((c) => c.kind === 'cell').map((c) => c.index), gears: corrections.filter((c) => c.kind !== 'cell').map((c) => c.index) });
  }

  const cellConf = new Array(N_CELLS).fill(1), gearConf = new Array(N_GEARS).fill(1);
  for (let i = 0; i < N_CELLS; i++) cellConf[cellSource[i]] = cellP[i * 6 + decoded.cells[i]];
  for (let i = 0; i < N_GEARS; i++) gearConf[gearSource[i]] = Math.min(gcP[i * 6 + decoded.gearColour[i]], gqP[i * 4 + decoded.gearQuarter[i]]);

  const legal = problems.length === 0;
  const shown = legal || !strict ? decoded : null;
  return {
    observation: shown, rotation, slot: shown ? slot : null, ori: shown ? ori : null, state144: legal ? layout.toSolver(decoded) : null, legal, problems,
    corrections: strict ? [] : corrections, cellConfidence: cellConf, gearConfidence: gearConf, cellSource: [...cellSource], gearSource: [...gearSource],
  };
}

/** Why an observation is not an arrangement of real pieces, slot by slot, in the frame it was given in. */
function explain(layout: MalteseLayout, read: Observation): Problem[] {
  const names = layout.colourNames;
  const out: Problem[] = [];
  const used = new Map<number, Slot>();
  for (const s of [...layout.corners, ...layout.radial]) {
    const colours = s.cells.map((c) => read.cells[c]);
    const match = s.options.filter((o) => o.colours.every((x, i) => x === colours[i]));
    const what = ({ corner: 'corner', centre: 'centre slot', edge: 'edge slot' } as Record<string, string>)[s.kind];
    if (!match.length) {
      out.push({ code: 'no-such-piece', message: `The ${what} ${s.name} shows ${colours.map((c) => names[c]).join(', ')}: no piece has those colours like that.`, cells: [...s.cells], gears: [] });
      continue;
    }
    const piece = match[0].piece;
    const other = used.get(piece);
    if (other) {
      const p = layout.pieces[piece];
      out.push({ code: 'piece-twice', message: `The same ${p.kind} piece (${p.colours.map((c) => names[c]).join('-')}) appears twice: at ${other.name} and at ${s.name}.`, cells: [...s.cells, ...other.cells], gears: [] });
    } else used.set(piece, s);
  }
  for (let colour = 0; colour < N_COLOURS; colour++) {
    const places = range(N_GEARS).filter((i) => read.gearColour[i] === colour);
    if (places.length !== 4) out.push({ code: 'gear-count', message: `There are ${places.length} ${names[colour]} gears; a cube has four of each colour.`, cells: [], gears: places });
  }
  return out;
}

/** Check a hand-edited observation (any whole-cube orientation) and turn it to the solver's frame. */
export function decodeExact(obs: Observation, layout: MalteseLayout = loadLayout()): DecodeResult {
  const rest = (1 - SURE) / (N_COLOURS - 1);
  const cellP = new Float64Array(N_CELLS * 6).fill(rest);
  obs.cells.forEach((c, i) => (cellP[i * 6 + c] = SURE));
  const gcP = new Float64Array(N_GEARS * 6).fill(rest);
  obs.gearColour.forEach((c, i) => (gcP[i * 6 + c] = SURE));
  const gqP = new Float64Array(N_GEARS * 4).fill((1 - SURE) / 3);
  obs.gearQuarter.forEach((q, i) => (gqP[i * 4 + q] = SURE));
  return decodeProbs(cellP, gcP, gqP, layout, true);
}
