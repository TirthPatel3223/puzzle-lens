import { ApiError, call, json, puzzleApi } from '../api';
import type { ColoursInfo } from '../palette';

/** The Curvy Copter Plus's endpoints (api/curvy-copter-plus/…, scanner/puzzles/curvy/api.py). */

export { ApiError };

export const ID = 'curvy-copter-plus';

export interface Problem {
  readonly code: string;
  readonly message: string;
  /** Positions (0-695) involved. */
  readonly positions: number[];
}

export interface Correction {
  readonly position: number;
  readonly read: number;
  readonly decoded: number;
  readonly probability: number;
}

export interface CurvyDecode {
  /** The pose of every piece (the solver's pose ids), or null when no packing fits. */
  readonly poses: number[] | null;
  /** What that state shows: per position a colour 0-5 or 6 (no sticker). */
  readonly observation: number[] | null;
  readonly legal: boolean;
  readonly problems: Problem[];
  readonly corrections: Correction[];
  readonly confidence: number[];
  readonly loglik: number;
  readonly repairs: string[];
  /** Every piece flush in the cube's outline. */
  readonly cubeShape: boolean;
  /** How legality was established: "twists" (cube shape), "shape walk" (the solver), or "" (a jumbled state not yet checked). */
  readonly checked: string;
}

export interface ScanPosition {
  readonly position: number;
  /** Where it appears in the flattened photo, as fractions. */
  readonly x: number;
  readonly y: number;
  /** Flat on the face (else tilted out of it by a jumble). */
  readonly flat: boolean;
  /** What the reader saw there (0-5 colour, 6 no sticker, 7 hidden) and how sure it was. */
  readonly read: number;
  readonly prob: number;
}

export interface ScanPhoto {
  readonly shot: number;
  readonly name: string;
  /** The face this photo shows (U D F B R L) and its index, which is also its solved colour. */
  readonly face: string;
  readonly faceIndex: number;
  /** Quarter turns the photo was held off the face's own way up. */
  readonly turn: number;
  readonly quad: number[][];
  readonly locateConfidence: number;
  /** The face flattened (JPEG data URL), its own way up. */
  readonly flat: string;
  readonly positions: ScanPosition[];
}

export interface CurvyScan {
  readonly id: string;
  readonly seconds: number;
  readonly decode: CurvyDecode;
  readonly margin: number | null;
  readonly doubtful: boolean;
  readonly read: number[];
  readonly readProb: number[];
  readonly colours: ColoursInfo;
  readonly alternatives: ColoursInfo[];
  readonly photos: ScanPhoto[];
}

export interface SolutionMove {
  /** The solver's turn id. */
  readonly turn: number;
  /** As written: "UF" (a half turn), "UF+" / "UF-" (to the next jumble stop clockwise / anticlockwise). */
  readonly token: string;
  readonly edge: string;
  /** Degrees, right-handed about the edge's outward axis, and its exact cosine and sine. */
  readonly angle: number;
  readonly cos: number;
  readonly sin: number;
}

export interface CurvySolution {
  readonly word: string;
  readonly moves: SolutionMove[];
  readonly turns: number;
  /** Moves of the walk back to the cube shape (the first part). */
  readonly shapeMoves: number;
  readonly seconds: number;
  readonly verified: boolean;
  readonly source: string;
}

export interface CurvyCheck {
  readonly reachable: boolean;
  readonly walk: number | null;
  readonly twists: boolean | null;
  readonly legal: boolean;
}

const base = puzzleApi(ID);
const p = (path: string) => `${ID}/${path}`;

export const api = {
  ...base,
  decode: (observation: number[]) => call<CurvyDecode>(p('decode'), json({ observation })),
  fromPoses: (poses: number[]) => call<{ poses: number[]; observation: number[]; cubeShape: boolean; outOfShape: number }>(p('from-poses'), json({ poses })),
  checkState: (poses: number[]) => call<CurvyCheck>(p('check'), json({ poses })),
  solve: (poses: number[]) => call<CurvySolution>(p('solve'), json({ poses })),
  scan: (photos: { blob: Blob; name: string }[], quads?: (number[][] | null)[], colours?: readonly number[]) => base.scan<CurvyScan>(photos, quads, colours),
  confirm: (id: string, observation: number[], source: 'checked' | 'known-scramble', colours?: readonly number[]) =>
    base.confirm(id, { observation, source, colours: colours ?? null }),
};
