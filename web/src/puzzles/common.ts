import type { Decoded, FaceCard, Mark, Reading } from '../app';
import { ApiError } from '../api';
import type { ColoursInfo } from '../palette';
import type { Mat3 } from '../vendor/puzzle/vec';

/** What the Tangram and Curvy scanners and decoders answer (one value per sticker position, 6 for none). */
export interface PositionDecode {
  readonly observation: number[] | null;
  readonly legal: boolean;
  readonly problems: { readonly message: string; readonly positions: number[] }[];
  readonly corrections: { readonly position: number }[];
  readonly confidence: number[];
}

export interface PositionScan<D extends PositionDecode> {
  readonly seconds: number;
  readonly decode: D;
  readonly doubtful: boolean;
  readonly read: number[];
  readonly colours: ColoursInfo;
  readonly alternatives: ColoursInfo[];
  readonly photos: {
    readonly shot: number;
    readonly name: string;
    readonly faceIndex: number;
    readonly flat: string;
    readonly positions: { position: number; x: number; y: number; flat: boolean; read: number; prob: number }[];
  }[];
}

/** A scan of a puzzle read position by position: its values and face cards. */
export function positionReading<D extends PositionDecode>(scan: PositionScan<D>, chip: (face: number) => string, tilted: string): Reading {
  const cards: FaceCard[] = scan.photos.map((p) => ({
    title: `Photo ${p.shot + 1}`,
    file: p.name,
    photo: p.flat,
    chip: { text: chip(p.faceIndex), colour: p.faceIndex },
    face: p.faceIndex,
    marks: p.positions.map((q): Mark => ({ i: q.position, x: q.x, y: q.y, r: 0.024, diamond: !q.flat, label: q.flat ? 'Sticker flat on this face' : tilted, empty: true, read: q.read, readProb: q.prob })),
  }));
  return { values: (scan.decode.observation ?? scan.read).slice(), cards, scan: { seconds: scan.seconds, colours: scan.colours, alternatives: scan.alternatives, doubtful: scan.doubtful } };
}

/** The common part of a decoder's verdict. */
export function positionDecoded(d: PositionDecode, matrices: readonly Mat3[] | null): Pick<Decoded, 'problems' | 'changed' | 'confidence' | 'matrices'> {
  return {
    problems: d.problems.map((p) => ({ message: p.message, values: p.positions })),
    changed: d.corrections.map((c) => c.position),
    confidence: d.confidence,
    matrices,
  };
}

/** Whole numbers typed in, as many as wanted. */
export function numbers(text: string, n: number, what: string): number[] {
  const v = text.split(/[\s,;[\]]+/).filter(Boolean).map(Number);
  if (v.length !== n || v.some((x) => !Number.isInteger(x))) throw new ApiError(`${what} is ${n} whole numbers; this has ${v.length}.`, 422);
  return v;
}

export const NOT_YET = 'Not yet: the markers in red are part of these problems.';
