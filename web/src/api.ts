/** Talking to the local Python server (scanner/server.py): every puzzle's endpoints are under api/<puzzle id>/. */

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

const NO_SERVER = 'The scanner server is not answering. Start it in the Cube_Scanner folder with:  python -m scanner serve  (then reload this page).';

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`api/${path}`, init);
  } catch {
    throw new ApiError(NO_SERVER, 0);
  }
  if (res.status === 502 || res.status === 504) throw new ApiError(NO_SERVER, res.status);
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const d = body?.detail;
    throw new ApiError(typeof d === 'string' ? d : Array.isArray(d) ? d.map((x) => x.msg ?? JSON.stringify(x)).join('; ') : `The server answered ${res.status}.`, res.status);
  }
  return body as T;
}

const json = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export interface PuzzleHealth {
  readonly solver: { readonly state: 'not-loaded' | 'loading' | 'ready' | 'missing' | 'error'; readonly detail: string };
  readonly vision: { readonly locator: boolean; readonly reader: boolean; readonly loaded: boolean; readonly device: string | null };
}

export interface Health {
  readonly version: string;
  readonly puzzles: Readonly<Record<string, PuzzleHealth>>;
}

export interface Located {
  readonly width: number;
  readonly height: number;
  /** The face's keypoints as fractions of the picture. */
  readonly quad: number[][];
  readonly confidence: number;
  readonly preview?: string;
}

/** A live webcam frame checked by the networks: a quick reading (null when no face was found). */
export interface Checked extends Located {
  readonly reading: { readonly unsure: number; readonly cellTurns?: number[][]; readonly labels?: number[] } | null;
}

export const health = () => call<Health>('health');

export function puzzleApi(id: string) {
  const form = (fields: Record<string, Blob | [Blob, string] | string>) => {
    const f = new FormData();
    for (const [k, v] of Object.entries(fields)) Array.isArray(v) ? f.append(k, v[0], v[1]) : f.append(k, v);
    return { method: 'POST', body: f };
  };
  return {
    health: () => call<PuzzleHealth>(`${id}/health`),
    loadVision: () => call<unknown>(`${id}/vision/load`, { method: 'POST' }),
    locate: (photo: Blob, name: string) => call<Located>(`${id}/vision/locate`, form({ photo: [photo, name] })),
    /** A live check is worthless late: give up on one that hangs (the page sends the next frame). */
    check: (frame: Blob) => call<Checked>(`${id}/vision/check`, { ...form({ photo: [frame, 'frame.jpg'] }), signal: AbortSignal.timeout(3000) }),
    scan(photos: { blob: Blob; name: string; quad?: number[][] }[], colours?: readonly number[]): Promise<unknown> {
      const f = new FormData();
      for (const p of photos) f.append('photos', p.blob, p.name);
      f.append('quads', JSON.stringify(photos.map((p) => p.quad ?? null)));
      if (colours) f.append('colours', JSON.stringify(colours));
      return call(`${id}/vision/scan`, { method: 'POST', body: f });
    },
    /** POST a JSON body to one of the puzzle's endpoints (decode, solve, from-…). */
    post: <T>(path: string, body: unknown) => call<T>(`${id}/${path}`, json(body)),
  };
}

export type PuzzleApi = ReturnType<typeof puzzleApi>;
