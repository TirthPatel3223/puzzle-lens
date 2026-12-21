import { ApiError, type Checked, type DownloadProgress, type Health, type PuzzleApi, type PuzzleHealth, health } from './api';
import { type ColoursInfo, Palette } from './palette';
import type { Mat3, Vec3 } from './vendor/puzzle/vec';
import type { ViewPreset } from './vendor/render/scene';
import { type Badge, type Look, PuzzleView, type Tween } from './view3d';

/**
 * The app: one page for every puzzle, chosen in a drop-down. Three steps (Photos, Check, Solve) are shared;
 * what differs between puzzles is in its Driver (src/puzzles/<puzzle>.ts): how its photos are read into
 * values the person can fix, how those values are decoded, and how its moves are shown.
 */

export type Step = 'photos' | 'check' | 'solve';
const STEPS: readonly [Step, string][] = [['photos', 'Photos'], ['check', 'Check'], ['solve', 'Solve']];

/** One photo waiting to be scanned. */
export interface Shot {
  readonly id: number;
  readonly blob: Blob;
  readonly name: string;
  readonly localUrl: string | null;
  status: 'locating' | 'ready' | 'error';
  preview?: string;
  width?: number;
  height?: number;
  quad?: number[][];
  confidence?: number;
  error?: string;
  /** For a webcam photo: what the live check read (to tell when the same face is shown again). */
  readonly signature?: unknown;
}

/** One place on a face card the person can fix: a sticker (or a gear, with its turn). */
export interface Mark {
  /** Index of its value in Reading.values (and of its quarter turn, for a gear). */
  readonly i: number;
  readonly q?: number;
  /** Where it is on the card's picture, as fractions (y down), and its size. */
  readonly x: number;
  readonly y: number;
  readonly r: number;
  readonly diamond?: boolean;
  readonly label: string;
  /** It may hold no sticker. */
  readonly empty?: boolean;
  /** What the camera read here (a colour, EMPTY for none, 7 for hidden) and how sure it was. */
  readonly read?: number;
  readonly readProb?: number;
  /** A gear: which way its long teeth point after q quarter turns (x right, y up). */
  readonly dir?: (q: number) => readonly [number, number];
}

export interface FaceCard {
  readonly title: string;
  readonly file?: string;
  readonly photo: string;
  readonly chip: { readonly text: string; readonly colour: number };
  /** The face of the 3D model it shows (index into the driver's faces). */
  readonly face: number;
  readonly marks: readonly Mark[];
}

/** What the Check step shows: values the person can fix, laid out on face cards (none for a typed state). */
export interface Reading {
  readonly values: number[];
  readonly cards: readonly FaceCard[];
  readonly scan?: { readonly seconds: number; readonly colours: ColoursInfo; readonly alternatives: readonly ColoursInfo[]; readonly doubtful: boolean };
}

/** The decoder's verdict on the values. */
export interface Decoded {
  readonly verdict: { readonly kind: 'good' | 'note' | 'bad'; readonly text: string };
  /** Can it be solved? */
  readonly solvable: boolean;
  readonly problems: readonly { readonly message: string; readonly values: readonly number[] }[];
  /** Values the decoder changed from what the camera read, and how sure it was of each value. */
  readonly changed: readonly number[];
  readonly confidence?: readonly number[];
  /** The piece matrices to show (null: no arrangement of real pieces fits), and the state as text. */
  readonly matrices: readonly Mat3[] | null;
  readonly text: string;
  /** What the solver is given (also the key to its answer). */
  readonly solverInput: unknown;
}

/** A solution, ready to follow on the 3D model. */
export interface Solution {
  readonly tokens: readonly string[];
  readonly words: readonly string[];
  /** The pieces' matrices before each move and at the end (tokens.length + 1). */
  readonly frames: readonly (readonly Mat3[])[];
  /** The pieces each move turns. */
  readonly moving: readonly (readonly number[])[];
  readonly solved: boolean;
  readonly summary: string;
  /** How long each move takes at normal speed (ms), and the pieces a move carries along that are lit fainter. */
  readonly ms: readonly number[];
  readonly faint?: readonly (readonly number[])[];
  /** How each move turns its pieces (its axis and angle, or the puzzle's own mechanism). */
  readonly tweens: readonly Tween[];
}

export interface Driver {
  readonly id: string;
  readonly title: string;
  readonly api: PuzzleApi;
  readonly palette: Palette;
  readonly mesh: string;
  readonly look?: Look;
  /** How far out the photo badges float (the cube is ±1). */
  readonly badge: number;
  /** The faces (for badges and face views): outward normal, and up as its photo is shown. Camera presets: corner, face, edge. */
  readonly faces: readonly { readonly normal: Vec3; readonly up?: Vec3 }[];
  readonly views: Record<string, ViewPreset>;
  readonly viewTitles: Readonly<Record<'corner' | 'face' | 'edge', string>>;
  readonly photos: {
    readonly instructions: string;
    readonly markCorner: number;
    readonly markTitle: string;
    readonly maxUnsure: number;
    /** Photos in a scan (default 6, one per face). */
    readonly count?: number;
    /** The located face's side times this is compared with the guide square (default 1: the face is the puzzle's width). */
    readonly faceScale?: number;
    signature(c: Checked): unknown;
    sameAs(c: Checked, taken: readonly unknown[]): number;
  };
  readonly legend: string;
  /** Doubt below this probability. */
  readonly doubt: number;
  /** The value that means "no sticker here" (default 6), and what the camera read for a hidden sticker (default 7). */
  readonly empty?: number;
  /** The 3D model's label of face i (default: its colour's initial; the Megaminx, whose colours share initials: its name). */
  readonly faceBadge?: (face: number) => string;
  readonly hidden?: number;
  fromScan(scan: unknown): { reading: Reading; decoded: Decoded };
  decode(values: readonly number[], reading: Reading): Promise<Decoded>;
  /** Typing a state in instead of scanning. */
  readonly typed: { readonly title: string; readonly note: string; readonly placeholder: string; load(text: string): Promise<{ reading: Reading; decoded: Decoded }> };
  solve(decoded: Decoded): Promise<Solution>;
  /** How to hold the puzzle while following a solution (HTML), the camera presets and badges for it. */
  hold(): { html: string; view: string; views?: Record<string, ViewPreset>; badges: readonly Badge[] };
}

/** The puzzle being worked on: its reading, the person's edits, the verdict and the solution. */
export class Session {
  reading: Reading | null = null;
  original: number[] = [];
  decoded: Decoded | null = null;
  solution: { key: string; value: Solution } | null = null;
  private viewCache: PuzzleView | null = null;
  constructor(readonly driver: Driver) {}

  get view(): PuzzleView {
    this.viewCache ??= new PuzzleView(this.driver.mesh, this.driver.views, this.driver.palette, this.driver.look);
    return this.viewCache;
  }

  set(reading: Reading, decoded: Decoded): void {
    this.driver.palette.set(reading.scan?.colours.paint);
    this.reading = reading;
    this.original = reading.values.slice();
    this.decoded = decoded;
    this.solution = null;
  }
}

export interface Screen {
  enter(app: App): void;
  leave?(): void;
}

/** A puzzle's files on this device: not known yet, to download, downloading, kept here and its networks starting,
 * ready (the networks run), or a download or start that failed. */
export interface PuzzleFiles {
  state: 'checking' | 'missing' | 'downloading' | 'starting' | 'ready' | 'error';
  done: number;
  total: number;
  /** When this download started, and how much was there then (for its speed). */
  startedAt?: number;
  startedWith?: number;
  error?: string;
}

let nextShotId = 1;
export const newShotId = () => nextShotId++;

export class App {
  step: Step = 'photos';
  shots: Shot[] = [];
  health: Health | null = null;
  ses: Session;
  readonly work = document.getElementById('work')!;
  readonly panel = document.getElementById('panel')!;
  private readonly stepsEl = document.getElementById('steps')!;
  private readonly toastEl = document.getElementById('toast')!;
  private readonly sessions: Session[];
  private current: Screen | null = null;
  private toastTimer = 0;
  private readonly filesById = new Map<string, PuzzleFiles>();

  constructor(drivers: readonly Driver[], private readonly screens: Record<Step, Screen>) {
    this.sessions = drivers.map((d) => new Session(d));
    const wanted = new URLSearchParams(location.search).get('puzzle') ?? localStorage.getItem('scanner-puzzle');
    this.ses = this.sessions.find((s) => s.driver.id === wanted) ?? this.sessions[0];
    this.stepsEl.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-step]');
      if (b && !b.disabled) this.go(b.dataset.step as Step);
    });
    document.title = `Puzzle Lens · ${this.ses.driver.title}`;
  }

  get driver(): Driver {
    return this.ses.driver;
  }

  /** Switch puzzles: the photos are dropped; each puzzle keeps its own reading. */
  setPuzzle(id: string): void {
    const next = this.sessions.find((s) => s.driver.id === id);
    if (!next || next === this.ses) return;
    this.current?.leave?.();
    this.current = null;
    this.clearShots();
    this.ses = next;
    localStorage.setItem('scanner-puzzle', id);
    const url = new URL(location.href);
    url.searchParams.set('puzzle', id);
    history.replaceState(null, '', url);
    document.title = `Puzzle Lens · ${next.driver.title}`;
    this.go('photos');
    void this.checkFiles();
  }

  clearShots(): void {
    this.shots.forEach((s) => s.localUrl && URL.revokeObjectURL(s.localUrl));
    this.shots = [];
  }

  canGo(step: Step): boolean {
    return step === 'photos' || (step === 'check' ? !!this.ses.reading : !!this.ses.decoded?.solvable);
  }

  go(step: Step): void {
    if (!this.canGo(step)) return;
    this.current?.leave?.();
    this.step = step;
    this.work.replaceChildren();
    this.panel.replaceChildren(this.header());
    this.work.dataset.step = step;
    this.panel.scrollTop = 0;
    this.current = this.screens[step];
    this.current.enter(this);
    this.renderSteps();
  }

  renderSteps(): void {
    this.stepsEl.replaceChildren(
      ...STEPS.map(([id, label], i) => {
        const b = button(`<span class="steps__n">${i + 1}</span>${label}`, 'steps__tab', () => {});
        b.dataset.step = id;
        b.disabled = !this.canGo(id);
        if (id === this.step) b.setAttribute('aria-current', 'step');
        return b;
      }),
    );
  }

  toast(message: string, kind: 'info' | 'error' | 'good' = 'info', ms = 5200): void {
    this.toastEl.textContent = message;
    this.toastEl.className = `toast toast--${kind}`;
    this.toastEl.hidden = false;
    clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => (this.toastEl.hidden = true), ms);
  }

  error(err: unknown): void {
    this.toast(err instanceof ApiError || err instanceof Error ? err.message : String(err), 'error', 9000);
  }

  /** The panel's header: the app's name and the puzzle drop-down. */
  header(): HTMLElement {
    const head = h('header', 'panel__header', '<p class="eyebrow eyebrow--brand">Puzzle Lens</p>');
    const select = document.createElement('select');
    select.className = 'puzzle-select';
    select.setAttribute('aria-label', 'Puzzle');
    for (const s of this.sessions) select.add(new Option(s.driver.title, s.driver.id, false, s === this.ses));
    select.addEventListener('change', () => {
      if (this.shots.length && !confirm(`Switch puzzles? The photos taken so far are dropped.`)) {
        select.value = this.driver.id;
        return;
      }
      this.setPuzzle(select.value);
    });
    head.append(select);
    return head;
  }

  puzzleHealth(): PuzzleHealth | null {
    return this.health?.puzzles[this.driver.id] ?? null;
  }

  /** A line at the bottom of the panel: the networks and the solver run in this browser; how far they have loaded. */
  serverLine(): HTMLElement {
    const p = h('p', 'about server-line');
    const ph = this.puzzleHealth();
    if (!ph) p.textContent = 'Loading…';
    else {
      const v = ph.vision;
      const f = this.files();
      const vision = v.error ? 'the networks failed to load'
        : v.loaded ? `photos are read in this browser (${v.device ?? 'ready'})`
        : f.state === 'ready' ? 'the networks are in this browser' : 'the networks run in this browser once downloaded';
      const solver = {
        'not-loaded': 'the solver loads here on the first solve', loading: 'the solver is loading', ready: 'the solver is ready, here too',
        missing: 'the solver is not installed (web/public/solver)', error: 'the solver failed to load',
      }[ph.solver.state];
      p.textContent = `${vision[0].toUpperCase()}${vision.slice(1)}; ${solver}.`;
    }
    return p;
  }

  async refreshHealth(): Promise<Health | null> {
    try {
      this.health = await health();
    } catch {
      this.health = null;
    }
    document.querySelectorAll('.server-line').forEach((el) => el.replaceWith(this.serverLine()));
    return this.health;
  }

  /** This puzzle's files (or another's). */
  files(id = this.driver.id): PuzzleFiles {
    let f = this.filesById.get(id);
    if (!f) this.filesById.set(id, (f = { state: 'checking', done: 0, total: 0 }));
    return f;
  }

  private filesChanged(id: string): void {
    document.dispatchEvent(new CustomEvent('files-changed', { detail: id }));
    document.querySelectorAll('.server-line').forEach((el) => el.replaceWith(this.serverLine()));
  }

  /** Does this browser have the puzzle's files? If it does, its networks are started at once. */
  async checkFiles(): Promise<void> {
    const d = this.driver, f = this.files(d.id);
    if (f.state !== 'checking' && f.state !== 'missing' && f.state !== 'error') return;
    try {
      const s = await d.api.files();
      Object.assign(f, { state: s.have >= s.total ? 'starting' : 'missing', done: s.have, total: s.total, error: undefined });
    } catch (err) {
      Object.assign(f, { state: 'error', error: err instanceof Error ? err.message : String(err) });
    }
    this.filesChanged(d.id);
    if (this.files(d.id).state === 'starting') await this.start(d);
  }

  /** Download this puzzle's networks and solver files (the visitor asked to). */
  async downloadFiles(): Promise<void> {
    const d = this.driver, f = this.files(d.id);
    if (f.state !== 'missing' && f.state !== 'error') return;
    Object.assign(f, { state: 'downloading', startedAt: performance.now(), startedWith: f.done, error: undefined });
    this.filesChanged(d.id);
    let shown = 0;
    const onProgress = (e: Event) => {
      const p = (e as CustomEvent<DownloadProgress>).detail;
      if (p.puzzle !== d.id) return;
      f.done = p.done;
      f.total = p.total;
      const now = performance.now();
      if (now - shown > 100 || p.done >= p.total) {
        shown = now;
        this.filesChanged(d.id);
      }
    };
    document.addEventListener('download-progress', onProgress);
    try {
      const s = await d.api.download();
      Object.assign(f, { state: 'starting', done: s.have, total: s.total });
    } catch (err) {
      Object.assign(f, { state: 'error', error: err instanceof Error ? err.message : String(err) });
    } finally {
      document.removeEventListener('download-progress', onProgress);
      this.filesChanged(d.id);
    }
    if (this.files(d.id).state === 'starting') await this.start(d);
  }

  /** Delete this puzzle's files from this browser (the visitor asked to): it shows its download button again. */
  async removeFiles(): Promise<void> {
    const d = this.driver, f = this.files(d.id);
    if (f.state !== 'ready' && f.state !== 'error' && f.state !== 'missing') return;
    try {
      const s = await d.api.forgetFiles();
      Object.assign(f, { state: 'missing', done: s.have, total: s.total, error: undefined });
      this.toast(`The networks for ${d.title} were removed from this browser.`, 'info');
    } catch (err) {
      this.error(err);
    }
    this.filesChanged(d.id);
  }

  /** Start the puzzle's networks from the downloaded files (and ONNX Runtime's own WebAssembly): photos are taken once
   * they run, so the first one is read at once. */
  private async start(d: Driver): Promise<void> {
    const f = this.files(d.id);
    try {
      await d.api.loadVision();
      f.state = 'ready';
    } catch (err) {
      Object.assign(f, { state: 'error', error: `The networks could not be started: ${err instanceof Error ? err.message : String(err)}` });
    }
    this.filesChanged(d.id);
    void this.refreshHealth();
  }
}

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, html?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}

export function button(label: string, cls: string, onClick: () => void, title?: string): HTMLButtonElement {
  const b = h('button', cls, label);
  b.type = 'button';
  if (title) b.title = title;
  b.addEventListener('click', onClick);
  return b;
}

export function card(title?: string): HTMLElement {
  const c = h('section', 'card');
  if (title) c.append(h('p', 'eyebrow', title));
  return c;
}

/** The camera presets as one segmented control; `set(null)` unlights them (something else turned the model). */
export function viewButtons(d: Driver, onPick: (view: string) => void): { el: HTMLElement; set(view: string | null): void } {
  const el = h('div', 'seg');
  const set = (view: string | null) => el.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.classList.toggle('is-on', b.dataset.view === view));
  for (const [view, label] of [['corner', 'Corner'], ['face', 'Face-on'], ['edge', 'Edge']] as const) {
    const b = button(label, '', () => {
      onPick(view);
      set(view);
    }, d.palette.say(d.viewTitles[view]));
    b.dataset.view = view;
    el.append(b);
  }
  return { el, set };
}

export function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
}

export function copy(app: App, text: string, what: string): void {
  void navigator.clipboard.writeText(text).then(() => app.toast(`${what} is on the clipboard.`, 'good'), () => app.toast('Copying was blocked by the browser.', 'error'));
}


