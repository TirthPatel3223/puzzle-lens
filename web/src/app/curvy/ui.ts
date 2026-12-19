import { TIMING } from '../../vendor/curvy/config';
import { type AppliedTurn, formatTurn } from '../../vendor/curvy/notation';
import type { CurvyState } from '../../vendor/curvy/state';
import { mulberry32 } from '../../vendor/puzzle/rng';
import type { Checked, PuzzleHealth } from '../api';
import { type App, type PhotoProtocol, type PuzzleUI, type Shot, button, card, escapeHtml, h, statusWords } from '../app';
import { ApiError, type CurvyDecode, type CurvyScan, type CurvySolution, ID, api } from './api';
import { CurvyCheck } from './check';
import { CurvyState as State, LAYOUT, MODEL, PALETTE, linesOf, practiceScramble } from './model';
import { CurvySolve } from './solve';
import { CurvyView } from './view3d';

/** A practice round: the puzzle was scrambled from solved with these moves, so its state is known. */
export interface CurvyPractice {
  readonly turns: AppliedTurn[];
  readonly truth: CurvyState;
  readonly poses: number[];
}

/** Everything the Curvy Copter Plus's steps share. */
export class CurvySession {
  practice: CurvyPractice | null = null;
  scan: CurvyScan | null = null;
  shots: Shot[] = [];
  /** The puzzle being checked: per position a colour 0-5 or 6 (no sticker). */
  obs: number[] | null = null;
  original: number[] | null = null;
  decode: CurvyDecode | null = null;
  source: 'scan' | 'state' | null = null;
  solution: { info: CurvySolution; moves: AppliedTurn[]; forState: string } | null = null;
  kept = false;
  private view3d: CurvyView | null = null;

  get view(): CurvyView {
    this.view3d ??= new CurvyView();
    return this.view3d;
  }

  setPuzzle(obs: number[], decode: CurvyDecode, source: 'scan' | 'state'): void {
    PALETTE.set(source === 'scan' ? this.scan?.colours?.paint : null);
    this.obs = obs.slice();
    this.original = obs.slice();
    this.decode = decode;
    this.source = source;
    this.solution = null;
    this.kept = false;
  }

  reset(): void {
    PALETTE.set(null);
    this.practice = null;
    this.scan = null;
    this.shots = [];
    this.obs = null;
    this.original = null;
    this.decode = null;
    this.source = null;
    this.solution = null;
    this.kept = false;
  }
}

/** A face shown again: at least this many of its 160 face positions read the same (in any of its four turns' frames). */
const SAME_FACE = 150;

const photos: PhotoProtocol = {
  count: 6,
  instructions: `
    <ol class="steps-list">
      <li><b>One photo of each face, straight on</b>, whatever shape the puzzle is in. Square the camera to the face as the edges frame it: the four edge pieces around it stay where they are, even jumbled.</li>
      <li><b>Pieces that stick out are fine.</b> A sticker a jumble has tilted out of a face is read at an angle, in this photo or the next face's.</li>
      <li><b>Any order, any way up.</b> The scanner works out which face each photo shows from the edges' colours.</li>
      <li><b>Even light</b>, no strong glare, and fingers off the face.</li>
    </ol>`,
  hint: 'Six faces, straight on, any order, any way up, any shape: the scanner works out which face is which.',
  readLabel: 'Read the puzzle',
  markCorner: 0,
  markTitle: 'The face\u2019s edge midpoints (the scanner squares the photo to them)',
  maxUnsure: 12,
  locate: (blob, name) => api.locate(blob, name),
  check: (frame) => api.check(frame),
  signature: (c: Checked) => c.reading?.labels,
  sameAs: (c: Checked, taken) => {
    const labels = c.reading?.labels;
    if (!labels) return -1;
    return taken.findIndex((t) => Array.isArray(t) && t.length === labels.length && t.filter((v, i) => v === labels[i]).length >= SAME_FACE);
  },
  loadVision: () => api.loadVision(),
};

export class CurvyUI implements PuzzleUI {
  readonly id = ID;
  readonly title = 'Curvy Copter Plus';
  readonly tagline = 'Six face-on photos to a checked 3D model to a solution, jumbled or not.';
  readonly photos = photos;
  readonly session = new CurvySession();
  readonly check = new CurvyCheck(this.session, (app, paint) => this.read(app, this.session.shots, paint));
  readonly solve = new CurvySolve(this.session);

  canGo(step: 'check' | 'solve'): boolean {
    const s = this.session;
    if (step === 'check') return s.obs !== null;
    return !!s.decode?.legal && !!s.decode.poses;
  }

  reset(): void {
    this.session.reset();
  }

  statusLine(hl: PuzzleHealth): string {
    const w = statusWords(hl);
    return `${w.vision}, ${w.solver}. Labelled real scans kept: ${hl.labelledScans}.`;
  }

  async read(app: App, shots: Shot[], colours?: readonly number[]): Promise<void> {
    const scan = await api.scan(shots.map((s) => ({ blob: s.blob, name: s.name })), shots.map((s) => s.quad ?? null), colours);
    const obs = scan.decode.observation;
    if (!obs) throw new ApiError('The photos could not be put together into a puzzle.', 422);
    this.session.scan = scan;
    this.session.shots = shots.slice();
    this.session.setPuzzle(obs, scan.decode, 'scan');
    app.go('check');
  }

  photoCards(app: App, rebuild: () => void): HTMLElement[] {
    return [this.practiceCard(rebuild), this.stateCard(app)];
  }

  private practiceCard(rebuild: () => void): HTMLElement {
    const s = this.session;
    const c = card('Practice with a known scramble');
    const p = s.practice;
    if (!p) {
      c.append(
        h('p', 'mode-note', 'Scramble the puzzle with moves the app gives you. The app then knows the exact state, so it can show how well the scan did, and the photos become labelled data for training the scanner on real pictures.'),
      );
      const row = h('div', 'actions');
      const give = (jumbled: boolean) => () => {
        const r = practiceScramble(mulberry32((Math.random() * 2 ** 32) >>> 0), jumbled);
        s.practice = r;
        rebuild();
      };
      row.append(button('A jumbled scramble', 'btn btn--ghost', give(true)), button('One that stays a cube', 'btn btn--ghost', give(false)));
      c.append(row);
      return c;
    }
    c.append(
      h('p', 'mode-note', PALETTE.say('Start from a solved puzzle, <b>white on top, green in front</b>, and do these moves. <b>UF</b> turns the edge between the top and front faces half a turn; <b>UF+</b> / <b>UF-</b> turn it clockwise / anticlockwise (looking at the edge) to its next stop.')),
    );
    const text = h('code', 'scramble__text');
    text.innerHTML = linesOf(p.turns.map(formatTurn)).map(escapeHtml).join('<br>');
    c.append(text);
    const box = h('div', 'cube-box cube-box--small');
    c.append(box);
    const view = s.view;
    view.mount(box);
    view.setBadges([]);
    view.showLabels(true);
    view.show(p.truth);
    view.setView('corner', false);
    const row = h('div', 'actions');
    row.append(
      button('Play it on the model', 'btn btn--ghost', () => {
        view.show(State.solved(MODEL));
        for (const t of p.turns) view.play(t, TIMING.moveMs * 1.6);
      }),
      button('Cancel', 'btn btn--ghost', () => {
        s.practice = null;
        rebuild();
      }),
    );
    c.append(row, h('p', 'hint hint--tight', 'When your puzzle matches the model, take the six photos.'));
    return c;
  }

  private stateCard(app: App): HTMLElement {
    const c = card('Or paste a state');
    c.append(h('p', 'mode-note', `A state as 68 numbers, the pose of every piece in the solver's numbering (Check gives it with “Copy the state”), to check it on the 3D model or solve it.`));
    const area = document.createElement('textarea');
    area.className = 'array-input';
    area.rows = 3;
    area.placeholder = LAYOUT.pieces.map((p) => p.homePose).join(' ');
    area.spellcheck = false;
    const err = h('p', 'alg__error');
    err.hidden = true;
    const row = h('div', 'actions');
    row.append(button('Check it', 'btn btn--ghost', () => void this.fromPoses(app, area.value, err)));
    c.append(area, row, err);
    return c;
  }

  private async fromPoses(app: App, text: string, err: HTMLElement): Promise<void> {
    err.hidden = true;
    try {
      const poses = text.split(/[\s,]+/).filter(Boolean).map((x) => parseInt(x, 10));
      if (poses.length !== LAYOUT.pieces.length || poses.some((x) => !Number.isInteger(x))) throw new Error(`A state is ${LAYOUT.pieces.length} whole numbers.`);
      const r = await api.fromPoses(poses);
      const decode = await api.decode(r.observation);
      this.session.scan = null;
      this.session.setPuzzle(r.observation, decode, 'state');
      app.go('check');
    } catch (e) {
      err.textContent = e instanceof ApiError || e instanceof Error ? e.message : String(e);
      err.hidden = false;
    }
  }
}
