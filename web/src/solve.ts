import { type App, type Screen, type Solution, button, card, copy, escapeHtml, h, viewButtons } from './app';
import { ApiError } from './api';
import { type Tween, quat } from './view3d';

const SPEEDS = [0.25, 0.5, 1, 1.5, 2, 3];
const icon = (d: string) => `<svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor" aria-hidden="true"><path d="${d}"/></svg>`;

/** Step 3: solve the checked puzzle, then follow the solution move by move on the 3D model. */
export class SolveScreen implements Screen {
  private app!: App;
  private sol: Solution | null = null;
  private index = 0;
  private playing = false;
  private speed = 2;
  private alive = false;
  private moveCard!: HTMLElement;
  private listCard!: HTMLElement;
  private overlay!: HTMLElement;

  enter(app: App): void {
    this.app = app;
    this.alive = true;
    this.playing = false;
    this.sol = null;
    const ses = app.ses;
    const box = h('div', 'cube-box cube-box--big');
    this.overlay = h('div', 'now-move');
    box.append(this.overlay);
    app.work.append(h('div', 'solve'));
    app.work.firstElementChild!.append(box);

    const hold = ses.driver.hold();
    const holdCard = card('Hold the puzzle like this');
    holdCard.append(h('div', 'mode-note', ses.driver.palette.say(hold.html)));
    const seg = viewButtons(ses.driver, (v) => ses.view.setView(v));
    const back = h('div', 'actions');
    back.append(button('Back to the check', 'btn btn--ghost btn--sm', () => app.go('check')));
    holdCard.append(seg.el, back);
    this.moveCard = card('Solution');
    this.listCard = card();
    this.listCard.hidden = true;
    app.panel.append(holdCard, this.moveCard, this.listCard, app.serverLine());

    ses.view.mount(box);
    for (const [k, v] of Object.entries(hold.views ?? ses.driver.views)) ses.view.defineView(k, v);
    ses.view.setBadges(hold.badges);
    ses.view.show(ses.decoded!.matrices!);
    ses.view.setView(hold.view, false);
    document.addEventListener('keydown', this.onKey);
    const key = JSON.stringify(ses.decoded!.solverInput);
    if (ses.solution?.key === key) this.begin(ses.solution.value);
    else void this.solve(key);
  }

  leave(): void {
    this.alive = false;
    this.playing = false;
    document.removeEventListener('keydown', this.onKey);
    this.app.ses.view.highlight([]);
  }

  private say(html: string): void {
    this.moveCard.replaceChildren(h('p', 'eyebrow', 'Solution'), h('p', 'status', html));
    this.overlay.innerHTML = `<span class="now-move__words">${html}</span>`;
  }

  private async solve(key: string): Promise<void> {
    const ses = this.app.ses;
    try {
      const t0 = performance.now();
      // The solver runs in this browser and loads on first use: say what it is at and how long it has been at it.
      let step = 'Searching for a solution';
      const onStep = (e: Event) => (step = String((e as CustomEvent).detail));
      const show = () => this.say(`<span class="spinner"></span> ${escapeHtml(step)}… ${Math.round((performance.now() - t0) / 1000)} s`);
      const ticker = setInterval(show, 1000);
      document.addEventListener('scan-progress', onStep);
      this.say('<span class="spinner"></span> Searching for a solution…');
      let sol: Solution;
      try {
        sol = await ses.driver.solve(ses.decoded!);
      } finally {
        clearInterval(ticker);
        document.removeEventListener('scan-progress', onStep);
      }
      if (!this.alive || this.app.ses !== ses) return;
      if (!sol.solved) this.app.toast('Careful: the solution does not solve the 3D model. Please report this scan.', 'error', 12000);
      ses.solution = { key, value: sol };
      this.begin(sol);
      void this.app.refreshHealth();
    } catch (err) {
      if (!this.alive) return;
      const msg = err instanceof ApiError || err instanceof Error ? err.message : String(err);
      this.say(`<span class="t-problem">${escapeHtml(msg)}</span>`);
      this.moveCard.append(button('Try again', 'btn btn--ghost', () => void this.solve(key)));
    }
  }

  private begin(sol: Solution): void {
    this.sol = sol;
    this.index = 0;
    const c = this.moveCard;
    c.replaceChildren(h('p', 'eyebrow', 'Follow along'), h('div', 'move-now'), h('div', 'progress', '<div class="progress__bar"></div>'));
    const player = h('div', 'player');
    player.append(
      button(icon('M6 5h2v14H6zM20 5v14L9 12z'), 'btn btn--ghost btn--icon', () => this.jump(0), 'Back to the start (Home)'),
      button(icon('M17 5v14L6 12z'), 'btn btn--ghost btn--icon', () => this.prev(), 'Undo the last move (←)'),
      button('', 'btn btn--pill btn--play', () => this.togglePlay(), 'Play / pause (P)'),
      button(icon('M7 5v14l11-7z'), 'btn btn--ghost btn--icon', () => ((this.playing = false), this.next()), 'Next move (→ or Space)'),
      button(icon('M4 5v14l11-7zM16 5h2v14h-2z'), 'btn btn--ghost btn--icon', () => this.jump(sol.tokens.length), 'To the end (End)'),
    );
    const speed = h('label', 'range', `<span>Speed</span><input type="range" min="0" max="${SPEEDS.length - 1}" value="${this.speed}"><span>${SPEEDS[this.speed]}×</span>`);
    const input = speed.querySelector('input')!;
    input.addEventListener('input', () => {
      this.speed = +input.value;
      speed.lastElementChild!.textContent = `${SPEEDS[this.speed]}×`;
    });
    c.append(player, speed, h('p', 'hint', 'Keys: <kbd>→</kbd> or <kbd>Space</kbd> next, <kbd>←</kbd> back, <kbd>P</kbd> play / pause.'));

    const l = this.listCard;
    l.hidden = false;
    l.replaceChildren(h('p', 'eyebrow', `All moves (${sol.tokens.length})`), h('p', 'mode-note', escapeHtml(sol.summary)));
    const list = h('div', 'move-list');
    sol.tokens.forEach((t, k) => {
      const b = button(escapeHtml(t), 'move-tok', () => this.jump(k), `Go to move ${k + 1}`);
      b.dataset.k = String(k);
      list.append(b);
    });
    const row = h('div', 'actions');
    row.append(
      button('Copy the moves', 'btn btn--ghost btn--sm', () => copy(this.app, sol.tokens.join(' '), 'The solution')),
      button('Scan another', 'btn btn--ghost btn--sm', () => {
        this.app.clearShots();
        this.app.go('photos');
      }),
    );
    l.append(list, row);
    this.app.ses.view.show(sol.frames[0]);
    this.refresh();
  }


  private animate(from: number, to: number): void {
    const s = this.sol!;
    const k = Math.min(from, to);
    const tween = s.tweens[k];
    // Undoing a move plays it backwards: from the earlier orientation, at 1 - t.
    const earlier = s.frames[k].map(quat);
    const back: Tween = (p, t, _later, out) => tween(p, 1 - t, earlier[p], out);
    this.app.ses.view.play(s.frames[from], s.frames[to], s.moving[k], s.ms[k] / SPEEDS[this.speed], to < from ? back : tween, () => this.afterMove());
  }

  private next(): void {
    if (!this.sol || this.index >= this.sol.tokens.length) return;
    this.animate(this.index, this.index + 1);
    this.index++;
    this.refresh();
  }

  private prev(): void {
    if (this.index <= 0) return;
    this.playing = false;
    this.animate(this.index, this.index - 1);
    this.index--;
    this.refresh();
  }

  private jump(k: number): void {
    this.playing = false;
    this.index = Math.max(0, Math.min(this.sol!.tokens.length, k));
    this.app.ses.view.show(this.sol!.frames[this.index]);
    this.refresh();
  }

  private togglePlay(): void {
    if (this.index >= this.sol!.tokens.length) this.jump(0);
    this.playing = !this.playing;
    if (this.playing && !this.app.ses.view.busy) this.next();
    this.refresh();
  }

  private afterMove(): void {
    const view = this.app.ses.view;
    if (!this.alive || view.busy) return;
    if (this.playing) {
      if (this.index < this.sol!.tokens.length) setTimeout(() => this.playing && this.alive && !view.busy && this.next(), 160);
      else this.playing = false;
    }
    this.refresh();
  }

  private onKey = (e: KeyboardEvent) => {
    if (!this.sol || e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) return;
    const act: Record<string, () => void> = {
      ArrowRight: () => ((this.playing = false), this.next()),
      ' ': () => ((this.playing = false), this.next()),
      ArrowLeft: () => this.prev(),
      p: () => this.togglePlay(),
      Home: () => this.jump(0),
      End: () => this.jump(this.sol!.tokens.length),
    };
    const f = act[e.key.length === 1 ? e.key.toLowerCase() : e.key];
    if (f) {
      e.preventDefault();
      f();
    }
  };

  private refresh(): void {
    const s = this.sol!;
    const n = s.tokens.length;
    const i = this.index;
    const pal = this.app.driver.palette;
    const done = i >= n;
    const end = s.solved ? 'Solved' : 'Done';
    const now = this.moveCard.querySelector('.move-now')!;
    now.innerHTML = done
      ? `<span class="move-now__token">${end}</span><span class="move-now__words">All moves done${s.solved ? ': the puzzle is solved' : ''}.</span>`
      : `<span class="move-now__token">${escapeHtml(s.tokens[i])}</span><span class="move-now__words">${pal.say(s.words[i])}</span><span class="move-now__count">Move ${i + 1} of ${n}</span>`;
    this.overlay.innerHTML = done
      ? `<span class="now-move__token">${end}</span>`
      : `<span class="now-move__token">${escapeHtml(s.tokens[i])}</span><span class="now-move__words">${pal.say(s.words[i])}</span><span class="now-move__count">${i + 1} / ${n}</span>`;
    this.moveCard.querySelector<HTMLElement>('.progress__bar')!.style.width = `${(100 * i) / Math.max(1, n)}%`;
    this.moveCard.querySelector('.btn--play')!.innerHTML = this.playing ? `${icon('M6 5h4v14H6zM14 5h4v14h-4z')} Pause` : `${icon('M7 5v14l12-7z')} Play`;
    this.listCard.querySelectorAll<HTMLElement>('.move-tok').forEach((b) => {
      const k = +b.dataset.k!;
      b.classList.toggle('is-done', k < i);
      b.classList.toggle('is-now', k === i);
    });
    if (!this.app.ses.view.busy) {
      const faint = done ? [] : (s.faint?.[i] ?? []);
      this.app.ses.view.highlight(done ? [] : s.moving[i].filter((p) => !faint.includes(p)), faint);
    }
  }
}
