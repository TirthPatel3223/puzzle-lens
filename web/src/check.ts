import { type App, type FaceCard, type Mark, type Screen, button, card, copy, escapeHtml, h, viewButtons } from './app';
import { type ColoursInfo, describeLayout } from './palette';
import { readPhotos } from './photos';
import { scale } from './vendor/puzzle/vec';
import { faceView } from './view3d';

const SVG_NS = 'http://www.w3.org/2000/svg';
const svg = (tag: string, attrs: Record<string, string | number>): SVGElement => {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
};

/** Step 2: the faces as read, beside the 3D model. Fix whatever is wrong; each change is decoded again. */
export class CheckScreen implements Screen {
  private app!: App;
  private cardsEl!: HTMLElement;
  private statusEl!: HTMLElement;
  private nextEl!: HTMLElement;
  private seg: ReturnType<typeof viewButtons> | null = null;
  private timer = 0;
  private seq = 0;

  enter(app: App): void {
    this.app = app;
    const { reading } = app.ses;
    const d = app.driver;
    const wrap = h('div', 'check');
    if (reading!.cards.length) {
      wrap.append(
        h('p', 'check__lead', 'Each marker is what the scanner decided for that place. Compare the faces and the 3D model with your puzzle, and select any marker that is wrong to fix it.'),
        h('div', 'legend', `<span><i class="lg lg--doubt"></i>scanner unsure: check it</span><span><i class="lg lg--changed"></i>fixed by the decoder</span><span><i class="lg lg--edited"></i>changed by you</span><span><i class="lg lg--problem"></i>impossible</span>${d.legend}`),
      );
    } else wrap.append(h('p', 'check__lead', 'The state as typed, on the 3D model.'));
    this.cardsEl = h('div', 'face-cards');
    wrap.append(this.cardsEl);
    app.work.append(wrap);

    this.statusEl = card();
    const model = card('3D model');
    const box = h('div', 'cube-box');
    model.append(box);
    this.seg = viewButtons(d, (v) => app.ses.view.setView(v));
    model.append(this.seg.el, h('p', 'hint', reading!.cards.length ? 'Drag to turn the model. The numbers on it are the photos.' : 'Drag to turn the model.'));
    this.nextEl = card('Next');
    app.panel.append(this.statusEl, model, this.nextEl, app.serverLine());
    // The solver's tables load while the state is checked, so the first solve starts sooner.
    void app.driver.api.loadSolver().then(() => app.refreshHealth(), () => app.refreshHealth());

    const view = app.ses.view;
    view.mount(box);
    for (const [k, v] of Object.entries(d.views)) view.defineView(k, v);
    d.faces.forEach((f, i) => view.defineView(`face-${i}`, faceView(f.normal, f.up)));
    // Photo numbers on the faces they show; for a typed state, each face's solved colour.
    view.setBadges(
      reading!.cards.length
        ? reading!.cards.map((c, k) => ({ at: scale(d.faces[c.face].normal, d.badge), text: String(k + 1), title: c.title }))
        : d.faces.map((f, i) => ({ at: scale(f.normal, d.badge), text: d.faceBadge?.(i) ?? d.palette.nameOf(i)[0].toUpperCase(), title: `${d.palette.nameOf(i)} face` })),
    );
    view.setView('corner', false);
    this.seg.set('corner');
    this.render();
  }

  leave(): void {
    clearTimeout(this.timer);
  }

  private render(): void {
    const ses = this.app.ses;
    const reading = ses.reading!;
    this.cardsEl.replaceChildren(...reading.cards.map((c, k) => this.faceCard(c, k)));
    this.renderStatus();
    this.renderNext();
    const m = ses.decoded?.matrices;
    document.querySelector('.cube-box')?.classList.toggle('is-stale', !m);
    if (m) ses.view.show(m);
  }

  private flags(m: Mark) {
    const ses = this.app.ses;
    const d = ses.decoded;
    const idx = m.q === undefined ? [m.i] : [m.i, m.q];
    const any = (f: (i: number) => boolean) => idx.some(f);
    const edited = any((i) => ses.reading!.values[i] !== ses.original[i]);
    return {
      edited,
      problem: !!d && d.problems.some((p) => idx.some((i) => p.values.includes(i))),
      changed: !edited && !!d && any((i) => d.changed.includes(i)),
      doubt: !edited && !!d?.confidence && any((i) => d.confidence![i] < this.app.driver.doubt),
    };
  }

  private faceCard(c: FaceCard, k: number): HTMLElement {
    const pal = this.app.driver.palette;
    const EMPTY = this.app.driver.empty ?? 6;
    const values = this.app.ses.reading!.values;
    const el = h('article', 'face-card');
    const head = h('header', 'face-card__head', `<span class="face-card__badge">${k + 1}</span><span class="face-card__name">${escapeHtml(c.title)}</span>`);
    const chip = h('span', 'face-chip', `<i style="background:${pal.hexOf(c.chip.colour)}"></i>${escapeHtml(pal.say(c.chip.text))}`);
    head.append(chip);
    const pic = h('div', 'face-card__pic');
    const photo = h('img', 'face-card__photo');
    photo.src = c.photo;
    photo.alt = c.title;
    const root = svg('svg', { viewBox: '0 0 1 1', class: 'face-svg' });
    const counts = { problem: 0, doubt: 0, changed: 0 };
    // Empty places first, so a sticker drawn on the same spot stays on top.
    for (const m of [...c.marks].sort((a, b) => Number(values[a.i] !== EMPTY) - Number(values[b.i] !== EMPTY))) {
      const value = values[m.i];
      const f = this.flags(m);
      if (f.problem) counts.problem++;
      else if (f.doubt) counts.doubt++;
      if (f.changed) counts.changed++;
      // The faces of a jumbled puzzle have many places with nothing to see: show only those that matter.
      if (value === EMPTY && !f.problem && !f.changed && !f.edited && !(m.read !== undefined && m.read < EMPTY && (m.readProb ?? 0) > 0.3)) continue;
      const cls = ['mark', value === EMPTY && 'mark--empty', f.problem && 'is-problem', f.doubt && 'is-doubt', f.changed && 'is-changed', f.edited && 'is-edited'];
      const g = svg('g', { class: cls.filter(Boolean).join(' '), tabindex: 0, role: 'button', 'aria-label': `${m.label}: ${value === EMPTY ? 'no sticker' : pal.nameOf(value)}` });
      const r = value === EMPTY ? m.r * 0.5 : m.r;
      const shape = (rr: number, attrs: Record<string, string | number>) =>
        m.diamond
          ? svg('polygon', { points: `${m.x},${m.y - rr * 1.3} ${m.x + rr * 1.3},${m.y} ${m.x},${m.y + rr * 1.3} ${m.x - rr * 1.3},${m.y}`, ...attrs })
          : svg('circle', { cx: m.x, cy: m.y, r: rr, ...attrs });
      g.append(shape(Math.max(r, 0.02) * 1.5, { class: 'mark__hit' }), shape(r, { class: 'mark__halo' }), shape(r, { class: 'mark__ring', stroke: value === EMPTY ? '#888' : pal.hexOf(value) }));
      if (m.dir && m.q !== undefined) {
        const [dx, dy] = m.dir(values[m.q]);
        g.append(svg('path', { d: `M${m.x + dx * r * 0.3} ${m.y - dy * r * 0.3}L${m.x + dx * r * 2} ${m.y - dy * r * 2}`, class: 'mark__arrow' }));
      }
      if (f.edited || f.changed) g.append(svg('circle', { cx: m.x + r * 0.85, cy: m.y - r * 0.85, r: Math.max(r * 0.38, 0.008), class: `mark__dot ${f.edited ? 'mark__dot--edited' : ''}` }));
      const open = () => this.editor(el, pic, c, m);
      g.addEventListener('click', open);
      g.addEventListener('keydown', (e) => (e as KeyboardEvent).key === 'Enter' && open());
      root.append(g);
    }
    pic.append(photo, root);
    const notes = [counts.problem && `<b class="t-problem">${counts.problem} impossible</b>`, counts.doubt && `<b class="t-doubt">${counts.doubt} to check</b>`, counts.changed && `${counts.changed} fixed by the decoder`].filter(Boolean);
    const foot = h('footer', 'face-card__foot', `<p class="face-card__note">${notes.length ? notes.join(' · ') : 'Looks sure'}</p>`);
    foot.append(
      button('Show in 3D', 'btn btn--ghost btn--sm', () => {
        this.seg?.set(null);
        this.app.ses.view.setView(`face-${c.face}`);
      }),
    );
    el.append(head, pic, foot);
    return el;
  }

  /** The pop-up that fixes one place: the photo zoomed in, what the camera read, and the choices. */
  private editor(card: HTMLElement, pic: HTMLElement, c: FaceCard, m: Mark): void {
    card.querySelector('.face-pop')?.remove();
    const pal = this.app.driver.palette;
    const EMPTY = this.app.driver.empty ?? 6, HIDDEN = this.app.driver.hidden ?? 7;
    const values = this.app.ses.reading!.values;
    const pop = h('div', 'face-pop');
    pop.append(h('p', 'face-pop__title', m.label));
    // The photo around the marker, 4×.
    const zoom = h('div', 'face-pop__zoom');
    zoom.style.backgroundImage = `url("${c.photo}")`;
    zoom.style.backgroundSize = '480px 480px';
    zoom.style.backgroundPosition = `${60 - m.x * 480}px ${60 - m.y * 480}px`;
    pop.append(zoom);
    if (m.read !== undefined && m.readProb !== undefined) {
      const said = m.read === HIDDEN ? 'hidden' : m.read === EMPTY ? 'no sticker' : pal.nameOf(m.read);
      pop.append(h('p', 'face-pop__info', `Camera read: ${said} (${Math.round(m.readProb * 100)}% sure)`));
    }
    const close = () => {
      pop.remove();
      document.removeEventListener('pointerdown', outside, true);
    };
    const outside = (e: Event) => !pop.contains(e.target as Node) && close();
    const set = (value: number, quarter?: number) => {
      close();
      values[m.i] = value;
      if (quarter !== undefined && m.q !== undefined) values[m.q] = quarter;
      // Places at the same spot of the same photo share it: one sticker at most.
      if (value !== EMPTY) for (const o of c.marks) if (o !== m && o.empty && Math.abs(o.x - m.x) + Math.abs(o.y - m.y) < 0.004) values[o.i] = EMPTY;
      this.edited();
    };
    const sw = h('div', 'swatches');
    for (let colour = 0; colour < pal.hex.length; colour++) {
      const b = button('', `swatch${colour === values[m.i] ? ' is-on' : ''}`, () => set(colour), pal.nameOf(colour));
      b.style.background = pal.hexOf(colour);
      sw.append(b);
    }
    if (m.empty) sw.append(button('∅', `swatch swatch--none${values[m.i] === EMPTY ? ' is-on' : ''}`, () => set(EMPTY), 'No sticker here'));
    pop.append(sw);
    if (m.dir && m.q !== undefined) {
      pop.append(h('p', 'face-pop__info', 'Long teeth point'));
      const qs = h('div', 'swatches');
      for (let q = 0; q < 4; q++) {
        const [dx, dy] = m.dir(q);
        const angle = (Math.atan2(-dy, dx) * 180) / Math.PI;
        qs.append(button(`<svg viewBox="-1 -1 2 2" width="20" height="20"><path d="M-0.6 0H0.6M0.25 -0.35L0.6 0L0.25 0.35" fill="none" stroke="currentColor" stroke-width="0.22" transform="rotate(${angle})"/></svg>`, `quarter${q === values[m.q!] ? ' is-on' : ''}`, () => set(values[m.i], q)));
      }
      pop.append(qs);
    }
    // Next to the marker: below it, or above it on the lower half of the photo.
    const at = pic.offsetTop + m.y * pic.clientHeight;
    pop.style.left = `${Math.min(Math.max(m.x * pic.clientWidth - 110, 0), pic.clientWidth - 220)}px`;
    if (m.y > 0.5) pop.style.bottom = `${card.clientHeight - at + 16}px`;
    else pop.style.top = `${at + 16}px`;
    card.append(pop);
    setTimeout(() => document.addEventListener('pointerdown', outside, true));
  }

  /** A value changed: nothing is known about the new state until the server has decoded it. */
  private edited(): void {
    const ses = this.app.ses;
    ses.decoded = null;
    ses.solution = null;
    this.render();
    this.app.renderSteps();
    clearTimeout(this.timer);
    const seq = ++this.seq;
    this.timer = window.setTimeout(async () => {
      try {
        const d = await ses.driver.decode(ses.reading!.values, ses.reading!);
        if (seq !== this.seq || this.app.ses !== ses) return;
        ses.decoded = d;
        this.render();
        this.app.renderSteps();
      } catch (err) {
        this.app.error(err);
      }
    }, 180);
  }

  private renderStatus(): void {
    const ses = this.app.ses;
    const d = ses.decoded;
    const c = this.statusEl;
    c.replaceChildren(h('p', 'eyebrow', 'Is it a real puzzle?'));
    if (!d) {
      c.append(h('p', 'status', '<span class="spinner"></span> Checking…'));
      return;
    }
    c.append(h('p', `status ${d.verdict.kind === 'good' ? 'is-good' : d.verdict.kind === 'bad' ? 'is-alert' : ''}`, escapeHtml(d.verdict.text)));
    if (d.problems.length) {
      const ul = h('ul', 'problems');
      for (const p of d.problems.slice(0, 8)) ul.append(h('li', '', escapeHtml(p.message)));
      if (d.problems.length > 8) ul.append(h('li', '', `…and ${d.problems.length - 8} more.`));
      c.append(ul);
    }
    const scan = ses.reading!.scan;
    if (scan) {
      const doubt = d.confidence ? d.confidence.filter((p) => p < ses.driver.doubt).length : 0;
      c.append(h('p', 'hint', `Read in ${scan.seconds.toFixed(1)} s · ${d.changed.length} fixed by the decoder · ${doubt} to check`));
      if (scan.doubtful) c.append(h('p', 'status is-alert', 'The scanner is not sure of everything: maybe a face was photographed twice or a photo is unclear. Check which face each card shows.'));
      const note = this.coloursNote(scan.colours, scan.alternatives, scan.doubtful);
      if (note) c.append(note);
    }
    const edits = ses.reading!.values.filter((v, i) => v !== ses.original[i]).length;
    if (edits) c.append(h('p', 'hint', `You changed ${edits} place${edits === 1 ? '' : 's'}.`));
  }

  /** The puzzle's colour layout: said when it is unusual, and others to try when the scan is doubtful. */
  private coloursNote(info: ColoursInfo, alts: readonly ColoursInfo[], doubtful: boolean): HTMLElement | null {
    if (info.usual && !(doubtful && alts.length)) return null;
    const box = h('div', 'colours-note');
    const opts = h('div', 'actions');
    for (const a of alts) {
      const label = a.usual ? 'The usual colours' : describeLayout(a);
      opts.append(
        button(label[0].toUpperCase() + label.slice(1), 'chip-btn', () => {
          opts.querySelectorAll('button').forEach((b) => (b.disabled = true));
          box.append(h('p', 'hint', '<span class="spinner"></span> Reading the photos again…'));
          readPhotos(this.app, a.paint).catch((err) => {
            this.app.error(err);
            this.render();
          });
        }),
      );
    }
    if (info.usual) box.append(h('p', 'hint', 'If your puzzle is stickered differently from the usual colours, the photos can be read that way:'), opts);
    else {
      box.append(h('p', 'status is-note', `Your puzzle is stickered differently from the usual: ${escapeHtml(describeLayout(info))}. Everything here is shown in its colours.`));
      if (alts.length) {
        opts.hidden = true;
        box.append(button('Not right? Change the colours', 'btn btn--ghost btn--sm', () => (opts.hidden = !opts.hidden)), opts);
      }
    }
    return box;
  }

  private renderNext(): void {
    const ses = this.app.ses;
    const d = ses.decoded;
    const c = this.nextEl;
    c.replaceChildren(h('p', 'eyebrow', 'Next'));
    const row = h('div', 'actions');
    const solve = button('Solve it', 'btn btn--primary', () => this.app.go('solve'));
    solve.disabled = !d?.solvable;
    row.append(solve);
    if (d?.matrices) row.append(button('Copy the state', 'btn btn--ghost btn--sm', () => copy(this.app, d.text, 'The state')));
    if (ses.reading!.values.some((v, i) => v !== ses.original[i])) {
      row.append(
        button('Undo my changes', 'btn btn--ghost btn--sm', () => {
          ses.reading!.values.splice(0, ses.original.length, ...ses.original);
          this.edited();
        }),
      );
    }
    c.append(row);
  }
}
