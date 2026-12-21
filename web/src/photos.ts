import { ApiError, type Checked } from './api';
import { type App, type Screen, type Shot, button, card, escapeHtml, h, newShotId } from './app';

const BROWSER_IMAGE = /^image\/(jpeg|png|webp|gif|bmp|avif)$/;
/** Live checks: the frame sent is shrunk to this longer side, at most this often. */
const CHECK_SIDE = 1280;
const CHECK_EVERY_MS = 240;
/** A live check older than this says nothing about the picture now. */
const CHECK_FRESH_MS = 800;
/** After a photo is taken, the live check pauses this long (the outline says the photo was taken). */
const TAKEN_PAUSE_MS = 1300;
const SVG_NS = 'http://www.w3.org/2000/svg';

/** Photos in a scan: six (one per face) unless the puzzle says otherwise (the Megaminx: twelve). Set on entering the step. */
let COUNT = 6;

/** Read the six photos (with the puzzle taken to have colour layout `colours`, when given) and go to Check. */
export async function readPhotos(app: App, colours?: readonly number[]): Promise<void> {
  const d = app.driver;
  const scan = await d.api.scan(app.shots.map((s) => ({ blob: s.blob, name: s.name, quad: s.quad })), colours);
  const { reading, decoded } = d.fromScan(scan);
  app.ses.set(reading, decoded);
  app.go('check');
}

/**
 * Step 1: six photos, uploaded or taken with the webcam. On the webcam a live check reads the frame about four
 * times a second; the guide turns green when one face fills it, steady and readable, and not one already taken,
 * and the photo is taken by itself after it has stayed green for a moment.
 */
export class PhotosScreen implements Screen {
  private app!: App;
  private mode: 'upload' | 'webcam' = 'upload';
  private slotsEl!: HTMLElement;
  private readBtn!: HTMLButtonElement;
  private countEl!: HTMLElement;
  private fileInput!: HTMLInputElement;
  private stream: MediaStream | null = null;
  /** Mirror the live picture? null = decided by the camera (a camera facing you is shown mirrored). */
  private mirrorChoice: boolean | null = null;
  private mirrorBtn: HTMLButtonElement | null = null;
  private focusTimer = 0;
  /** Bumped whenever the webcam is opened or closed: work for an older webcam session stops. */
  private camGen = 0;
  /** Take the photo by itself once LIVE.holdChecks checks in a row are green. */
  private auto = true;
  private readonly hold = new HoldTimer();
  private lastCheck: { at: number; checked: Checked; verdict: Verdict } | null = null;
  /** Shown instead of the live verdict (the server cannot check, six photos taken, …). */
  private liveNote: string | null = null;
  private takenUntil = 0;
  private takenNumber = 0;
  private busy = false;
  private wrapEl!: HTMLElement;
  private gateEl!: HTMLElement;
  private typedBtn: HTMLButtonElement | null = null;

  private get protocol() {
    return this.app.driver.photos;
  }

  /** The puzzle's networks are in this browser: photos can be taken and read. */
  private get ready(): boolean {
    return this.app.files().state === 'ready';
  }

  enter(app: App): void {
    this.app = app;
    COUNT = app.driver.photos.count ?? 6;
    this.buildWork();
    this.buildPanel();
    this.renderSlots();
    this.renderGate();
    document.addEventListener('files-changed', this.onFiles);
    void app.refreshHealth();
  }

  leave(): void {
    this.stopWebcam();
    document.removeEventListener('files-changed', this.onFiles);
  }

  private onFiles = (e: Event) => {
    if ((e as CustomEvent<string>).detail !== this.app.driver.id) return;
    const wasLocked = this.wrapEl.classList.contains('is-locked');
    this.renderGate();
    this.updateReadButton();
    // The webcam was chosen before this puzzle's networks were here: open it now.
    if (wasLocked && this.ready && this.mode === 'webcam') this.showMode();
  };

  /** Until the puzzle's networks are downloaded: a card to download them (and how far it has got); photos wait. */
  private renderGate(): void {
    const f = this.app.files();
    const ready = f.state === 'ready';
    this.wrapEl.classList.toggle('is-locked', !ready);
    if (this.typedBtn) {
      this.typedBtn.disabled = !ready;
      this.typedBtn.title = ready ? '' : 'Download this puzzle’s networks first (its decoder and solver use them)';
    }
    const mb = (b: number, digits = 0) => (b / 1e6).toFixed(digits);
    const title = this.app.driver.title;
    this.gateEl.classList.toggle('download--kept', ready);
    if (ready) {
      // Kept from an earlier visit (or just downloaded): say so, so the missing button is no surprise.
      const line = h('p', 'download__text', `<span class="download__tick" aria-hidden="true">✓</span> The networks for ${escapeHtml(title)} are in this browser${f.total ? ` (${mb(f.total)} MB)` : ''}.`);
      line.append(button('Remove', 'btn btn--ghost btn--sm', () => void this.app.removeFiles(), 'Delete them from this browser (you can download them again)'));
      this.gateEl.replaceChildren(line);
      return;
    }
    const left = Math.max(0, f.total - f.done);
    if (f.state === 'checking') {
      this.gateEl.replaceChildren(h('p', 'download__text', '<span class="spinner"></span> Looking for this puzzle’s networks in this browser…'));
      return;
    }
    if (f.state === 'starting') {
      const bar = h('div', 'download__bar');
      bar.append(h('span', 'download__fill download__fill--busy'));
      this.gateEl.replaceChildren(
        h('p', 'eyebrow', `Starting the networks for ${escapeHtml(title)}`),
        bar,
        h('p', 'download__text', '<span class="spinner"></span> Setting them up on this device…'),
      );
      return;
    }
    if (f.state === 'downloading') {
      const pct = f.total ? (100 * f.done) / f.total : 0;
      const secs = f.startedAt ? (performance.now() - f.startedAt) / 1000 : 0;
      const rate = secs > 1.5 ? (f.done - (f.startedWith ?? 0)) / secs : 0;
      const eta = rate > 0 ? Math.ceil(left / rate) : null;
      const bar = h('div', 'download__bar');
      bar.setAttribute('role', 'progressbar');
      bar.setAttribute('aria-valuemin', '0');
      bar.setAttribute('aria-valuemax', '100');
      bar.setAttribute('aria-valuenow', String(Math.round(pct)));
      bar.append(h('span', 'download__fill'));
      (bar.firstChild as HTMLElement).style.width = `${pct.toFixed(1)}%`;
      const said = `${mb(f.done, 1)} of ${mb(f.total, 1)} MB${rate ? ` · ${(rate / 1e6).toFixed(1)} MB/s` : ''}${eta !== null ? ` · about ${eta < 60 ? `${eta} s` : `${Math.ceil(eta / 60)} min`} left` : ''}`;
      this.gateEl.replaceChildren(
        h('p', 'eyebrow', `Downloading the networks for ${escapeHtml(title)}`),
        bar,
        h('p', 'download__text', said),
        h('p', 'hint', 'You can take photos as soon as this bar is full.'),
      );
      return;
    }
    const btn = button(f.state === 'error' ? 'Try again' : `Download the networks (${mb(left)} MB)`, 'btn btn--primary', () => void this.app.downloadFiles());
    const kept = f.done > 0 && f.state !== 'error' ? ` ${mb(f.done)} MB of it is here already.` : '';
    this.gateEl.replaceChildren(
      h('p', 'eyebrow', `Networks for ${escapeHtml(title)}`),
      h(
        'p',
        'download__text',
        f.state === 'error'
          ? `<span class="t-problem">${escapeHtml(f.error ?? 'The download failed.')}</span>`
          : `The scanner’s networks and the solver for this puzzle run in your browser. Download them once (${mb(f.total)} MB) and this browser keeps them for your next visit.${kept}`,
      ),
      h('div', 'actions'),
    );
    this.gateEl.lastElementChild!.append(btn);
  }

  // ------------------------------------------------------------------ work area

  private buildWork(): void {
    const { work } = this.app;
    const wrap = h('div', 'photos');
    const top = h('div', 'photos__top');
    const seg = h('div', 'seg seg--sm');
    seg.setAttribute('role', 'tablist');
    const tab = (id: 'upload' | 'webcam', label: string) => {
      const b = button(label, id === this.mode ? 'is-on' : '', () => {
        if (this.mode === id) return;
        if (!this.ready) return this.app.toast('Download the networks for this puzzle first.', 'info');
        this.mode = id;
        seg.querySelectorAll('button').forEach((x) => x.classList.toggle('is-on', x === b));
        this.showMode();
      });
      b.setAttribute('role', 'tab');
      return b;
    };
    seg.append(tab('upload', 'Upload photos'), tab('webcam', 'Use the webcam'));
    top.append(seg, h('p', 'photos__hint', `${COUNT === 12 ? 'Twelve' : 'Six'} faces, straight on, any order, any way up: the scanner works out which face is which.`));
    this.wrapEl = wrap;
    this.gateEl = h('section', 'card download');
    wrap.append(this.gateEl, top);

    const cam = h('div', 'webcam');
    cam.id = 'webcam';
    cam.hidden = true;
    wrap.append(cam);

    this.slotsEl = h('div', 'slots');
    wrap.append(this.slotsEl);

    this.fileInput = document.createElement('input');
    this.fileInput.type = 'file';
    this.fileInput.multiple = true;
    this.fileInput.accept = 'image/*,.heic,.heif';
    this.fileInput.hidden = true;
    this.fileInput.addEventListener('change', () => {
      this.addFiles(Array.from(this.fileInput.files ?? []));
      this.fileInput.value = '';
    });
    wrap.append(this.fileInput);

    // Drop anywhere on the work area.
    wrap.addEventListener('dragover', (e) => {
      e.preventDefault();
      wrap.classList.add('is-drop');
    });
    wrap.addEventListener('dragleave', (e) => {
      if (e.target === wrap) wrap.classList.remove('is-drop');
    });
    wrap.addEventListener('drop', (e) => {
      e.preventDefault();
      wrap.classList.remove('is-drop');
      this.addFiles(Array.from(e.dataTransfer?.files ?? []));
    });
    work.append(wrap);
    this.showMode();
  }

  private showMode(): void {
    const cam = document.getElementById('webcam')!;
    if (this.mode === 'webcam' && this.ready) {
      cam.hidden = false;
      void this.startWebcam(cam);
    } else {
      cam.hidden = true;
      this.stopWebcam();
    }
  }

  private renderSlots(): void {
    const shots = this.app.shots;
    this.slotsEl.replaceChildren();
    const markCorner = this.protocol.markCorner;
    for (let i = 0; i < COUNT; i++) {
      const s = shots[i];
      const slot = h('figure', `slot${s ? ` slot--${s.status}` : ' slot--empty'}`);
      if (!s) {
        const add = button(
          `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg><span>Photo ${i + 1}</span>`,
          'slot__add',
          () => (this.mode === 'webcam' ? this.capture() : this.fileInput.click()),
          this.mode === 'webcam' ? 'Capture from the webcam' : 'Choose photos',
        );
        slot.append(add);
      } else {
        // A square tile; the photo is letterboxed in it (object-fit: contain) and the face outline is
        // drawn in the photo's own pixels with the same letterboxing (preserveAspectRatio meet).
        const pic = h('div', 'slot__pic');
        const src = s.preview ?? s.localUrl;
        if (src) {
          const img = document.createElement('img');
          img.src = src;
          img.alt = s.name;
          pic.append(img);
        } else {
          pic.append(h('span', 'slot__placeholder', 'HEIC photo<br>preview coming…'));
        }
        if (s.quad && s.width && s.height) {
          const ns = 'http://www.w3.org/2000/svg';
          const svg = document.createElementNS(ns, 'svg');
          svg.setAttribute('viewBox', `0 0 ${s.width} ${s.height}`);
          svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
          svg.classList.add('slot__quad');
          const poly = document.createElementNS(ns, 'polygon');
          poly.setAttribute('points', s.quad.map(([x, y]) => `${x * s.width!},${y * s.height!}`).join(' '));
          poly.setAttribute('vector-effect', 'non-scaling-stroke');
          svg.append(poly);
          // One corner marked (the puzzle says which: the top-left as the photo shows it, or the turning corner).
          const dot = document.createElementNS(ns, 'circle');
          dot.setAttribute('cx', String(s.quad[markCorner][0] * s.width));
          dot.setAttribute('cy', String(s.quad[markCorner][1] * s.height));
          dot.setAttribute('r', String(Math.max(s.width, s.height) * 0.014));
          const tip = document.createElementNS(ns, 'title');
          tip.textContent = this.protocol.markTitle;
          dot.append(tip);
          svg.append(dot);
          pic.append(svg);
        }
        if (s.status === 'locating') pic.append(h('span', 'slot__spinner', ''));
        slot.append(pic);
        const cap = h('figcaption', 'slot__cap');
        const status =
          s.status === 'locating'
            ? 'finding the face…'
            : s.status === 'error'
              ? `<span class="t-problem">${s.error ?? 'could not be read'}</span>`
              : (s.confidence ?? 0) < 0.45
                ? '<span class="t-doubt">face found, but unsure</span>'
                : 'face found';
        cap.innerHTML = `<span class="slot__n">${i + 1}</span><span class="slot__name" title="${escapeHtml(s.name)}">${escapeHtml(s.name)}</span><span class="slot__status">${status}</span>`;
        slot.append(cap);
        slot.append(
          button(
            '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
            'slot__remove',
            () => this.removeShot(s.id),
            'Remove this photo',
          ),
        );
      }
      this.slotsEl.append(slot);
    }
    this.updateReadButton();
  }

  private updateReadButton(): void {
    if (!this.readBtn) return;
    const n = this.app.shots.length;
    const want = COUNT;
    const ready = n === want && this.app.shots.every((s) => s.status === 'ready');
    this.readBtn.disabled = !ready || this.busy || !this.ready;
    this.countEl.textContent = `${n} of ${want} photos`;
  }

  private addFiles(files: File[]): void {
    const room = COUNT - this.app.shots.length;
    if (!files.length) return;
    if (!this.ready) return this.app.toast('Download the networks for this puzzle first.', 'info');
    if (room <= 0) {
      this.app.toast(`There are ${COUNT} photos already. Remove one to add another.`, 'info');
      return;
    }
    if (files.length > room) this.app.toast(`Only ${room} more photo${room === 1 ? '' : 's'} fit; the rest were left out.`, 'info');
    for (const f of files.slice(0, room)) this.addShot(f, f.name);
  }

  private addShot(blob: Blob, name: string, signature?: unknown): void {
    const shot: Shot = {
      id: newShotId(),
      blob,
      name,
      localUrl: BROWSER_IMAGE.test(blob.type) ? URL.createObjectURL(blob) : null,
      status: 'locating',
      signature,
    };
    const ses = this.app.ses;
    this.app.shots.push(shot);
    this.renderSlots();
    ses.driver.api
      .locate(blob, name)
      .then((r) => {
        Object.assign(shot, { status: 'ready', preview: r.preview, width: r.width, height: r.height, quad: r.quad, confidence: r.confidence });
      })
      .catch((err: unknown) => {
        shot.status = 'error';
        shot.error = err instanceof ApiError ? err.message : 'could not be read';
        if (err instanceof ApiError && err.status === 0) this.app.toast(err.message, 'error', 9000);
      })
      .finally(() => {
        if (this.app.shots.includes(shot) && this.app.step === 'photos' && this.app.ses === ses) this.renderSlots();
      });
  }

  private removeShot(id: number): void {
    const s = this.app.shots.find((x) => x.id === id);
    if (s?.localUrl) URL.revokeObjectURL(s.localUrl);
    this.app.shots = this.app.shots.filter((x) => x.id !== id);
    this.renderSlots();
  }

  // ------------------------------------------------------------------ webcam

  private async startWebcam(box: HTMLElement): Promise<void> {
    if (this.stream) return;
    const gen = ++this.camGen;
    box.replaceChildren();
    const view = h('div', 'webcam__view');
    const video = document.createElement('video');
    video.playsInline = true;
    video.muted = true;
    video.autoplay = true;
    // The face the networks found, drawn over the picture (flipped with it when it is mirrored).
    const face = document.createElementNS(SVG_NS, 'svg');
    face.classList.add('webcam__face');
    face.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    face.setAttribute('aria-hidden', 'true');
    const poly = document.createElementNS(SVG_NS, 'polygon');
    poly.setAttribute('vector-effect', 'non-scaling-stroke');
    face.append(poly);
    // The guide square: white until the first check, then red or green; the bar fills while held green.
    const guide = h('div', 'webcam__guide');
    guide.append(h('span', 'webcam__guide-text', 'Fill the square with one face'), h('span', 'webcam__hold'));
    guide.setAttribute('role', 'status');
    guide.setAttribute('aria-live', 'polite');
    const focus = h('div', 'webcam__focus', 'Focus');
    view.append(video, face, guide, focus);
    const bar = h('div', 'webcam__bar');
    const select = document.createElement('select');
    select.className = 'webcam__select';
    select.title = 'Camera';
    const shoot = button('Capture <kbd>Space</kbd>', 'btn btn--pill', () => this.capture());
    this.mirrorBtn = button(
      '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v18M8 7l-5 5 5 5V7zM16 7l5 5-5 5V7z"/></svg> Mirror',
      'btn btn--ghost webcam__toggle',
      () => {
        this.mirrorChoice = !video.classList.contains('is-mirrored');
        this.applyMirror(video);
      },
      'Flip the live picture left to right (the photos themselves are never flipped)',
    );
    const autoBtn = button(
      '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 2.5M9 2h6"/></svg> Auto-capture',
      'btn btn--ghost webcam__toggle',
      () => {
        this.auto = !this.auto;
        this.hold.reset();
        showAuto();
      },
      'Take the photo by itself as soon as the face is readable and the cube is still',
    );
    const showAuto = () => {
      autoBtn.classList.toggle('is-on', this.auto);
      autoBtn.setAttribute('aria-pressed', String(this.auto));
    };
    showAuto();
    bar.append(select, this.mirrorBtn, autoBtn, shoot);
    box.append(view, bar);
    try {
      await this.openCamera(video, undefined);
      if (gen !== this.camGen) {
        // Closed while the camera was opening.
        (this.stream as MediaStream | null)?.getTracks().forEach((t) => t.stop()); // set by openCamera
        this.stream = null;
        return;
      }
      const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
      select.hidden = cams.length < 2;
      const opened = this.stream as MediaStream | null; // set by openCamera
      const active = opened?.getVideoTracks()[0]?.getSettings().deviceId;
      for (const c of cams) {
        const o = document.createElement('option');
        o.value = c.deviceId;
        o.textContent = c.label || `Camera ${select.length + 1}`;
        o.selected = c.deviceId === active;
        select.append(o);
      }
      select.addEventListener('change', () => void this.openCamera(video, select.value));
    } catch (err) {
      box.replaceChildren(h('p', 'webcam__error', `The webcam could not be opened (${err instanceof Error ? err.message : String(err)}). Allow camera access for this page, or upload photos instead.`));
      return;
    }
    document.addEventListener('keydown', this.onKey);
    // A rough sharpness meter: the energy of a Laplacian over the middle of the picture.
    const small = document.createElement('canvas');
    small.width = small.height = 128;
    const sctx = small.getContext('2d', { willReadFrequently: true })!;
    this.focusTimer = window.setInterval(() => {
      if (!video.videoWidth) return;
      const s = Math.min(video.videoWidth, video.videoHeight) * 0.5;
      sctx.drawImage(video, (video.videoWidth - s) / 2, (video.videoHeight - s) / 2, s, s, 0, 0, 128, 128);
      const d = sctx.getImageData(0, 0, 128, 128).data;
      const g = new Float32Array(128 * 128);
      for (let i = 0; i < g.length; i++) g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
      let sum = 0;
      let sq = 0;
      let n = 0;
      for (let y = 1; y < 127; y++) {
        for (let x = 1; x < 127; x++) {
          const i = y * 128 + x;
          const l = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - 128] - g[i + 128];
          sum += l;
          sq += l * l;
          n++;
        }
      }
      const v = sq / n - (sum / n) ** 2;
      const sharp = v > 140;
      focus.textContent = sharp ? 'Sharp' : 'Blurry: hold still, more light';
      focus.classList.toggle('is-good', sharp);
    }, 350);
    this.hold.reset();
    this.lastCheck = null;
    this.liveNote = null;
    void this.liveLoop(video, guide, gen);
    const tick = () => {
      if (gen !== this.camGen) return;
      this.renderLive(video, face, poly, guide);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------------ live check and auto-capture

  /** About four times a second: a small copy of the frame goes to the networks; the verdict colours the guide. */
  private async liveLoop(video: HTMLVideoElement, guide: HTMLElement, gen: number): Promise<void> {
    const canvas = document.createElement('canvas');
    let previous: number[][] | null = null;
    /** Checks failed in a row: one is retried quietly, more are shown on the guide. */
    let failures = 0;
    while (gen === this.camGen) {
      const t0 = performance.now();
      const full = this.app.shots.length >= COUNT;
      if (document.hidden || !video.videoWidth || full || t0 < this.takenUntil) {
        this.liveNote = full ? `All ${COUNT} photos taken: now read the puzzle` : null;
        if (full || document.hidden) this.lastCheck = null;
        this.hold.reset();
        previous = null;
      } else {
        try {
          const checked = await this.app.driver.api.check(await frameBlob(video, canvas, CHECK_SIDE));
          if (gen !== this.camGen) return;
          failures = 0;
          const now = performance.now();
          // A photo taken while this frame was being checked: the verdict is about the old picture.
          if (now >= this.takenUntil) {
            const verdict = judge(
              checked,
              this.guideRect(video, guide),
              previous,
              this.app.shots.map((s) => s.signature),
              { sameAs: this.protocol.sameAs, maxUnsure: this.protocol.maxUnsure, faceScale: this.protocol.faceScale },
            );
            previous = checked.reading ? checked.quad : null;
            this.liveNote = null;
            this.lastCheck = { at: now, checked, verdict };
            this.hold.update(verdict.state === 'good');
          }
        } catch (err) {
          if (gen !== this.camGen) return;
          failures++;
          const status = err instanceof ApiError ? err.status : -1;
          const outdated = status === 404 || status === 405;
          if (failures >= 2 || outdated) {
            this.hold.reset();
            this.lastCheck = null;
            previous = null;
            this.liveNote = `The live check failed: ${err instanceof Error ? err.message : String(err)}`;
          }
          await sleep(failures >= 2 || outdated ? 2500 : 200);
        }
      }
      await sleep(Math.max(0, CHECK_EVERY_MS - (performance.now() - t0)));
    }
  }

  /** The guide square in fractions of the camera's picture (the video is letterboxed into its box, maybe mirrored). */
  private guideRect(video: HTMLVideoElement, guide: HTMLElement): FrameRect {
    const v = video.getBoundingClientRect();
    const g = guide.getBoundingClientRect();
    const scale = Math.min(v.width / video.videoWidth, v.height / video.videoHeight);
    const cw = video.videoWidth * scale;
    const ch = video.videoHeight * scale;
    const ox = v.left + (v.width - cw) / 2;
    const oy = v.top + (v.height - ch) / 2;
    let x0 = (g.left - ox) / cw;
    let x1 = (g.right - ox) / cw;
    if (video.classList.contains('is-mirrored')) [x0, x1] = [1 - x1, 1 - x0];
    const clamp = (x: number) => Math.min(1, Math.max(0, x));
    return { x0: clamp(x0), y0: clamp((g.top - oy) / ch), x1: clamp(x1), y1: clamp((g.bottom - oy) / ch) };
  }

  /** Every animation frame: the guide's colour and words, the hold bar, the face outline; and the auto-capture. */
  private renderLive(video: HTMLVideoElement, face: SVGSVGElement, poly: SVGPolygonElement, guide: HTMLElement): void {
    const now = performance.now();
    const check = this.lastCheck && now - this.lastCheck.at < CHECK_FRESH_MS ? this.lastCheck : null;
    let text: string;
    let state: '' | 'good' | 'bad' = '';
    let progress = 0;
    if (now < this.takenUntil) {
      text = `Photo ${this.takenNumber} taken`;
      state = 'good';
    } else if (this.liveNote) {
      text = this.liveNote;
    } else if (!check) {
      text = 'Fill the square with one face';
    } else if (this.hold.green) {
      state = 'good';
      if (this.auto) {
        progress = this.hold.progress();
        text = 'Hold still…';
        if (progress >= 1 && check.verdict.state === 'good') {
          this.capture();
          return;
        }
      } else {
        text = 'Readable: press Space to capture';
      }
    } else {
      state = 'bad';
      text = check.verdict.message;
    }
    const label = guide.querySelector('.webcam__guide-text')!;
    if (label.textContent !== text) label.textContent = text;
    guide.classList.toggle('is-good', state === 'good');
    guide.classList.toggle('is-bad', state === 'bad');
    guide.classList.toggle('is-holding', progress > 0);
    guide.style.setProperty('--hold', progress.toFixed(3));
    // The face as the networks found it.
    const c = check?.checked;
    const showFace = !!c?.reading && c.confidence >= LIVE.minConfidence && now >= this.takenUntil;
    face.style.display = showFace ? '' : 'none';
    if (showFace && video.videoWidth) {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      face.setAttribute('viewBox', `0 0 ${vw} ${vh}`);
      poly.setAttribute('points', c!.quad.map(([x, y]) => `${(x * vw).toFixed(1)},${(y * vh).toFixed(1)}`).join(' '));
      face.classList.toggle('is-good', state === 'good');
      face.classList.toggle('is-bad', state === 'bad');
    }
  }

  private async openCamera(video: HTMLVideoElement, deviceId: string | undefined): Promise<void> {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
        : { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
    video.srcObject = this.stream;
    this.applyMirror(video);
    await video.play().catch(() => {});
  }

  /**
   * Show the live picture like a mirror, so moving the cube left moves it left on screen. That is
   * right for a camera facing you (a laptop webcam); a phone's back camera already moves with you.
   * Only the preview is flipped: a captured photo is the camera's own picture, because a mirror image
   * of a face is not a face of any real cube.
   */
  private applyMirror(video: HTMLVideoElement): void {
    const facing = this.stream?.getVideoTracks()[0]?.getSettings().facingMode;
    const on = this.mirrorChoice ?? facing !== 'environment';
    video.classList.toggle('is-mirrored', on);
    video.parentElement?.querySelector('.webcam__face')?.classList.toggle('is-mirrored', on);
    if (this.mirrorBtn) {
      this.mirrorBtn.setAttribute('aria-pressed', String(on));
      this.mirrorBtn.classList.toggle('is-on', on);
    }
  }

  private stopWebcam(): void {
    this.camGen++;
    this.hold.reset();
    this.lastCheck = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.mirrorBtn = null;
    clearInterval(this.focusTimer);
    document.removeEventListener('keydown', this.onKey);
  }

  private onKey = (e: KeyboardEvent) => {
    if (e.code === 'Space' && this.mode === 'webcam' && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement)) {
      e.preventDefault();
      this.capture();
    }
  };

  /** Take a photo now (Space, the button, or the auto-capture). The camera's own picture: never mirrored. */
  private capture(): void {
    // Whatever happens, the hold starts over (so a failed auto-capture is not retried every frame).
    this.hold.reset();
    if (!this.ready) return;
    const video = document.querySelector<HTMLVideoElement>('#webcam video');
    if (!video || !video.videoWidth) {
      this.app.toast('The webcam is not ready yet.', 'info');
      return;
    }
    if (this.app.shots.length >= COUNT) {
      this.app.toast(`There are ${COUNT} photos already. Remove one to take another.`, 'info');
      return;
    }
    const c = document.createElement('canvas');
    c.width = video.videoWidth;
    c.height = video.videoHeight;
    c.getContext('2d')!.drawImage(video, 0, 0);
    const n = this.app.shots.length + 1;
    // What the live check just read, to recognise this face if it is shown again.
    const now = performance.now();
    const check = this.lastCheck && now - this.lastCheck.at < CHECK_FRESH_MS ? this.lastCheck : null;
    const signature = check?.checked.reading && check.verdict.state !== 'none' ? this.protocol.signature(check.checked) : undefined;
    c.toBlob((b) => b && this.addShot(b, `webcam-${n}.jpg`, signature), 'image/jpeg', 0.93);
    this.lastCheck = null;
    this.takenUntil = now + TAKEN_PAUSE_MS;
    this.takenNumber = n;
    const view = document.querySelector('.webcam__view');
    view?.classList.remove('is-flash');
    void (view as HTMLElement | null)?.offsetWidth;
    view?.classList.add('is-flash');
  }

  // ------------------------------------------------------------------ panel

  private buildPanel(): void {
    const { panel } = this.app;
    const take = card(`Take ${COUNT} photos`);
    take.innerHTML += this.protocol.instructions;
    const row = h('div', 'actions');
    this.readBtn = button('Read the puzzle', 'btn btn--primary', () => void this.read());
    this.countEl = h('span', 'tag', `0 of ${COUNT} photos`);
    row.append(this.readBtn, this.countEl);
    if (this.app.shots.length) {
      row.append(
        button('Clear', 'btn btn--ghost', () => {
          this.app.clearShots();
          this.renderSlots();
          this.buildPanelAgain();
        }),
      );
    }
    take.append(row);
    panel.append(take, this.typedCard(), this.app.serverLine());
    this.updateReadButton();
  }

  /** Or type a state in. */
  private typedCard(): HTMLElement {
    const t = this.app.driver.typed;
    const c = card(t.title);
    const area = h('textarea', 'array-input');
    area.rows = 3;
    area.placeholder = t.placeholder;
    area.spellcheck = false;
    const err = h('p', 'alg__error');
    err.hidden = true;
    const row = h('div', 'actions');
    this.typedBtn = button('Check it', 'btn btn--ghost', async () => {
        err.hidden = true;
        try {
          const ses = this.app.ses;
          const { reading, decoded } = await ses.driver.typed.load(area.value);
          ses.set(reading, decoded);
          this.app.go('check');
        } catch (e) {
          err.textContent = e instanceof Error ? e.message : String(e);
          err.hidden = false;
        }
      });
    this.typedBtn.disabled = !this.ready;
    row.append(this.typedBtn);
    c.append(h('p', 'mode-note', t.note), area, row, err);
    return c;
  }

  private buildPanelAgain(): void {
    if (this.app.step !== 'photos') return;
    this.app.panel.replaceChildren(this.app.header());
    this.buildPanel();
  }

  // ------------------------------------------------------------------ actions

  private async read(): Promise<void> {
    const app = this.app;
    if (app.shots.length !== COUNT || this.busy) return;
    this.busy = true;
    this.updateReadButton();
    this.readBtn.innerHTML = `<span class="spinner"></span> Reading the ${COUNT} photos…`;
    const onStep = (e: Event) => (this.readBtn.innerHTML = `<span class="spinner"></span> ${escapeHtml((e as CustomEvent<string>).detail)}…`);
    document.addEventListener('scan-progress', onStep);
    try {
      await readPhotos(app);
    } catch (err) {
      app.error(err);
    } finally {
      document.removeEventListener('scan-progress', onStep);
      this.busy = false;
      if (app.step === 'photos') {
        this.readBtn.textContent = 'Read the puzzle';
        this.updateReadButton();
      }
    }
  }
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** The video's current frame, shrunk so its longer side is at most `side`, as a JPEG. */
function frameBlob(video: HTMLVideoElement, canvas: HTMLCanvasElement, side: number): Promise<Blob> {
  const f = Math.min(1, side / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * f);
  canvas.height = Math.round(video.videoHeight * f);
  canvas.getContext('2d')!.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('no frame'))), 'image/jpeg', 0.85));
}

// ------------------------------------------------------------------ the live check

const LIVE = {
  /** The locator must be at least this sure (a real face scores about 0.7, an empty picture 0.002). */
  minConfidence: 0.45,
  /** The face's side must be at least this fraction of the guide square's. */
  minFill: 0.5,
  /** The face's centre may be at most this fraction of the guide's side from the guide's centre. */
  maxOffCentre: 0.22,
  /** Corners closer than this to the picture's edge (fraction of the picture) may be cut off. */
  edgeMargin: 0.01,
  /** Between two checks, no corner may move more than this fraction of the face's side. */
  maxShift: 0.04,
  /** Green checks in a row before the photo is taken. A green check is a readable face, in the square, not one
   * already taken, and not moved since the check before; the second one in a row makes sure the cube has stopped (the
   * first may have had nothing before it to compare with). About a quarter of a second apart on a GPU. */
  holdChecks: 2,
} as const;

/** A rectangle in fractions of the picture. */
interface FrameRect {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

type LiveState = 'none' | 'cut-off' | 'far' | 'off-centre' | 'duplicate' | 'unsure' | 'moving' | 'good';

interface Verdict {
  readonly state: LiveState;
  readonly message: string;
  /** For 'duplicate': the photo (1-based) that already shows this face. */
  readonly photo?: number;
}

const dist = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** The face's mean side in pixels of the checked picture. */
function quadSide(quad: readonly (readonly number[])[], width: number, height: number): number {
  const px = quad.map(([x, y]) => [x * width, y * height]);
  return px.reduce((s, p, i) => s + dist(p, px[(i + 1) % px.length]), 0) / px.length;
}

/**
 * What one checked frame says. `guide` is the guide square in fractions of the picture, `previous`
 * the face's corners at the check before (to tell a moving puzzle), `taken` what each photo taken showed.
 */
function judge(
  c: Checked,
  guide: FrameRect,
  previous: readonly (readonly number[])[] | null,
  taken: readonly unknown[],
  options: { sameAs(c: Checked, taken: readonly unknown[]): number; maxUnsure: number; faceScale?: number },
): Verdict {
  if (!c.reading || c.confidence < LIVE.minConfidence) return { state: 'none', message: 'Show one face in the square' };
  const { quad, width: w, height: h } = c;
  const m = LIVE.edgeMargin;
  if (quad.some(([x, y]) => x < m || y < m || x > 1 - m || y > 1 - m)) {
    return { state: 'cut-off', message: 'Move back: the whole face must be in view' };
  }
  const side = quadSide(quad, w, h) * (options.faceScale ?? 1);
  const guideSide = Math.min((guide.x1 - guide.x0) * w, (guide.y1 - guide.y0) * h);
  if (side < LIVE.minFill * guideSide) return { state: 'far', message: 'Closer: fill the square' };
  const cx = (quad.reduce((s, p) => s + p[0], 0) / quad.length) * w;
  const cy = (quad.reduce((s, p) => s + p[1], 0) / quad.length) * h;
  const gx = ((guide.x0 + guide.x1) / 2) * w;
  const gy = ((guide.y0 + guide.y1) / 2) * h;
  if (Math.hypot(cx - gx, cy - gy) > LIVE.maxOffCentre * guideSide) return { state: 'off-centre', message: 'Centre the face in the square' };
  const dup = options.sameAs(c, taken);
  if (dup >= 0) return { state: 'duplicate', message: `Photo ${dup + 1} is this face: turn to another`, photo: dup + 1 };
  if (c.reading.unsure > options.maxUnsure) {
    return { state: 'unsure', message: 'Some stickers are hard to read: avoid glare' };
  }
  if (previous) {
    const shift = Math.max(...quad.map((p, i) => Math.hypot((p[0] - previous[i][0]) * w, (p[1] - previous[i][1]) * h)));
    if (shift > LIVE.maxShift * side) return { state: 'moving', message: 'Hold the cube steady' };
  }
  return { state: 'good', message: 'Hold still' };
}

/** How many checks in a row have been green, and whether it is green now. */
class HoldTimer {
  private goods = 0;

  /** Feed one check; true while the outline is green. */
  update(good: boolean): boolean {
    this.goods = good ? this.goods + 1 : 0;
    return good;
  }

  get green(): boolean {
    return this.goods > 0;
  }

  /** 0 to 1: how much of the hold is done. */
  progress(): number {
    return Math.min(1, this.goods / LIVE.holdChecks);
  }

  reset(): void {
    this.goods = 0;
  }
}
