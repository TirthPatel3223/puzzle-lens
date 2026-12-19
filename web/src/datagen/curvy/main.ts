import { COLOUR_HEX, EMPTY, FACE_MIN_COS, FACE_VIEWS, LAYOUT, MODEL, posesOf } from '../../curvy/model';
import { mulberry32 } from '../../vendor/puzzle/rng';
import { dot, type Vec3 } from '../../vendor/puzzle/vec';
import { generateCurvyScramble } from '../../vendor/curvy/scramble';
import { SKIN, colourLayout, pick, puzzleLook } from '../common/random';
import { type DatagenApi, type DatagenPage, save } from '../page';
import { type CurvySpec, type StateKind, type StatePool, WHITE, curvySpec, randomState, readPool } from './randomise';
import { CurvyStudio } from './scene';

/**
 * Synthetic photos of the Curvy Copter Plus (datagen.html?puzzle=curvy-copter-plus): each picture is one face
 * roughly face-on, in any state and shape, labelled exactly. tools/gen_dataset.py hands the page a pool of
 * states (tools/curvy_states.py) through `__curvyStates`; opened by hand, the viewer scrambles with the
 * engine itself instead (slower, a second or so a state).
 */

export interface CurvyMeta {
  readonly seed: number;
  readonly puzzle: 'curvy-copter-plus';
  /** The face photographed: index into layout.json faces (U D F B R L). */
  readonly face: number;
  /** The face's edge midpoints in the picture (fractions, y down): top, right, bottom, left in the face's frame. */
  readonly keypoints: number[][];
  /** The pose of every piece (the state). What each position shows follows from it (layout.json). */
  readonly poses: number[];
  /** The puzzle's colour layout: paint[c] is the colour it shows where the model shows colour c. */
  readonly paint: number[];
  /** Positions facing the camera whose sticker it really sees. */
  readonly visible: number[];
  readonly stateKind: StateKind | 'scan';
  readonly setting: string;
  readonly framing: CurvySpec['framing'];
  readonly fov: number;
  /** Pictures of one scan share this number: shots 0-5 are the faces U D F B R L. */
  readonly scan?: number;
  readonly shot?: number;
}

declare global {
  interface Window {
    __curvyStates?: () => Promise<string>;
  }
}

async function loadPool(): Promise<StatePool | null> {
  if (!window.__curvyStates) return null;
  const b64 = await window.__curvyStates();
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return readPool(bytes);
}

/** The viewer's own states, made by the engine: jumbled scrambles, or cube-shaped ones. */
function engineState(seed: number): { poses: number[]; kind: StateKind } {
  const rng = mulberry32(seed ^ 0x7f4a7c15);
  const cube = rng() < 0.3;
  const s = generateCurvyScramble(MODEL, rng, cube
    ? { halfTurns: 20, comboRounds: 3, splitRounds: 3, jumbles: 0, shapeShifts: 0, freeJumbles: 0 }
    : { halfTurns: 10, comboRounds: 1, splitRounds: 1, jumbles: 0, shapeShifts: Math.floor(rng() * 2), freeJumbles: Math.floor(rng() * 16) });
  return { poses: posesOf(s.state), kind: cube ? 'cube' : 'jumbled' };
}

export function curvyDatagen(page: DatagenPage): DatagenApi<CurvyMeta> {
  const { params, size, canvas, overlay, info } = page;
  let studio: CurvyStudio;
  let pool: StatePool | null = null;

  function shoot(seed: number, spec: CurvySpec, poses: number[], kind: CurvyMeta['stateKind'], extra: Partial<CurvyMeta> = {}, paint = colourLayout(seed)) {
    const r = studio.render(spec, poses, paint);
    const meta: CurvyMeta = {
      seed,
      puzzle: 'curvy-copter-plus',
      face: spec.face,
      keypoints: r.keypoints.map((p) => [+p[0].toFixed(5), +p[1].toFixed(5)]),
      poses,
      paint,
      visible: r.visible,
      stateKind: kind,
      setting: spec.setting,
      framing: spec.framing,
      fov: +spec.camera.fov.toFixed(2),
      ...extra,
    };
    return { meta, spec };
  }

  function state(seed: number, rng: () => number) {
    return pool ? randomState(rng, pool) : engineState(seed);
  }

  function draw(seed: number) {
    const rng = mulberry32(seed);
    const { poses, kind } = state(seed, rng);
    return shoot(seed, curvySpec(seed, rng, kind, poses), poses, kind);
  }

  function one(seed: number, quality = 0.92) {
    const { meta } = draw(seed);
    return { meta, dataUrl: canvas.toDataURL('image/jpeg', quality) };
  }

  /** The six photos of one scan: the same puzzle, look and room; each its own roll, tilt, light and hand. */
  function* scanShots(scan: number) {
    const rng = mulberry32(scan ^ 0x2545f491);
    // Scans are of real states only (never rearranged ones): they are scored end to end, solver included.
    let { poses } = state(scan, rng);
    if (pool) {
      const k = Math.floor(rng() * pool.count);
      poses = Array.from(pool.poses.subarray(k * LAYOUT.pieces.length, (k + 1) * LAYOUT.pieces.length));
    }
    const lookRng = mulberry32(scan ^ 0x68bc21eb);
    const look = { ...puzzleLook(lookRng, COLOUR_HEX, WHITE), toneMapping: pick(lookRng, ['none', 'linear', 'neutral', 'neutral', 'aces', 'agx'] as const), skin: pick(lookRng, SKIN) };
    const setting = (['floating', 'table-top', 'table-side', 'hand', 'hand'] as const)[Math.floor(rng() * 5)];
    for (let shot = 0; shot < 6; shot++) {
      const seed = scan * 8 + shot;
      const spec = curvySpec(seed, mulberry32(seed ^ 0x51ed270b), 'jumbled', poses, { face: shot, setting, look });
      yield shoot(seed, spec, poses, 'scan', { scan, shot }, colourLayout(scan * 8));
    }
  }

  async function run(seeds: number[], quality = 0.92): Promise<number> {
    let done = 0;
    for (const seed of seeds) {
      const { meta } = draw(seed);
      await save(canvas, meta, quality);
      done++;
    }
    return done;
  }

  async function runScans(scans: number[], quality = 0.92): Promise<number> {
    let done = 0;
    for (const scan of scans) {
      for (const { meta } of scanShots(scan)) {
        await save(canvas, meta, quality);
        done++;
      }
    }
    return done;
  }

  /** The labels over the picture: the edge midpoints, and a dot on every position the photo reads. */
  function annotate(meta: CurvyMeta): void {
    overlay.width = overlay.height = size;
    const ctx = overlay.getContext('2d')!;
    ctx.clearRect(0, 0, size, size);
    const px = (p: readonly number[]) => [p[0] * size, p[1] * size] as const;
    ctx.strokeStyle = '#00e5ff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    meta.keypoints.forEach((p, i) => (i ? ctx.lineTo(...px(p)) : ctx.moveTo(...px(p))));
    ctx.closePath();
    ctx.stroke();
    ctx.font = '600 13px system-ui';
    ctx.fillStyle = '#00e5ff';
    meta.keypoints.forEach((p, i) => ctx.fillText(['top', 'right', 'bottom', 'left'][i], px(p)[0] + 5, px(p)[1] - 5));
    const visible = new Set(meta.visible);
    const view = FACE_VIEWS[meta.face];
    const content = studio.content(meta.poses);
    const facing = LAYOUT.positions.map((p, i) => ({ p, i })).filter(({ p }) => dot(p.normal as Vec3, view.normal) >= FACE_MIN_COS);
    const where = studio.project(facing.map(({ p }) => p.centre as Vec3));
    facing.forEach(({ i }, j) => {
      const [x, y] = px(where[j]);
      const c = content[i];
      if (c === EMPTY) {
        ctx.fillStyle = '#666';
        ctx.fillRect(x - 1, y - 1, 2, 2);
        return;
      }
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fillStyle = COLOUR_HEX[meta.paint[c]];
      ctx.fill();
      ctx.lineWidth = visible.has(i) ? 1.5 : 3;
      ctx.strokeStyle = visible.has(i) ? '#000' : '#ff2d55';
      ctx.stroke();
    });
  }

  function viewer(): void {
    document.body.classList.add('viewer');
    let seed = parseInt(params.get('seed') ?? '0', 10) || 0;
    const show = () => {
      const { meta, spec } = draw(seed);
      if ((document.getElementById('labels') as HTMLInputElement).checked) annotate(meta);
      else overlay.getContext('2d')!.clearRect(0, 0, overlay.width, overlay.height);
      const view = FACE_VIEWS[meta.face];
      const content = studio.content(meta.poses);
      const facing = LAYOUT.positions.filter((p, i) => dot(p.normal as Vec3, view.normal) >= FACE_MIN_COS && content[i] !== EMPTY).length;
      const seen = meta.visible.filter((p) => dot(LAYOUT.positions[p].normal as Vec3, view.normal) >= FACE_MIN_COS).length;
      info.textContent =
        `seed ${seed} · face ${view.face} · ${meta.stateKind} · ${meta.setting} · fov ${spec.camera.fov.toFixed(0)}° · ` +
        `tilt ${spec.framing.tiltDeg.toFixed(1)}° · roll ${spec.framing.rollDeg.toFixed(0)}° · fill ${(spec.framing.fill * 100).toFixed(0)}% · ` +
        `${seen} of ${facing} stickers in the photo visible (red rings: hidden)`;
    };
    document.getElementById('next')!.addEventListener('click', () => {
      seed++;
      show();
    });
    document.getElementById('prev')!.addEventListener('click', () => {
      seed = Math.max(0, seed - 1);
      show();
    });
    document.getElementById('labels')!.addEventListener('change', show);
    show();
  }

  return {
    ready: (async () => {
      canvas.width = canvas.height = size;
      studio = new CurvyStudio(canvas, size);
      await studio.init();
      pool = await loadPool();
      if (!window.__save) viewer();
      return { renderer: studio.rendererName, size, puzzle: 'curvy-copter-plus', shotsPerScan: 6, states: pool?.count ?? 0 };
    })(),
    one,
    run,
    runScans,
  };
}
