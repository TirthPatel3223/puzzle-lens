import { mulberry32 } from '../../vendor/puzzle/rng';
import { dot } from '../../vendor/megaminx/lib/vec';
import { COLOUR_HEX, FACE_MIN_COS, FACE_VIEWS, LAYOUT, observe } from '../../megaminx/model';
import { SKIN, colourLayout, pick } from '../common/random';
import { type DatagenApi, type DatagenPage, save } from '../page';
import { type MegaminxSpec, type StateKind, megaminxLook, megaminxSpec, randomState } from './randomise';
import { MegaminxStudio } from './scene';

/**
 * Synthetic photos of the Megaminx (datagen.html?puzzle=megaminx): each picture is one face roughly face-on, in
 * any state, labelled exactly. A scan is twelve pictures, one of each face (seeds scan * 16 + shot).
 */

export interface MegaminxMeta {
  readonly seed: number;
  readonly puzzle: 'megaminx';
  /** The face photographed: index into layout.json faces (U F R BR BL L D DR DBR B DBL DL). */
  readonly face: number;
  /** The face's five corners in the picture (fractions, y down), in the face's own numbering (layout.json). */
  readonly keypoints: number[][];
  /** The pose of every piece (a rotation of the solid, 0-59; 62 pieces). */
  readonly poses: number[];
  /** What every position shows in the model's colours (face indices); the puzzle shows paint[c] for c. */
  readonly observation: number[];
  /** The puzzle's colour layout: paint[c] is the colour it shows where the model shows colour c. */
  readonly paint: number[];
  /** Positions facing the camera whose sticker it really sees. */
  readonly visible: number[];
  readonly stickerless: boolean;
  readonly stateKind: StateKind | 'scan';
  readonly setting: string;
  readonly framing: MegaminxSpec['framing'];
  readonly fov: number;
  readonly scan?: number;
  readonly shot?: number;
}

/** Seeds of a scan's pictures: scan * SCAN_STRIDE + shot. */
export const SCAN_STRIDE = 16;

export function megaminxDatagen(page: DatagenPage): DatagenApi<MegaminxMeta> {
  const { params, size, canvas, overlay, info } = page;
  let studio: MegaminxStudio;

  function shoot(seed: number, spec: MegaminxSpec, poses: number[], extra: Partial<MegaminxMeta> = {}, paint = colourLayout(seed, 12)) {
    const r = studio.render(spec, poses, paint);
    const meta: MegaminxMeta = {
      seed,
      puzzle: 'megaminx',
      face: spec.face,
      keypoints: r.keypoints.map((p) => [+p[0].toFixed(5), +p[1].toFixed(5)]),
      poses,
      observation: observe(poses),
      paint,
      visible: r.visible,
      stickerless: spec.stickerless,
      stateKind: spec.stateKind,
      setting: spec.setting,
      framing: spec.framing,
      fov: +spec.camera.fov.toFixed(2),
      ...extra,
    };
    return { meta, spec };
  }

  function draw(seed: number) {
    const rng = mulberry32(seed);
    const { poses, kind } = randomState(rng);
    return shoot(seed, megaminxSpec(seed, rng, kind), poses);
  }

  function one(seed: number, quality = 0.92) {
    const { meta } = draw(seed);
    return { meta, dataUrl: canvas.toDataURL('image/jpeg', quality) };
  }

  /** The twelve photos of one scan: the same puzzle, look and room; each its own roll, tilt, light and hand. */
  function* scanShots(scan: number) {
    const rng = mulberry32(scan ^ 0x2545f491);
    // Scans are of reachable states only: they are scored end to end, decoder and solver included.
    let { poses, kind } = randomState(rng);
    while (kind === 'rearranged') ({ poses, kind } = randomState(rng));
    const lookRng = mulberry32(scan ^ 0x68bc21eb);
    const look = { ...megaminxLook(lookRng), toneMapping: pick(lookRng, ['none', 'linear', 'neutral', 'neutral', 'aces', 'agx'] as const), skin: pick(lookRng, SKIN) };
    const setting = (['floating', 'table-top', 'table-side', 'hand', 'hand'] as const)[Math.floor(rng() * 5)];
    const paint = colourLayout(scan * SCAN_STRIDE, 12);
    for (let shot = 0; shot < 12; shot++) {
      const seed = scan * SCAN_STRIDE + shot;
      const spec = megaminxSpec(seed, mulberry32(seed ^ 0x51ed270b), 'scan', { face: shot, setting, look });
      yield shoot(seed, spec, poses, { scan, shot }, paint);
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

  /** The labels over the picture: the face's corners, and a dot on every position the photo reads. */
  function annotate(meta: MegaminxMeta): void {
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
    meta.keypoints.forEach((p, i) => ctx.fillText(String(i), px(p)[0] + 5, px(p)[1] - 5));
    const visible = new Set(meta.visible);
    const view = FACE_VIEWS[meta.face];
    const facing = LAYOUT.positions.map((p, i) => ({ p, i })).filter(({ p }) => dot(p.normal, view.normal) >= FACE_MIN_COS);
    const where = studio.project(facing.map(({ p }) => p.centre));
    facing.forEach(({ i }, j) => {
      const [x, y] = px(where[j]);
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fillStyle = COLOUR_HEX[meta.paint[meta.observation[i]]];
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
      const facing = LAYOUT.positions.filter((p) => dot(p.normal, view.normal) >= FACE_MIN_COS).length;
      const seen = meta.visible.filter((p) => dot(LAYOUT.positions[p].normal, view.normal) >= FACE_MIN_COS).length;
      info.textContent =
        `seed ${seed} · face ${view.name} · ${meta.stateKind} · ${meta.stickerless ? 'stickerless' : 'stickers'} · ${meta.setting} · fov ${spec.camera.fov.toFixed(0)}° · ` +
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
      studio = new MegaminxStudio(canvas, size);
      if (!window.__save) viewer();
      return { renderer: studio.rendererName, size, puzzle: 'megaminx', shotsPerScan: 12 };
    })(),
    one,
    run,
    runScans,
  };
}
