import wasmUrl from 'manifold-3d/manifold.wasm?url';
import * as THREE from 'three';
import { FACE_VIEWS, LAYOUT, MODEL, observe, poseMatrix } from '../../curvy/model';
import { buildShapeGeometry, defaultCsgOptions, loadManifold } from '../../vendor/curvy/render/csg';
import { type CurvyVisual, buildCore, buildCurvyVisuals, setPieceTransform } from '../../vendor/curvy/render/meshes';
import { mulberry32 } from '../../vendor/puzzle/rng';
import { type Vec3, add, dot, scale, sub } from '../../vendor/puzzle/vec';
import { gauss } from '../common/random';
import { StudioBase, v3 } from '../common/studio';
import type { CurvySpec } from './randomise';

/**
 * The Curvy Copter Plus in the photo studio, and the exact labels of each picture:
 *   keypoints   the photographed face's four edge midpoints (top, right, bottom, left in the face's frame),
 *               projected; edge pieces only spin about their own axes, so these never move
 *   content     (computed by the Python side from the poses) what every position shows
 *   visible     the positions in the photo whose sticker the camera really sees
 *
 * Visibility comes from a second, flat-shaded drawing of the same scene in which every sticker has its own
 * colour and everything else (plastic, core, hand) is black: a position's sticker is visible when at least
 * half of its sample points (the centre and six points around it) show that sticker's colour. This is one
 * extra draw per picture, where casting rays at the rounded meshes would take seconds.
 */

/** Fractions of the way from a sticker's centre towards its outline where visibility is sampled. */
const SAMPLE_REACH = 0.45;
const SAMPLES_AROUND = 6;
/** Visibility is worked out for every position at least this face-on (wider than the reader's FACE_MIN_COS). */
const MIN_COS = 0.45;

export interface CurvyRendered {
  readonly keypoints: number[][];
  readonly visible: number[];
}

const idOf = (piece: number, sticker: number) => 1 + piece * 4 + sticker;

export class CurvyStudio extends StudioBase {
  private visuals: CurvyVisual[] = [];
  private readonly idScene = new THREE.Scene();
  private readonly idGroups: THREE.Group[] = [];
  private readonly idFingers: THREE.Mesh[] = [];
  private idPalm: THREE.Mesh | null = null;
  private readonly target: THREE.WebGLRenderTarget;
  private readonly pixels: Uint8Array;
  private readonly samples: Vec3[][];

  constructor(canvas: HTMLCanvasElement, size: number) {
    super(canvas, size, 4.4);
    this.target = new THREE.WebGLRenderTarget(size, size, { samples: 0, colorSpace: THREE.NoColorSpace, depthBuffer: true });
    this.pixels = new Uint8Array(size * size * 4);
    // Sample points of every position, lifted just above the sticker.
    this.samples = LAYOUT.positions.map((p) => {
      const c = p.centre as Vec3;
      const n = p.normal as Vec3;
      const poly = p.polygon as Vec3[];
      const around = Array.from({ length: SAMPLES_AROUND }, (_, k) => poly[Math.floor((k * poly.length) / SAMPLES_AROUND)]);
      return [c, ...around.map((q) => add(c, scale(sub(q, c), SAMPLE_REACH)))].map((q) => add(q, scale(n, 0.004)));
    });
  }

  async init(): Promise<void> {
    const wasm = await loadManifold(wasmUrl);
    const opts = defaultCsgOptions();
    const geos = MODEL.shapes.map((s) => buildShapeGeometry(wasm, s, opts));
    this.visuals = buildCurvyVisuals(MODEL, geos);
    for (const v of this.visuals) {
      v.meshes.forEach((m, i) => {
        m.castShadow = i === 0;
        m.receiveShadow = true;
      });
      this.scene.add(v.group);
    }
    this.scene.add(buildCore());
    // The flat-shaded twin for visibility.
    const black = new THREE.MeshBasicMaterial({ color: 0x000000 });
    this.visuals.forEach((v, i) => {
      const g = new THREE.Group();
      g.add(new THREE.Mesh(v.meshes[0].geometry, black));
      v.meshes.slice(1).forEach((m, k) => {
        const id = idOf(i, k);
        g.add(new THREE.Mesh(m.geometry, new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB((id & 255) / 255, ((id >> 8) & 255) / 255, 0, THREE.LinearSRGBColorSpace) })));
      });
      this.idGroups.push(g);
      this.idScene.add(g);
    });
    this.idScene.add(new THREE.Mesh(buildCore().geometry, black));
    for (const f of this.fingers) {
      const m = new THREE.Mesh(f.geometry, black);
      this.idFingers.push(m);
      this.idScene.add(m);
    }
    this.idPalm = new THREE.Mesh(this.palm.geometry, black);
    this.idScene.add(this.idPalm);
    this.idScene.background = new THREE.Color(0x000000);
  }

  /** `paint`: the puzzle's colour layout (paint[c] is shown where the model has colour c). */
  render(spec: CurvySpec, poses: readonly number[], paint: readonly number[] = [0, 1, 2, 3, 4, 5]): CurvyRendered {
    const jitter = mulberry32(spec.seed ^ 0x5bd1e995);
    this.visuals.forEach((v, i) => {
      const m = poseMatrix(poses[i]);
      setPieceTransform(v, m);
      v.group.updateMatrixWorld(true);
      this.idGroups[i].quaternion.copy(v.group.quaternion);
      this.idGroups[i].updateMatrixWorld(true);
      v.bodyMaterial.color.setRGB(spec.body.colour[0], spec.body.colour[1], spec.body.colour[2], THREE.SRGBColorSpace);
      v.bodyMaterial.roughness = spec.body.roughness;
      v.bodyMaterial.clearcoat = spec.body.clearcoat;
      v.stickerMaterials.forEach((mat, k) => {
        const c = spec.stickers[paint[LAYOUT.pieces[i].colours[k]]];
        const f = 1 + spec.stickerLook.spread * gauss(jitter);
        mat.color.setRGB(Math.min(1, c[0] * f), Math.min(1, c[1] * f), Math.min(1, c[2] * f), THREE.SRGBColorSpace);
        mat.roughness = spec.stickerLook.roughness;
        mat.clearcoat = spec.stickerLook.clearcoat;
      });
    });
    const view = FACE_VIEWS[spec.face];
    this.applyScene(spec, v3(view.normal));
    this.scene.updateMatrixWorld(true);
    this.draw();
    return { keypoints: this.projectWorld(view.keypoints), visible: this.visibleStickers(poses, view.normal) };
  }

  /** Positions in the photo of the face with normal `facing` whose sticker the camera sees (half its samples). */
  private visibleStickers(poses: readonly number[], facing: Vec3): number[] {
    this.fingers.forEach((f, i) => {
      const m = this.idFingers[i];
      m.visible = f.visible;
      m.position.copy(f.position);
      m.quaternion.copy(f.quaternion);
      m.scale.copy(f.scale);
    });
    if (this.idPalm) {
      this.idPalm.visible = this.palm.visible;
      this.idPalm.position.copy(this.palm.position);
      this.idPalm.scale.copy(this.palm.scale);
    }
    this.idScene.updateMatrixWorld(true);
    const r = this.renderer;
    const tone = r.toneMapping;
    r.toneMapping = THREE.NoToneMapping;
    r.setRenderTarget(this.target);
    r.render(this.idScene, this.camera);
    r.readRenderTargetPixels(this.target, 0, 0, this.size, this.size, this.pixels);
    r.setRenderTarget(null);
    r.toneMapping = tone;
    const out: number[] = [];
    const S = this.size;
    poses.forEach((x, i) => {
      LAYOUT.poses[x].positions.forEach((p, k) => {
        if (dot(LAYOUT.positions[p].normal as Vec3, facing) < MIN_COS) return;
        const want = idOf(i, k);
        let seen = 0;
        const pts = this.projectWorld(this.samples[p]);
        for (const [u, v] of pts) {
          const px = Math.floor(u * S);
          const py = S - 1 - Math.floor(v * S); // the render target's rows run bottom-up
          if (px < 0 || py < 0 || px >= S || py >= S) continue;
          const o = 4 * (py * S + px);
          if (this.pixels[o] + 256 * this.pixels[o + 1] === want) seen++;
        }
        if (seen * 2 >= pts.length) out.push(p);
      });
    });
    return out.sort((a, b) => a - b);
  }

  /** What every position shows (as the model colours it), for the viewer's overlay. */
  content(poses: readonly number[]): Uint8Array {
    return observe(poses);
  }

  project(points: readonly Vec3[]): number[][] {
    return this.projectWorld(points);
  }
}
