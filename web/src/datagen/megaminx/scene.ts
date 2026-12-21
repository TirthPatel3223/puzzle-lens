import * as THREE from 'three';
import { FACES, GROUP } from '../../vendor/megaminx/geometry';
import { type Vec3, add, dot, scale, sub } from '../../vendor/megaminx/lib/vec';
import { insetConvexBy, planeBasis, roundConvex, to2D, to3D } from '../../vendor/megaminx/lib/polygon2d';
import { DIMS, EDGE_ROUND, type PieceVisual, buildVisuals, groupPlacement, onRimSide } from '../../vendor/megaminx/render/meshes';
import { PIECES } from '../../vendor/megaminx/pieces';
import { mulberry32 } from '../../vendor/puzzle/rng';
import { FACE_VIEWS, LAYOUT, stickerAt } from '../../megaminx/model';
import { gauss } from '../common/random';
import { StudioBase, v3 } from '../common/studio';
import type { MegaminxSpec } from './randomise';

/**
 * The Megaminx in the photo studio, and the exact labels of each picture:
 *   keypoints   the photographed face's five corners, in the face's own numbering (layout.ts), projected
 *   visible     the positions facing the camera whose sticker it really sees
 *
 * Two looks: stickers on black plastic (the engine's meshes), or stickerless, where the coloured plastic reaches
 * almost to the cuts. Visibility comes from a second, flat-shaded drawing of the scene in which every sticker has
 * its own colour and everything else is black: a position's sticker is visible when at least half of its sample
 * points (its centre and six points round it) show that sticker's colour.
 */

const SAMPLE_REACH = 0.45;
const SAMPLES_AROUND = 6;
/** Visibility is worked out for the positions at least this face-on (the reader's FACE_MIN_COS is 0.3). */
const MIN_COS = 0.25;
/** Stickerless: the colour stops this far in from a cut (the bevel and half the gap) and from the solid's edges. */
const PLAIN_MARGIN = DIMS.gap / 2 + DIMS.bevelOuter + 0.15 / 31;
const PLAIN_RADIUS = 0.6 / 31;

export interface MegaminxRendered {
  readonly keypoints: number[][];
  readonly visible: number[];
}

const idOf = (piece: number, sticker: number) => 1 + piece * 4 + sticker;

function plainSticker(face: number, polygon: readonly Vec3[]): THREE.BufferGeometry | null {
  const n = FACES[face].n;
  const basis = planeBasis(polygon[0], n);
  const flat = polygon.map((p) => to2D(basis, p));
  const margin = (i: number) => (onRimSide(polygon[i], polygon[(i + 1) % polygon.length], face) ? EDGE_ROUND + 0.15 / 31 : PLAIN_MARGIN);
  const inner = insetConvexBy(flat, (i) => margin(i) + PLAIN_RADIUS);
  if (!inner) return null;
  const pts = roundConvex(inner, PLAIN_RADIUS, 6).map((p) => to3D(basis, p, DIMS.lift));
  const c = pts.reduce<Vec3>((a, p) => add(a, p), [0, 0, 0]).map((v) => v / pts.length);
  const pos: number[] = [...c];
  for (const p of pts) pos.push(...p);
  const idx: number[] = [];
  for (let i = 0; i < pts.length; i++) idx.push(0, 1 + i, 1 + ((i + 1) % pts.length));
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(new Array(pos.length / 3).fill(n).flat(), 3));
  g.setIndex(idx);
  return g;
}

export class MegaminxStudio extends StudioBase {
  private readonly visuals: PieceVisual[];
  /** Per piece: the stickerless look's sticker meshes (engine sticker order) and their materials. */
  private readonly plain: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>[][];
  private readonly idScene = new THREE.Scene();
  private readonly idGroups: THREE.Group[] = [];
  private readonly idSticker: THREE.Mesh[][] = [];
  private readonly idPlain: THREE.Mesh[][] = [];
  private readonly idFingers: THREE.Mesh[] = [];
  private readonly idPalm: THREE.Mesh;
  private readonly target: THREE.WebGLRenderTarget;
  private readonly pixels: Uint8Array;
  private readonly samples: Vec3[][];

  constructor(canvas: HTMLCanvasElement, size: number) {
    super(canvas, size, 3.2);
    const built = buildVisuals();
    this.visuals = built.visuals.filter((v) => PIECES[v.piece].kind !== 'core');
    const black = new THREE.MeshBasicMaterial({ color: 0x000000 });
    this.plain = [];
    for (const v of built.visuals) {
      const meshes = v.group.children as THREE.Mesh[];
      meshes.forEach((m, i) => {
        m.castShadow = i === 0;
        m.receiveShadow = true;
      });
      this.scene.add(v.group);
      if (PIECES[v.piece].kind === 'core') {
        this.idScene.add(new THREE.Mesh(meshes[0].geometry, black));
        continue;
      }
      const i = v.piece;
      const plain = PIECES[i].stickers.map((s) => {
        const g = plainSticker(s.face, s.polygon);
        if (!g) throw new Error('a stickerless face has no room');
        const mesh = new THREE.Mesh(g, (v.stickerMaterials[0] as THREE.MeshPhysicalMaterial).clone());
        mesh.material.polygonOffset = true;
        mesh.material.polygonOffsetFactor = -1;
        mesh.material.polygonOffsetUnits = -1;
        mesh.receiveShadow = true;
        mesh.visible = false;
        v.group.add(mesh);
        return mesh;
      });
      this.plain.push(plain);
      // The flat-shaded twin for visibility.
      const twin = new THREE.Group();
      twin.add(new THREE.Mesh(meshes[0].geometry, black));
      const colour = (k: number) => {
        const id = idOf(i, k);
        return new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB((id & 255) / 255, ((id >> 8) & 255) / 255, 0, THREE.LinearSRGBColorSpace) });
      };
      this.idSticker.push(meshes.slice(1, 1 + PIECES[i].stickers.length).map((m, k) => {
        const t = new THREE.Mesh(m.geometry, colour(k));
        twin.add(t);
        return t;
      }));
      this.idPlain.push(plain.map((m, k) => {
        const t = new THREE.Mesh(m.geometry, colour(k));
        t.visible = false;
        twin.add(t);
        return t;
      }));
      this.idGroups.push(twin);
      this.idScene.add(twin);
    }
    for (const f of this.fingers) {
      const m = new THREE.Mesh(f.geometry, black);
      this.idFingers.push(m);
      this.idScene.add(m);
    }
    this.idPalm = new THREE.Mesh(this.palm.geometry, black);
    this.idScene.add(this.idPalm);
    this.idScene.background = new THREE.Color(0x000000);
    this.target = new THREE.WebGLRenderTarget(size, size, { samples: 0, colorSpace: THREE.NoColorSpace, depthBuffer: true });
    this.pixels = new Uint8Array(size * size * 4);
    this.samples = LAYOUT.positions.map((p) => {
      const c = p.centre;
      const poly = p.polygon;
      const around = Array.from({ length: SAMPLES_AROUND }, (_, k) => poly[Math.floor((k * poly.length) / SAMPLES_AROUND)]);
      return [c, ...around.map((q) => add(c, scale(sub(q, c), SAMPLE_REACH)))].map((q) => add(q, scale(p.normal, 0.004)));
    });
  }

  /** `paint`: the puzzle's colour layout (paint[c] is shown where the model has colour c). */
  render(spec: MegaminxSpec, poses: readonly number[], paint: readonly number[]): MegaminxRendered {
    const jitter = mulberry32(spec.seed ^ 0x5bd1e995);
    const q = new THREE.Quaternion();
    this.visuals.forEach((v, i) => {
      groupPlacement(GROUP[poses[i]], q);
      v.group.quaternion.copy(q);
      v.group.updateMatrixWorld(true);
      this.idGroups[i].quaternion.copy(q);
      v.bodyMaterial.color.setRGB(spec.body.colour[0], spec.body.colour[1], spec.body.colour[2], THREE.SRGBColorSpace);
      v.bodyMaterial.roughness = spec.body.roughness;
      v.bodyMaterial.clearcoat = spec.body.clearcoat;
      const stickers = PIECES[i].stickers;
      const sticker = (v.group.children as THREE.Mesh[]).slice(1, 1 + stickers.length);
      stickers.forEach((s, k) => {
        const c = spec.stickers[paint[s.face]];
        const f = 1 + spec.stickerLook.spread * gauss(jitter);
        for (const mat of [v.stickerMaterials[k], this.plain[i][k].material]) {
          mat.color.setRGB(Math.min(1, c[0] * f), Math.min(1, c[1] * f), Math.min(1, c[2] * f), THREE.SRGBColorSpace);
          mat.roughness = spec.stickerLook.roughness;
          mat.clearcoat = spec.stickerLook.clearcoat;
        }
        sticker[k].visible = !spec.stickerless;
        this.plain[i][k].visible = spec.stickerless;
        this.idSticker[i][k].visible = !spec.stickerless;
        this.idPlain[i][k].visible = spec.stickerless;
      });
    });
    const view = FACE_VIEWS[spec.face];
    this.applyScene(spec, v3(view.normal));
    this.scene.updateMatrixWorld(true);
    this.draw();
    return { keypoints: this.projectWorld(view.vertices), visible: this.visibleStickers(poses, view.normal) };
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
    this.idPalm.visible = this.palm.visible;
    this.idPalm.position.copy(this.palm.position);
    this.idPalm.scale.copy(this.palm.scale);
    this.idScene.updateMatrixWorld(true);
    const r = this.renderer;
    const tone = r.toneMapping;
    r.toneMapping = THREE.NoToneMapping;
    r.setRenderTarget(this.target);
    r.render(this.idScene, this.camera);
    r.readRenderTargetPixels(this.target, 0, 0, this.size, this.size, this.pixels);
    r.setRenderTarget(null);
    r.toneMapping = tone;
    const S = this.size;
    const out: number[] = [];
    // The id each position should show: the piece standing there and which of its stickers.
    const want = whoIsAt(poses);
    LAYOUT.positions.forEach((p, i) => {
      if (dot(p.normal, facing) < MIN_COS) return;
      let seen = 0;
      const pts = this.projectWorld(this.samples[i]);
      for (const [u, v] of pts) {
        const px = Math.floor(u * S);
        const py = S - 1 - Math.floor(v * S); // the render target's rows run bottom-up
        if (px < 0 || py < 0 || px >= S || py >= S) continue;
        const o = 4 * (py * S + px);
        if (this.pixels[o] + 256 * this.pixels[o + 1] === want[i]) seen++;
      }
      if (seen * 2 >= pts.length) out.push(i);
    });
    return out;
  }

  project(points: readonly Vec3[]): number[][] {
    return this.projectWorld(points);
  }
}

/** Per position, the id (idOf) of the sticker that stands there in this state. */
function whoIsAt(poses: readonly number[]): number[] {
  const out = new Array<number>(LAYOUT.positions.length).fill(0);
  poses.forEach((g, i) => PIECES[i].stickers.forEach((_, k) => (out[stickerAt(i, g, k)] = idOf(i, k))));
  return out;
}
