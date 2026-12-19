import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import type { Palette } from './palette';
import type { Mat3, Vec3 } from './vendor/puzzle/vec';
import { GestureControls } from './vendor/render/controls';
import { type Stage, type ViewPreset, createStage } from './vendor/render/scene';

/**
 * The 3D model of whichever puzzle is chosen. Its meshes come baked in shared/meshes/<puzzle>.bin (made from
 * the 3D simulator's engines): per piece, a black body and its stickers, in the piece's home frame. A piece is
 * shown by rotating its group by the engine's matrix for it, so the page needs no geometry code. Moves are
 * animated by turning the moving pieces about the move's own axis (or by the puzzle's own mechanism).
 */

/** Where a moving piece is a fraction t of the way through a move, from its orientation before it. */
export type Tween = (piece: number, t: number, from: THREE.Quaternion, out: THREE.Quaternion) => void;

/** The usual move: the moving pieces turn together about one axis through the centre (as the engines' animators do). */
export function turnTween(axis: Vec3, angle: number): Tween {
  const a = new THREE.Vector3(...axis).normalize();
  return (_piece, t, from, out) => out.setFromAxisAngle(a, angle * t).multiply(from);
}

export interface Badge {
  readonly at: Vec3;
  readonly text: string;
  readonly title?: string;
}

/** How a puzzle's plastic, stickers and core look, and how the part about to turn is lit (as each engine had it). */
export interface Look {
  readonly body: THREE.MeshPhysicalMaterialParameters;
  readonly sticker: THREE.MeshPhysicalMaterialParameters;
  readonly core: THREE.MeshPhysicalMaterialParameters;
  /** The tint of the part a move turns (strong) and of what follows it (faint); `stickers`: they glow too. */
  readonly lit: { readonly colour: string; readonly strong: number; readonly faint: number; readonly stickers: boolean };
}

/** Glossy black plastic: a low base specular keeps faces black head-on; the clearcoat catches highlights. */
export const GLOSSY: Look = {
  body: { color: '#141416', roughness: 0.42, metalness: 0, specularIntensity: 0.35, clearcoat: 0.3, clearcoatRoughness: 0.25, envMapIntensity: 0.7 },
  sticker: { roughness: 0.45, metalness: 0, specularIntensity: 0.5, clearcoat: 0.25, clearcoatRoughness: 0.3 },
  core: { color: '#0b0b0d', roughness: 0.92, metalness: 0, specularIntensity: 0.2 },
  lit: { colour: '#60a5fa', strong: 0.55, faint: 0.35, stickers: true },
};
const BLACK = new THREE.Color(0);
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

interface Piece {
  readonly group: THREE.Group;
  readonly body: THREE.MeshPhysicalMaterial[];
  readonly stickers: { material: THREE.MeshPhysicalMaterial; colour: number }[];
}

/** Read a baked mesh file: a JSON header, then per geometry its positions, normals (int8) and indices. */
async function loadMeshes(url: string, look: Look): Promise<{ pieces: Piece[]; core: THREE.Mesh[] }> {
  const buf = await (await fetch(url)).arrayBuffer();
  const n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))) as {
    geoms: [number, number, number][];
    pieces: [number, number][][];
    core: [number, number][];
  };
  let at = 4 + n;
  const take = <T>(make: new (b: ArrayBuffer, o: number, l: number) => T, bytes: number, count: number): T => {
    const out = new make(buf, at, count);
    at += bytes * count;
    at += (4 - (at % 4)) % 4;
    return out;
  };
  const geoms = head.geoms.map(([verts, idx, wide]) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(take(Float32Array, 4, 3 * verts), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(take(Int8Array, 1, 3 * verts), 3, true));
    if (idx) g.setIndex(new THREE.BufferAttribute(wide ? take(Uint32Array, 4, idx) : take(Uint16Array, 2, idx), 1));
    return g;
  });
  const material = (colour: number) => new THREE.MeshPhysicalMaterial(colour === -2 ? look.core : colour === -1 ? look.body : look.sticker);
  const pieces = head.pieces.map((parts) => {
    const group = new THREE.Group();
    const p: Piece = { group, body: [], stickers: [] };
    for (const [geom, colour] of parts) {
      const m = material(colour);
      group.add(new THREE.Mesh(geoms[geom], m));
      if (colour < 0) p.body.push(m);
      else p.stickers.push({ material: m, colour });
    }
    return p;
  });
  return { pieces, core: head.core.map(([geom, colour]) => new THREE.Mesh(geoms[geom], material(colour))) };
}

export class PuzzleView {
  readonly el: HTMLElement;
  readonly stage: Stage;
  readonly ready: Promise<void>;
  private pieces: Piece[] = [];
  private shown: readonly Mat3[] | null = null;
  private readonly badges = new THREE.Group();
  private readonly camDir = new THREE.Vector3();
  private readonly tmp = new THREE.Vector3();
  private queue: { from: readonly Mat3[]; to: readonly Mat3[]; moving: readonly number[]; ms: number; tween: Tween; done: () => void }[] = [];
  private active: { start: number; ms: number; moving: readonly number[]; q0: THREE.Quaternion[]; tween: Tween; done: () => void } | null = null;

  private readonly views: Record<string, ViewPreset>;

  constructor(meshUrl: string, views: Record<string, ViewPreset>, private readonly palette: Palette, private readonly look: Look = GLOSSY) {
    this.views = { ...views };
    this.el = document.createElement('div');
    this.el.className = 'stage';
    this.el.setAttribute('aria-label', '3D model of the puzzle. Drag to turn it around.');
    this.stage = createStage(this.el, this.views, 'corner');
    new GestureControls(this.el, this.stage, { onTap: () => {}, onGestureStart: () => {} });
    this.stage.root.add(this.badges);
    this.ready = loadMeshes(meshUrl, look).then(({ pieces, core }) => {
      this.pieces = pieces;
      for (const p of pieces) this.stage.root.add(p.group);
      for (const c of core) this.stage.root.add(c);
      this.repaint();
      if (this.shown) this.place(this.shown);
    });
    palette.onChange(() => this.repaint());
    requestAnimationFrame(this.loop);
  }

  /** Paint the stickers in the colours of the puzzle in hand. */
  private repaint(): void {
    for (const p of this.pieces) for (const s of p.stickers) s.material.color.set(this.palette.hexOf(s.colour));
  }

  private loop = (now: number) => {
    this.step(now);
    this.camDir.copy(this.stage.camera.position).normalize();
    for (const b of this.badges.children) {
      const facing = this.tmp.copy(b.position).normalize().applyQuaternion(this.stage.root.quaternion).dot(this.camDir);
      (b as CSS2DObject).element.classList.toggle('is-behind', facing < -0.2);
    }
    this.stage.frame(now);
    requestAnimationFrame(this.loop);
  };

  private place(ms: readonly Mat3[]): void {
    this.pieces.forEach((p, i) => p.group.quaternion.copy(quat(ms[i])));
  }

  mount(parent: HTMLElement): void {
    if (this.el.parentElement !== parent) parent.appendChild(this.el);
    this.stage.resize();
  }

  setView(name: string, animate = true): void {
    this.stage.setView(name, animate);
  }

  defineView(name: string, preset: ViewPreset): void {
    this.views[name] = preset;
  }

  /** Show the pieces at these matrices at once (any animation is dropped). */
  show(ms: readonly Mat3[]): void {
    for (const q of this.queue) q.done();
    this.queue = [];
    this.active = null;
    this.shown = ms;
    if (this.pieces.length) this.place(ms);
    this.highlight([]);
  }

  get busy(): boolean {
    return this.active !== null || this.queue.length > 0;
  }

  /** Animate from one set of matrices to the next; `done` runs when it has finished (or was dropped). */
  play(from: readonly Mat3[], to: readonly Mat3[], moving: readonly number[], ms: number, tween: Tween, done: () => void): void {
    this.highlight([]);
    this.queue.push({ from, to, moving, ms, tween, done });
  }

  private step(now: number): void {
    if (!this.pieces.length) return;
    if (!this.active) {
      const next = this.queue.shift();
      if (!next) return;
      this.place(next.from);
      this.shown = next.to;
      this.active = { start: now, ms: next.ms, moving: next.moving, tween: next.tween, done: next.done,
        q0: next.moving.map((i) => quat(next.from[i])) };
    }
    const a = this.active;
    const t = Math.min(1, (now - a.start) / Math.max(1, a.ms));
    a.moving.forEach((piece, k) => a.tween(piece, ease(t), a.q0[k], this.pieces[piece].group.quaternion));
    if (t >= 1) {
      this.place(this.shown!);
      this.active = null;
      a.done();
    }
  }

  /** Light up the part the next move turns (and, fainter, what it carries along). */
  highlight(pieces: readonly number[], faint: readonly number[] = []): void {
    const { colour, strong, faint: weak, stickers } = this.look.lit;
    const tint = new THREE.Color(colour);
    const level = new Map<number, number>([...faint.map((i) => [i, weak] as const), ...pieces.map((i) => [i, strong] as const)]);
    this.pieces.forEach((p, i) => {
      const l = level.get(i) ?? 0;
      for (const m of p.body) {
        m.emissive.copy(l ? tint : BLACK);
        m.emissiveIntensity = l;
      }
      for (const s of p.stickers) {
        const glow = l && stickers ? (l === strong ? 0.18 : 0.1) : 0;
        s.material.emissive.copy(glow ? s.material.color : BLACK);
        s.material.emissiveIntensity = glow;
      }
    });
  }

  /** Labels floating just outside the puzzle (photo numbers, move names). */
  setBadges(badges: readonly Badge[]): void {
    for (const b of [...this.badges.children]) {
      (b as CSS2DObject).element.remove();
      this.badges.remove(b);
    }
    for (const b of badges) {
      const el = document.createElement('div');
      el.className = 'badge3d';
      el.textContent = b.text;
      if (b.title) el.title = b.title;
      const obj = new CSS2DObject(el);
      obj.position.set(...b.at);
      this.badges.add(obj);
    }
  }
}

const M4 = new THREE.Matrix4();
export function quat(m: Mat3): THREE.Quaternion {
  M4.set(m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, 0, 0, 0, 1);
  return new THREE.Quaternion().setFromRotationMatrix(M4);
}

/** Straight at a face (normal n), slightly tilted; `up` is the face's up (default: a sensible one). */
export function faceView(n: Vec3, up?: Vec3): ViewPreset {
  const u: Vec3 = up ?? (Math.abs(n[1]) > 0.9 ? [0, 0, -Math.sign(n[1])] : [0, 1, 0]);
  const r: Vec3 = [u[1] * n[2] - u[2] * n[1], u[2] * n[0] - u[0] * n[2], u[0] * n[1] - u[1] * n[0]];
  return { rows: [[...r], [...u], [...n]], azimuth: -14, elevation: 16 };
}
