import wasmUrl from 'manifold-3d/manifold.wasm?url';
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { FACE_VIEWS, MODEL } from '../../curvy/model';
import type { EdgeName } from '../../vendor/curvy/geometry';
import type { AppliedTurn } from '../../vendor/curvy/notation';
import { CurvyAnimator } from '../../vendor/curvy/render/animator';
import { buildShapeGeometry, defaultCsgOptions, loadManifold } from '../../vendor/curvy/render/csg';
import { EdgeLabels } from '../../vendor/curvy/render/labels';
import { type CurvyVisual, buildCore, buildCurvyVisuals, setHighlight } from '../../vendor/curvy/render/meshes';
import { CurvyState } from '../../vendor/curvy/state';
import { GestureControls } from '../../vendor/render/controls';
import { type Stage, type ViewPreset, createStage } from '../../vendor/render/scene';
import { MODEL_VIEWS, PALETTE } from './model';

/**
 * The interactive 3D Curvy Copter Plus used on every screen: the 3D simulator's own meshes (curved cuts built
 * with manifold-3d once, on first use), moved between screens. Drag to rotate, pinch or Ctrl+wheel to zoom.
 * UF / UR / … labels mark the edges (as on the simulator site); badges just outside the faces can show photo
 * numbers.
 */
export class CurvyView {
  readonly el: HTMLElement;
  readonly stage: Stage;
  /** Resolves once the pieces are built; everything before it is remembered and shown then. */
  readonly ready: Promise<void>;
  private readonly views: Record<string, ViewPreset> = { ...MODEL_VIEWS };
  private visuals: CurvyVisual[] = [];
  private animator: CurvyAnimator | null = null;
  private pending: CurvyState = CurvyState.solved(MODEL);
  private readonly labels: EdgeLabels;
  private readonly badges: { obj: CSS2DObject; el: HTMLElement; dir: THREE.Vector3 }[] = [];
  private readonly camDir = new THREE.Vector3();
  private readonly tmp = new THREE.Vector3();
  private readonly stickerColour = new WeakMap<object, number>();
  onApplied: (t: AppliedTurn) => void = () => {};

  constructor() {
    this.el = document.createElement('div');
    this.el.className = 'stage cube-view';
    this.el.setAttribute('aria-label', '3D model of the puzzle. Drag to turn it around.');
    this.stage = createStage(this.el, this.views, 'corner');
    new GestureControls(this.el, this.stage, { onTap: () => {}, onGestureStart: () => {} });
    this.labels = new EdgeLabels(this.stage.root);
    const group = new THREE.Group();
    this.stage.root.add(group);
    for (const f of FACE_VIEWS) {
      const el = document.createElement('div');
      el.className = 'part-label cube-badge';
      const obj = new CSS2DObject(el);
      const [x, y, z] = f.normal;
      obj.position.set(x * 1.9, y * 1.9, z * 1.9);
      obj.visible = false;
      group.add(obj);
      this.badges.push({ obj, el, dir: new THREE.Vector3(x, y, z) });
    }
    this.ready = this.build();
    PALETTE.onChange(() => this.repaint());
    requestAnimationFrame(this.loop);
  }

  private async build(): Promise<void> {
    const wasm = await loadManifold(wasmUrl);
    const opts = defaultCsgOptions();
    const geos = MODEL.shapes.map((s) => buildShapeGeometry(wasm, s, opts));
    this.visuals = buildCurvyVisuals(MODEL, geos);
    this.stage.root.add(buildCore());
    this.animator = new CurvyAnimator(this.stage.root, this.visuals, this.pending.clone());
    this.animator.onApplied = (t) => this.onApplied(t);
    this.repaint();
  }

  /** Paint the stickers in the colours of the cube in hand (the scan's colour layout). */
  private repaint(): void {
    PALETTE.repaint(this.visuals.flatMap((v) => v.stickerMaterials), this.stickerColour);
  }

  private loop = (now: number) => {
    this.animator?.update(now);
    this.labels.update(this.stage.camera);
    this.camDir.copy(this.stage.camera.position).normalize();
    for (const b of this.badges) {
      if (!b.obj.visible) continue;
      const facing = this.tmp.copy(b.dir).applyQuaternion(this.stage.root.quaternion).dot(this.camDir);
      b.el.classList.toggle('is-behind', facing < -0.2);
    }
    this.stage.frame(now);
    requestAnimationFrame(this.loop);
  };

  mount(parent: HTMLElement): void {
    if (this.el.parentElement !== parent) parent.appendChild(this.el);
    this.stage.resize();
  }

  defineView(name: string, preset: ViewPreset): void {
    this.views[name] = preset;
  }

  setView(name: string, animate = true): void {
    this.stage.setView(name, animate);
  }

  /** Show a state at once (any running animation is dropped). */
  show(state: CurvyState): void {
    this.pending = state.clone();
    this.animator?.reset(this.visuals, state.clone());
    this.highlight(null);
  }

  get state(): CurvyState {
    return this.animator?.visualState ?? this.pending;
  }

  get busy(): boolean {
    return this.animator?.busy ?? false;
  }

  play(turn: AppliedTurn, durationMs: number): void {
    this.highlight(null);
    if (this.animator) this.animator.enqueue(turn, durationMs);
    else this.pending.apply(turn, false);
  }

  /** Light up the part a turn of `edge` would move, or nothing. */
  highlight(edge: EdgeName | null): void {
    const moving = edge ? new Set(this.state.movingPieces(edge)) : new Set<number>();
    for (const v of this.visuals) setHighlight(v, moving.has(v.pieceId) ? 'moving' : 'none');
    this.labels.setActive(edge);
  }

  showLabels(on: boolean): void {
    this.labels.setVisible(on);
  }

  /** Labels just outside faces (U D F B R L order); faces given no text get none. */
  setBadges(text: readonly (string | undefined)[], title: readonly (string | undefined)[] = []): void {
    this.badges.forEach((b, i) => {
      const t = text[i];
      b.obj.visible = !!t;
      b.el.style.display = t ? '' : 'none';
      b.el.textContent = t ?? '';
      b.el.title = title[i] ?? '';
    });
  }
}
