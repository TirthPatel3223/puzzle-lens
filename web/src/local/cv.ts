/**
 * The few OpenCV operations the scanner uses, in TypeScript: resizing (INTER_AREA / INTER_LINEAR), perspective and
 * affine warps (bilinear, border replicated, OpenCV's convention that pixel i's centre is at i), the four-point
 * homography, the camera pose of a planar target (IPPE, as cv2.solvePnPGeneric with SOLVEPNP_IPPE) and projection.
 * Pictures are RGB, 3 bytes per pixel, row-major.
 */

export interface Picture {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8ClampedArray;
}

export type M3 = number[][];
export type P2 = [number, number];
export type P3 = [number, number, number];

export const picture = (width: number, height: number): Picture => ({ width, height, data: new Uint8ClampedArray(width * height * 3) });

// ------------------------------------------------------------------------------------------ 3x3 matrices

export const mul3 = (a: M3, b: M3): M3 => [0, 1, 2].map((i) => [0, 1, 2].map((j) => a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]));
export const mulV3 = (m: M3, v: readonly number[]): P3 => [0, 1, 2].map((i) => m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]) as P3;
export const transpose3 = (m: M3): M3 => [0, 1, 2].map((i) => [m[0][i], m[1][i], m[2][i]]);

export function inv3(m: M3): M3 {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
}

/** Map a point through a homography. */
export function apply3(m: M3, x: number, y: number): P2 {
  const w = m[2][0] * x + m[2][1] * y + m[2][2];
  return [(m[0][0] * x + m[0][1] * y + m[0][2]) / w, (m[1][0] * x + m[1][1] * y + m[1][2]) / w];
}

/** Solve A x = b (n x n, Gaussian elimination with partial pivoting). */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}

/** cv2.getPerspectiveTransform: the homography taking four points src to dst. With more than four points (the
 * Megaminx's five corners), the least-squares one (h33 = 1), as scanner/megaminx/vision.py ``homography``. */
export function perspectiveTransform(src: readonly (readonly number[])[], dst: readonly (readonly number[])[]): M3 {
  if (src.length > 4) {
    const A: number[][] = [], b: number[] = [];
    for (let i = 0; i < src.length; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]);
      b.push(u);
      A.push([0, 0, 0, x, y, 1, -x * v, -y * v]);
      b.push(v);
    }
    const AtA = [0, 1, 2, 3, 4, 5, 6, 7].map((r) => [0, 1, 2, 3, 4, 5, 6, 7].map((c) => A.reduce((s, row) => s + row[r] * row[c], 0)));
    const Atb = [0, 1, 2, 3, 4, 5, 6, 7].map((r) => A.reduce((s, row, i) => s + row[r] * b[i], 0));
    const h = solve(AtA, Atb);
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  }
  const A: number[][] = [], b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]);
    b.push(v);
  }
  const h = solve(A, b);
  return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
}

// ------------------------------------------------------------------------------------------ resampling

/** OpenCV's area table along one axis: for each output pixel, (source pixel, weight) pairs. */
function areaTable(src: number, dst: number): { idx: Int32Array; w: Float64Array; start: Int32Array } {
  const scale = src / dst;
  const idx: number[] = [], w: number[] = [], start = new Int32Array(dst + 1);
  for (let d = 0; d < dst; d++) {
    const f0 = d * scale, f1 = f0 + scale;
    const s0 = Math.ceil(f0 - 1e-9), s1 = Math.floor(f1 + 1e-9);
    start[d] = idx.length;
    if (s0 - f0 > 1e-3) { idx.push(s0 - 1); w.push((s0 - f0) / Math.min(scale, src - f0)); }
    for (let s = s0; s < s1; s++) { idx.push(s); w.push(1 / Math.min(scale, src - f0)); }
    if (f1 - s1 > 1e-3 && s1 < src) { idx.push(s1); w.push(Math.min(Math.min(f1 - s1, 1), src - s1) / Math.min(scale, src - f0)); }
  }
  start[dst] = idx.length;
  return { idx: Int32Array.from(idx), w: Float64Array.from(w), start };
}

/** cv2.resize with INTER_AREA (for shrinking; it averages every source pixel the output pixel covers). */
export function resizeArea(img: Picture, nw: number, nh: number): Picture {
  if (nw >= img.width && nh >= img.height) return resizeLinear(img, nw, nh);
  const tx = areaTable(img.width, nw), ty = areaTable(img.height, nh);
  const rows = new Float64Array(img.height * nw * 3);
  for (let y = 0; y < img.height; y++)
    for (let x = 0; x < nw; x++)
      for (let k = tx.start[x]; k < tx.start[x + 1]; k++) {
        const s = (y * img.width + tx.idx[k]) * 3, d = (y * nw + x) * 3, wt = tx.w[k];
        rows[d] += img.data[s] * wt;
        rows[d + 1] += img.data[s + 1] * wt;
        rows[d + 2] += img.data[s + 2] * wt;
      }
  const out = picture(nw, nh);
  const acc = new Float64Array(3);
  for (let y = 0; y < nh; y++)
    for (let x = 0; x < nw; x++) {
      acc.fill(0);
      for (let k = ty.start[y]; k < ty.start[y + 1]; k++) {
        const s = (ty.idx[k] * nw + x) * 3, wt = ty.w[k];
        acc[0] += rows[s] * wt;
        acc[1] += rows[s + 1] * wt;
        acc[2] += rows[s + 2] * wt;
      }
      const d = (y * nw + x) * 3;
      out.data[d] = Math.round(acc[0]);
      out.data[d + 1] = Math.round(acc[1]);
      out.data[d + 2] = Math.round(acc[2]);
    }
  return out;
}

/** cv2.resize with INTER_LINEAR. */
export function resizeLinear(img: Picture, nw: number, nh: number): Picture {
  const sx = img.width / nw, sy = img.height / nh;
  return remap(img, nw, nh, (x, y) => [(x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5]);
}

/** Bilinear sampling of every output pixel at map(x, y) in the source, the border replicated. */
function remap(img: Picture, w: number, h: number, map: (x: number, y: number) => P2): Picture {
  const out = picture(w, h);
  const W = img.width, H = img.height, src = img.data, dst = out.data;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const [fx, fy] = map(x, y);
      sample(src, W, H, fx, fy, dst, (y * w + x) * 3);
    }
  return out;
}

function sample(src: Uint8ClampedArray, W: number, H: number, fx: number, fy: number, dst: Uint8ClampedArray, d: number): void {
  if (!Number.isFinite(fx) || !Number.isFinite(fy)) {
    fx = 0;
    fy = 0;
  }
  const x0 = Math.floor(fx), y0 = Math.floor(fy);
  const ax = fx - x0, ay = fy - y0;
  const xa = x0 < 0 ? 0 : x0 >= W ? W - 1 : x0, xb = x0 + 1 < 0 ? 0 : x0 + 1 >= W ? W - 1 : x0 + 1;
  const ya = y0 < 0 ? 0 : y0 >= H ? H - 1 : y0, yb = y0 + 1 < 0 ? 0 : y0 + 1 >= H ? H - 1 : y0 + 1;
  const p00 = (ya * W + xa) * 3, p01 = (ya * W + xb) * 3, p10 = (yb * W + xa) * 3, p11 = (yb * W + xb) * 3;
  const w00 = (1 - ax) * (1 - ay), w01 = ax * (1 - ay), w10 = (1 - ax) * ay, w11 = ax * ay;
  for (let c = 0; c < 3; c++) dst[d + c] = Math.round(src[p00 + c] * w00 + src[p01 + c] * w01 + src[p10 + c] * w10 + src[p11 + c] * w11);
}

/** cv2.warpPerspective(img, h, (size, size), INTER_LINEAR | WARP_INVERSE_MAP, BORDER_REPLICATE): h maps output
 * pixels to the source. */
export function warp(img: Picture, h: M3, size: number): Picture {
  return remap(img, size, size, (x, y) => apply3(h, x, y));
}

/** cv2.warpAffine(img, m, (size, size), ..., BORDER_REPLICATE) with m mapping the source to the output (OpenCV treats
 * INTER_AREA as linear here). */
export function warpAffine(img: Picture, m: number[][], size: number): Picture {
  const inv = inv3([m[0], m[1], [0, 0, 1]]);
  return remap(img, size, size, (x, y) => apply3(inv, x, y));
}

/** Copy of a picture with its own buffer. */
export const clone = (img: Picture): Picture => ({ width: img.width, height: img.height, data: img.data.slice() });

// ------------------------------------------------------------------------------------------ the camera

/** A camera looking at a face: project(points in the face frame) -> pixels. */
export class Pose {
  constructor(readonly K: M3, readonly R: M3, readonly t: P3) {}

  project(points: readonly (readonly number[])[]): P2[] {
    const [[fx, , cx], [, fy, cy]] = this.K;
    return points.map((p) => {
      const c = mulV3(this.R, p);
      const X = c[0] + this.t[0], Y = c[1] + this.t[1], Z = c[2] + this.t[2];
      return [fx * (X / Z) + cx, fy * (Y / Z) + cy];
    });
  }
}

function rotateVecToZ(a: P3): M3 {
  const n = Math.hypot(a[0], a[1], a[2]);
  const ax = a[0] / n, ay = a[1] / n, c = a[2] / n;
  if (Math.abs(1 + c) < 1.1920929e-7) return [[1, 0, 0], [0, 1, 0], [0, 0, -1]];
  const d = 1 / (1 + c);
  return [[-ax * ax * d + 1, -ax * ay * d, -ax], [-ax * ay * d, -ay * ay * d + 1, -ay], [ax, ay, 1 - (ax * ax + ay * ay) * d]];
}

/** IPPE's two rotations from the homography's Jacobian (j) at the origin and the origin's image (p, q). */
function ippeRotations(j00: number, j01: number, j10: number, j11: number, p: number, q: number): [M3, M3] {
  const Rv = transpose3(rotateVecToZ([p, q, 1]));
  const [[rv00, rv01], [rv10, rv11], [rv20, rv21]] = Rv;
  const b00 = rv00 - p * rv20, b01 = rv01 - p * rv21, b10 = rv10 - q * rv20, b11 = rv11 - q * rv21;
  const dtinv = 1 / (b00 * b11 - b01 * b10);
  const bi00 = dtinv * b11, bi01 = -dtinv * b01, bi10 = -dtinv * b10, bi11 = dtinv * b00;
  const a00 = bi00 * j00 + bi01 * j10, a01 = bi00 * j01 + bi01 * j11, a10 = bi10 * j00 + bi11 * j10, a11 = bi10 * j01 + bi11 * j11;
  const ata00 = a00 * a00 + a10 * a10, ata01 = a00 * a01 + a10 * a11, ata11 = a01 * a01 + a11 * a11;
  const gamma = Math.sqrt(0.5 * (ata00 + ata11 + Math.sqrt((ata00 - ata11) ** 2 + 4 * ata01 * ata01)));
  const r00 = a00 / gamma, r01 = a01 / gamma, r10 = a10 / gamma, r11 = a11 / gamma;
  const b0 = Math.sqrt(Math.max(0, 1 - r00 * r00 - r10 * r10));
  let b1 = Math.sqrt(Math.max(0, 1 - r01 * r01 - r11 * r11));
  if (-r00 * r01 - r10 * r11 < 0) b1 = -b1;
  const make = (s: number): M3 => {
    const c0 = [r00, r10, s * b0], c1 = [r01, r11, s * b1];
    const c2 = [c0[1] * c1[2] - c0[2] * c1[1], c0[2] * c1[0] - c0[0] * c1[2], c0[0] * c1[1] - c0[1] * c1[0]];
    const Rt = [[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]];
    return mul3(Rv, Rt);
  };
  return [make(1), make(-1)];
}

/** Least-squares translation for a rotation, object points on z = 0 and normalised image points. */
function ippeTranslation(R: M3, obj: readonly (readonly number[])[], uv: readonly P2[]): P3 {
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
  obj.forEach((P, i) => {
    const [u, v] = uv[i];
    const rp = mulV3(R, P);
    const rows: [number[], number][] = [[[1, 0, -u], u * rp[2] - rp[0]], [[0, 1, -v], v * rp[2] - rp[1]]];
    for (const [a, y] of rows) for (let r = 0; r < 3; r++) { b[r] += a[r] * y; for (let c = 0; c < 3; c++) A[r][c] += a[r] * a[c]; }
  });
  return solve(A, b) as P3;
}

export interface PoseCandidate { R: M3; t: P3; error: number }

/** cv2.solvePnPGeneric with SOLVEPNP_IPPE for four points of the plane z = 0 centred on the origin: both poses, the
 * better (smaller reprojection error) first. */
export function ippe(ref: readonly P3[], pts: readonly P2[], K: M3): PoseCandidate[] {
  const Ki = inv3(K);
  const uv = pts.map(([x, y]) => apply3(Ki, x, y));
  const H = perspectiveTransform(ref.map((r) => [r[0], r[1]]), uv);
  const j00 = H[0][0] - H[2][0] * H[0][2], j01 = H[0][1] - H[2][1] * H[0][2], j10 = H[1][0] - H[2][0] * H[1][2], j11 = H[1][1] - H[2][1] * H[1][2];
  const out = ippeRotations(j00, j01, j10, j11, H[0][2], H[1][2]).map((R) => {
    const t = ippeTranslation(R, ref, uv);
    const proj = new Pose(K, R, t).project(ref);
    const error = Math.sqrt(proj.reduce((s, p, i) => s + (p[0] - pts[i][0]) ** 2 + (p[1] - pts[i][1]) ** 2, 0) / (2 * ref.length));
    return { R, t, error };
  });
  return out.sort((a, b) => a.error - b.error);
}

export const quadSide = (q: readonly P2[]): number => q.reduce((s, p, i) => s + Math.hypot(q[(i + 1) % q.length][0] - p[0], q[(i + 1) % q.length][1] - p[1]), 0) / q.length;

/** The camera's pose from four points ``ref`` of the face plane (centred, z = 0) seen at ``pts`` (scanner/vision.py
 * face_pose): an assumed 60° lens; the solution with the face in front of the camera and facing it wins. ``robust``:
 * if neither does, a face-on guess, so a bad photo reads badly instead of stopping a scan. */
export function facePose(ref: readonly P3[], pts: readonly P2[], width: number, height: number, robust = false, fovDeg = 60): Pose {
  const f = Math.max(width, height) / 2 / Math.tan((fovDeg * Math.PI) / 360);
  const K: M3 = [[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]];
  let best: { score: number; R: M3; t: P3 } | null = null;
  let cands: PoseCandidate[] = [];
  try {
    cands = ippe(ref, pts, K);
  } catch {
    if (!robust) throw new Error('no camera pose fits those points');
  }
  for (const c of cands) {
    const facing = c.R[0][2] * -c.t[0] + c.R[1][2] * -c.t[1] + c.R[2][2] * -c.t[2] > 0 && c.t[2] > 0;
    const finite = c.R.flat().every(Number.isFinite) && c.t.every(Number.isFinite);
    if (!finite || (robust && !facing)) continue;
    const score = c.error + (facing ? 0 : 1e6);
    if (!best || score < best.score) best = { score, R: c.R, t: c.t };
  }
  if (!best) {
    const c = [0, 1].map((k) => (pts[0][k] + pts[1][k] + pts[2][k] + pts[3][k]) / 4);
    const z = (K[0][0] * Math.SQRT2) / Math.max(1, quadSide(pts));
    const up = [pts[0][0] - c[0], pts[0][1] - c[1]];
    const roll = Math.hypot(up[0], up[1]) > 1e-6 ? Math.atan2(up[0], -up[1]) : 0;
    const Rz: M3 = [[Math.cos(roll), -Math.sin(roll), 0], [Math.sin(roll), Math.cos(roll), 0], [0, 0, 1]];
    best = { score: 0, R: mul3(Rz, [[1, 0, 0], [0, -1, 0], [0, 0, -1]]), t: [((c[0] - K[0][2]) * z) / K[0][0], ((c[1] - K[1][2]) * z) / K[1][1], z] };
  }
  return new Pose(K, best.R, best.t);
}

/** 3x3 map from the pixels of a ``size`` square to [-half, half]² of a plane (x right, y up). */
export const planeMap = (size: number, half: number): M3 => [[(2 * half) / size, 0, -half + half / size], [0, (-2 * half) / size, half - half / size], [0, 0, 1]];

/** Pixels of a square showing [-half, half]² of the face plane -> the photo, from 4 reference points. */
export const planeHomography = (ref: readonly (readonly number[])[], quad: readonly P2[], size: number, half: number): M3 =>
  mul3(perspectiveTransform(ref.map((r) => [r[0], r[1]]), quad), planeMap(size, half));
