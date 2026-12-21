/**
 * Bakes the Megaminx's 3D model for the app (shared/meshes/megaminx.bin), from the engine's own renderer
 * (src/vendor/megaminx/render/meshes.ts): per piece, its body (colour -1) and its stickers (colour = the face
 * index), in the piece's home frame; the core (-2). The format is the one web/src/view3d.ts reads on branch
 * production: a uint32 header length, a JSON header {geoms: [verts, indices, wide], pieces: [[geom, colour]...],
 * core}, then per geometry float32 positions, int8 normals and uint16/uint32 indices, each padded to 4 bytes.
 *
 * Run: npx vitest run --config tools/vitest.config.ts tools/bake-megaminx.gen.ts
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type * as THREE from 'three';
import { it } from 'vitest';
import { buildVisuals } from '../src/vendor/megaminx/render/meshes';
import { PIECES } from '../src/vendor/megaminx/pieces';

it('bakes shared/meshes/megaminx.bin', () => {
  const { visuals } = buildVisuals();
  const geoms: [number, number, number][] = [];
  const parts: Buffer[] = [];
  const pad = (b: Buffer) => Buffer.concat([b, Buffer.alloc((4 - (b.length % 4)) % 4)]);
  const add = (g: THREE.BufferGeometry): number => {
    const pos = g.getAttribute('position').array as Float32Array;
    g.computeVertexNormals();
    const nrm = g.getAttribute('normal').array as Float32Array;
    const n8 = Int8Array.from(nrm, (x) => Math.max(-127, Math.min(127, Math.round(x * 127))));
    const idx = g.getIndex();
    const verts = pos.length / 3;
    const wide = verts > 65535 ? 1 : 0;
    parts.push(pad(Buffer.from(Float32Array.from(pos).buffer)), pad(Buffer.from(n8.buffer)));
    if (idx) parts.push(pad(Buffer.from((wide ? Uint32Array.from(idx.array) : Uint16Array.from(idx.array)).buffer)));
    geoms.push([verts, idx ? idx.count : 0, wide]);
    return geoms.length - 1;
  };
  const pieces: [number, number][][] = [];
  const core: [number, number][] = [];
  for (const v of visuals) {
    const meshes = v.group.children as THREE.Mesh[];
    if (PIECES[v.piece].kind === 'core') {
      core.push([add(meshes[0].geometry), -2]);
      continue;
    }
    const list: [number, number][] = [[add(meshes[0].geometry), -1]];
    PIECES[v.piece].stickers.forEach((s, k) => list.push([add(meshes[1 + k].geometry), s.face]));
    pieces.push(list);
  }
  let json = JSON.stringify({ geoms, pieces, core });
  while ((4 + Buffer.byteLength(json)) % 4) json += ' ';           // the geometry data starts 4-aligned
  const head = Buffer.from(json);
  const len = Buffer.alloc(4);
  len.writeUInt32LE(head.length);
  const out = Buffer.concat([len, head, ...parts]);
  const dir = join(__dirname, '..', '..', 'shared', 'meshes');
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'megaminx.bin'), out);
  console.log(`megaminx.bin: ${pieces.length} pieces, ${geoms.length} geometries, ${(out.length / 1e6).toFixed(2)} MB`);
});
