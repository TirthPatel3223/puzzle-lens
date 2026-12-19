import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { buildCurvyLayout } from '../src/curvy/layout';
import { EMPTY, HOME_POSES, LAYOUT, MODEL, POSITION_COUNT, facePositions, isCubeShape, observe, posesOf, stateFromPoses } from '../src/curvy/model';
import { mulberry32 } from '../src/vendor/puzzle/rng';
import { generateCurvyScramble } from '../src/vendor/curvy/scramble';
import { CurvyState } from '../src/vendor/curvy/state';

const scrambles = [1, 2, 3].map((seed) => generateCurvyScramble(MODEL, mulberry32(seed)));

describe('Curvy Copter Plus layout', () => {
  it('has 696 positions (96 on the cube), 696 poses, 500 placements and 160 positions per photo', () => {
    expect(POSITION_COUNT).toBe(696);
    expect(LAYOUT.positions.filter((p) => p.onCube).length).toBe(96);
    expect(LAYOUT.poses.length).toBe(696);
    expect(LAYOUT.placements.length).toBe(500);
    for (let f = 0; f < 6; f++) expect(facePositions(f).length).toBe(160);
  });

  it('the solved state shows 16 stickers of one colour on each face, on the home positions', () => {
    const obs = observe(HOME_POSES);
    expect(Array.from(obs)).toEqual(LAYOUT.solved);
    for (let c = 0; c < 6; c++) expect(obs.filter((v) => v === c).length).toBe(16);
    LAYOUT.positions.forEach((p, i) => expect(obs[i] !== EMPTY).toBe(p.onCube));
    expect(posesOf(CurvyState.solved(MODEL))).toEqual(HOME_POSES);
    expect(isCubeShape(HOME_POSES)).toBe(true);
  });

  it('every pose of a jumbled scramble is in the table, and converts back to the same state', () => {
    for (const s of scrambles) {
      const poses = posesOf(s.state);
      expect(isCubeShape(poses)).toBe(false);
      expect(stateFromPoses(poses).orient).toEqual(s.state.orient);
      const obs = observe(poses);
      expect(obs.filter((v) => v !== EMPTY).length).toBe(96);
    }
  });

  it('no two pieces of a real state are in conflicting placements, and every piece is in its kind', () => {
    for (const s of scrambles) {
      const poses = posesOf(s.state);
      const placements = poses.map((x) => LAYOUT.poses[x].placement);
      expect(new Set(placements).size).toBe(placements.length);
      for (const a of placements) for (const b of placements) expect(LAYOUT.placements[a].conflicts.includes(b)).toBe(false);
      poses.forEach((x, i) => expect(LAYOUT.poses[x].kind).toBe(LAYOUT.pieces[i].kind));
    }
  });
});

describe('shared/curvy/layout.json', () => {
  it('is what the engine and the facts header give now (npm run export:shared rewrites it)', async () => {
    const committed = readFileSync(join(__dirname, '..', '..', 'shared', 'curvy', 'layout.json'), 'utf8');
    expect(JSON.stringify(await buildCurvyLayout()) + '\n').toBe(committed);
  }, 120_000);
});
