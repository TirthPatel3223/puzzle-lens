/**
 * Writes the files both sides share, from the engines:
 *   shared/maltese/solver_map.json   the dictionary between the 3D engine and the solver's 144 array
 *   shared/maltese/layout.json       pieces, what they show, moves and rotations, for the Python side
 *   shared/tangram/layout.json       positions, cells, placements, moves and the two photo views
 *   shared/curvy/layout.json         poses, positions, placements and their conflicts, and the six photo views
 *   shared/megaminx/layout.json      positions, pieces, the 24 face turns and the twelve photo views
 *                                    (from the engine and shared/curvy/facts_header.json, the solver's pose table)
 *
 * Run: npm run export:shared        (after tools/export_solver_tables.py if the Maltese solver tables changed)
 * The tests then check that the committed files still match the engines.
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { it } from 'vitest';
import { buildLayout } from '../src/maltese/layout';
import { type SolverTables, deriveSolverMap } from '../src/maltese/solverMap';
import { buildCurvyLayout } from '../src/curvy/layout';
import { buildTangramLayout } from '../src/tangram/layout';
import { buildMegaminxLayout } from '../src/megaminx/layout';

const SHARED = join(__dirname, '..', '..', 'shared');

it('writes shared/maltese', () => {
  const dir = join(SHARED, 'maltese');
  const tables = JSON.parse(readFileSync(join(dir, 'solver_tables.json'), 'utf8')) as SolverTables;
  const d = deriveSolverMap(tables);
  writeFileSync(join(dir, 'solver_map.json'), JSON.stringify(d.map) + '\n');
  writeFileSync(join(dir, 'layout.json'), JSON.stringify(buildLayout()) + '\n');
  const moves = Object.entries(d.map.moves)
    .filter(([k]) => !k.endsWith("'"))
    .map(([k, v]) => `${k} = ${v.face}${v.amount < 0 ? "'" : ''}`)
    .join(', ');
  console.log(`solver moves: ${moves}; gear rotation = ${d.map.gearSign > 0 ? '+' : '-'}quarter + offset`);
  console.log(`fitting relabellings: cells ${d.cellChoices.join(' x ')}, gears ${d.gearChoices}`);
});

it('writes shared/tangram', () => {
  const dir = join(SHARED, 'tangram');
  mkdirSync(dir, { recursive: true });
  const layout = buildTangramLayout();
  writeFileSync(join(dir, 'layout.json'), JSON.stringify(layout) + '\n');
  console.log(`tangram: ${layout.positions.length} positions, ${layout.cells.length} cells, ${layout.placements.length} placements`);
});

it('writes shared/curvy', async () => {
  const dir = join(SHARED, 'curvy');
  mkdirSync(dir, { recursive: true });
  const layout = await buildCurvyLayout();
  writeFileSync(join(dir, 'layout.json'), JSON.stringify(layout) + '\n');
  const conflicts = layout.placements.reduce((n, p) => n + p.conflicts.length, 0) / 2;
  const perFace = layout.faces.map((f) => layout.positions.filter((p) => p.normal[0] * f.normal[0] + p.normal[1] * f.normal[1] + p.normal[2] * f.normal[2] >= layout.faceMinCos).length);
  console.log(`curvy: ${layout.positions.length} positions (${layout.positions.filter((p) => p.onCube).length} on the cube), ${layout.poses.length} poses, ${layout.placements.length} placements, ${conflicts} conflicting pairs; positions per photo ${perFace.join(' ')}`);
}, 600_000);

it('writes shared/megaminx', () => {
  const dir = join(SHARED, 'megaminx');
  mkdirSync(dir, { recursive: true });
  const layout = buildMegaminxLayout();
  writeFileSync(join(dir, 'layout.json'), JSON.stringify(layout) + '\n');
  const perFace = layout.faces.map((f) => layout.positions.filter((p) => p.normal[0] * f.normal[0] + p.normal[1] * f.normal[1] + p.normal[2] * f.normal[2] >= layout.faceMinCos).length);
  console.log(`megaminx: ${layout.positions.length} positions, ${layout.pieces.length} pieces, ${layout.moves.length} moves; positions per photo ${perFace.join(' ')}`);
});
