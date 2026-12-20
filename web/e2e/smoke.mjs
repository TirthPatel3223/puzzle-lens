// A visitor in a real browser (Chromium): for each puzzle, open the site, type a scrambled state, check it, solve it,
// and time each step; with SCANS_DIR, also upload a real scan's six photos and read them first. Each puzzle starts in
// a fresh browser profile on disk (an empty cache, as a first visit); REPEAT=2 does it once more in the same profile,
// as a returning visitor whose browser kept the files. A puzzle's networks are downloaded when the visitor presses its
// download button: the visitor does that first (a returning visitor finds them kept, and has no button to press).
//
//   docker compose run --rm browser                         (in Docker: see docker-compose.yml)
//   SITE_URL=http://localhost:4173 BROWSER_CHANNEL=chrome node smoke.mjs     (your own Chrome, against npm run preview)
//
// Environment: SITE_URL (default http://localhost:8080), BROWSER_CHANNEL (chrome, msedge: an installed browser instead
// of Playwright's Chromium), HEADED=1, REPEAT (default 1), ONLY=maltese,tangram,curvy, SCANS_DIR (real scans:
// <dir>/<puzzle>/[pending/]<scan>/shot0..5.jpg; the Maltese Gear Cube's may be in <dir>/pending), OUT_DIR (a JSON
// report), TIMEOUT_S (per step, default 300), CPUS (the browser reports this many cores, as a computer with that many
// would, and the app sizes its threads from it; docker-compose.yml sets it to the container's CPU limit). Exits 1 when
// any step fails.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { request, createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from 'playwright-core';

const TARGET = (process.env.SITE_URL ?? 'http://localhost:8080').replace(/\/$/, '');
/** Where the browser opens the site: TARGET, or a relay to it on localhost (see relay()). */
let SITE = TARGET;
const REPEAT = Math.max(1, Number(process.env.REPEAT ?? 1));
const TIMEOUT = 1000 * Number(process.env.TIMEOUT_S ?? 300);
const ONLY = process.env.ONLY ? process.env.ONLY.split(',') : null;
const CPUS = Number(process.env.CPUS) || null;

/** Scrambled states the app can be given by hand (from 300-500 random moves). */
const PUZZLES = [
  { key: 'tangram', id: 'tangram-cube-extreme', name: 'Tangram Cube Extreme',
    typed: "U2 F D' R U L D2 F U' R D L U2 F D R' U' L D F U2 R D' L U F D2 R U L' D F" },
  { key: 'maltese', id: 'maltese-gear-cube', name: 'Maltese Gear Cube',
    typed: '0 2 2 0 0 0 0 5 0 0 0 5 1 3 3 2 2 3 3 5 5 2 2 0 1 1 1 3 1 4 0 5 3 3 3 5 3 5 3 4 3 5 3 1 0 1 1 1 4 4 0 1 4 4 4 0 4 2 2 2 3 2 2 3 4 4 4 4 5 1 1 5 5 1 1 1 4 4 4 2 5 2 0 3 5 5 5 3 5 2 2 0 0 4 1 2 4 0 2 3 5 1 3 5 2 0 2 3 4 4 1 3 4 1 1 0 5 2 5 0 3 1 0 2 0 2 2 2 1 2 1 3 0 2 3 3 0 2 3 0 3 0 2 3' },
  { key: 'curvy', id: 'curvy-copter-plus', name: 'Curvy Copter Plus',
    typed: '0 257 70 71 4 5 138 298 8 9 435 11 299 129 240 259 12 86 18 596 20 130 37 243 143 141 262 142 301 180 23 31 32 33 260 244 25 22 261 39 459 41 242 24 44 134 61 666 146 144 385 145 303 183 47 55 56 57 263 247 457 46 264 63 636 65 245 48' },
].filter((p) => !ONLY || ONLY.includes(p.key));

/** The first real scan (six photos) for a puzzle in SCANS_DIR, or null. */
function scanFor(key) {
  const root = process.env.SCANS_DIR;
  if (!root || !existsSync(root)) return null;
  const dirs = [join(root, key), join(root, key, 'pending'), ...(key === 'maltese' ? [join(root, 'pending')] : [])];
  for (const d of dirs) {
    if (!existsSync(d)) continue;
    const shots = (dir) => [0, 1, 2, 3, 4, 5].map((k) => join(dir, `shot${k}.jpg`));
    if (shots(d).every(existsSync)) return { id: d, files: shots(d) };
    for (const sub of readdirSync(d).sort()) {
      const s = join(d, sub);
      if (shots(s).every(existsSync)) return { id: sub, files: shots(s) };
    }
  }
  return null;
}

const seconds = (t0) => Math.round((performance.now() - t0) / 100) / 10;
const mb = (b) => Math.round(b / 1e5) / 10;

async function waitForSite() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`${SITE}/`);
      if (r.ok) return r;
    } catch {}
    await new Promise((r) => setTimeout(r, 1000));
  }
  throw new Error(`the site at ${SITE} does not answer`);
}

/** Wait for the Check step's verdict, then the solve; times and the app's own summary. */
async function checkAndSolve(page, row) {
  let t = performance.now();
  const solveBtn = page.getByRole('button', { name: 'Solve it' });
  await solveBtn.waitFor({ timeout: TIMEOUT });
  row.verdict = (await page.locator('.card').first().innerText()).replace(/\s+/g, ' ').slice(0, 140);
  row.checkS = seconds(t);
  if (await solveBtn.isDisabled()) throw new Error(`not solvable: ${row.verdict}`);
  t = performance.now();
  await solveBtn.click();
  const done = page.getByText(/found in [\d.]+ s/);
  const failed = page.locator('.t-problem');
  await Promise.race([done.waitFor({ timeout: TIMEOUT }), failed.waitFor({ timeout: TIMEOUT })]);
  if (await failed.count()) throw new Error(`solve failed: ${await failed.first().innerText()}`);
  row.solveS = seconds(t);
  row.summary = (await done.first().innerText()).trim();
  row.solverS = Number(/found in ([\d.]+) s/.exec(row.summary)?.[1]);
  if (await page.getByText('does not solve the 3D model').count()) throw new Error('the solution does not solve the 3D model');
}

async function visit(context, p, mode, run) {
  const page = await context.newPage();
  const row = { puzzle: p.name, mode, run, ok: false };
  const errors = [];
  page.on('console', (m) => m.type() === 'error' && !/\[W:onnxruntime/.test(m.text()) && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  let t = performance.now();
  try {
    if (CPUS) {
      // the page's navigator.hardwareConcurrency; the worker that solves takes its thread count (min(4, cores), as the
      // app picks it) from the address, which it reads
      const cdp = await context.newCDPSession(page);
      await cdp.send('Emulation.setHardwareConcurrencyOverride', { hardwareConcurrency: CPUS });
    }
    await page.goto(`${SITE}/?puzzle=${p.id}${CPUS ? `&threads=${Math.min(4, CPUS)}` : ''}`);
    await page.getByRole('button', { name: 'Check it' }).waitFor({ timeout: TIMEOUT });
    row.loadS = seconds(t);
    // The puzzle's networks: kept from a visit before, or downloaded now.
    const download = page.getByRole('button', { name: /^Download the networks/ });
    await Promise.race([download.waitFor({ timeout: TIMEOUT }), page.locator('.photos:not(.is-locked)').waitFor({ timeout: TIMEOUT })]);
    if (await download.count()) {
      t = performance.now();
      await download.click();
      await page.locator('.photos:not(.is-locked)').waitFor({ timeout: TIMEOUT });
      row.downloadS = seconds(t);
    }
    t = performance.now();
    if (run === 1 && mode === 'typed') {
      row.env = await page.evaluate(async () => ({
        crossOriginIsolated: globalThis.crossOriginIsolated, cpus: navigator.hardwareConcurrency, memoryGB: navigator.deviceMemory ?? null,
        threads: globalThis.crossOriginIsolated ? Number(new URLSearchParams(location.search).get('threads')) || Math.min(4, navigator.hardwareConcurrency || 1) : 1,
        webgpu: 'gpu' in navigator ? !!(await navigator.gpu.requestAdapter().catch(() => null)) : false, userAgent: navigator.userAgent,
      }));
    }
    if (mode === 'typed') {
      await page.locator('textarea').fill(p.typed);
      await page.getByRole('button', { name: 'Check it' }).click();
    } else {
      const scan = scanFor(p.key);
      row.scan = scan.id;
      await page.locator('input[type=file]').setInputFiles(scan.files);
      const read = page.getByRole('button', { name: 'Read the puzzle' });
      await page.waitForFunction(() => [...document.querySelectorAll('button')].some((b) => b.textContent === 'Read the puzzle' && !b.disabled), null, { timeout: TIMEOUT });
      row.photosS = seconds(t);
      t = performance.now();
      await read.click();
      await page.getByRole('button', { name: 'Solve it' }).waitFor({ timeout: TIMEOUT });
      row.readS = seconds(t);
    }
    await checkAndSolve(page, row);
    row.ok = true;
  } catch (err) {
    row.error = String(err?.message ?? err).split('\n')[0];
  }
  row.errors = errors.slice(0, 5);
  await page.close();
  return row;
}

/**
 * Plain http is a secure context only on localhost. Anywhere else (http://site, inside Docker) the browser has no
 * Cache Storage and no crypto.subtle, and ignores the isolation headers, unlike a visitor on the deployed https site.
 * So the browser opens the site through a relay on localhost that passes every request on as it is.
 */
async function relay() {
  const host = new URL(TARGET).hostname;
  if (!TARGET.startsWith('http:') || ['localhost', '127.0.0.1', '[::1]'].includes(host)) return;
  const server = createServer((req, res) => {
    const up = request(new URL(req.url, TARGET), { method: req.method, headers: { ...req.headers, host: new URL(TARGET).host } }, (r) => {
      res.writeHead(r.statusCode ?? 502, r.headers);
      r.pipe(res);
    });
    up.on('error', () => res.writeHead(502).end());
    req.pipe(up);
  });
  await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
  SITE = `http://localhost:${server.address().port}`;
  server.unref();
}

async function main() {
  await relay();
  const home = await waitForSite();
  const headers = Object.fromEntries(['cross-origin-opener-policy', 'cross-origin-embedder-policy'].map((h) => [h, home.headers.get(h)]));
  const launch = { channel: process.env.BROWSER_CHANNEL || undefined, headless: !process.env.HEADED, viewport: { width: 1280, height: 900 } };
  const rows = [];
  for (const p of PUZZLES) {
    for (const mode of ['typed', ...(scanFor(p.key) ? ['photos'] : [])]) {
      // a profile on disk, so the browser caches big files as a person's browser does (an incognito-like context's
      // memory cache drops files this size)
      const profile = mkdtempSync(join(tmpdir(), 'puzzle-lens-'));
      const context = await chromium.launchPersistentContext(profile, launch);
      let bytes = 0;
      let files = new Map();
      context.on('requestfinished', async (r) => {
        try {
          const s = await r.sizes();
          const n = s.responseBodySize + s.responseHeadersSize;
          bytes += n;
          const name = new URL(r.url()).pathname.replace(/^\//, '');
          files.set(name, (files.get(name) ?? 0) + n);
        } catch {}
      });
      for (let run = 1; run <= REPEAT; run++) {
        const before = bytes;
        files = new Map();
        const row = await visit(context, p, mode, run);
        await new Promise((r) => setTimeout(r, 300));
        row.downloadedMB = mb(bytes - before);
        row.largest = [...files].sort((a, b) => b[1] - a[1]).slice(0, 8).filter(([, n]) => n > 1e5).map(([f, n]) => `${f} ${mb(n)} MB`);
        rows.push(row);
        console.log(`${row.ok ? 'ok  ' : 'FAIL'} ${p.name} (${mode}, ${run === 1 ? 'first visit' : 'repeat visit'})` +
          (row.loadS != null ? `  load ${row.loadS} s` : '') + (row.downloadS != null ? `  networks downloaded ${row.downloadS} s` : '') + (row.readS != null ? `  photos read ${row.readS} s` : '') +
          (row.checkS != null ? `  check ${row.checkS} s` : '') + (row.solveS != null ? `  solve ${row.solveS} s` : '') +
          `  ${row.downloadedMB} MB` + (row.summary ? `\n     ${row.summary}` : '') + (row.error ? `\n     ${row.error}` : '') +
          (row.errors.length ? `\n     console: ${row.errors.join(' | ')}` : ''));
        if (row.env) console.log(`     browser: cross-origin isolated ${row.env.crossOriginIsolated}, ${row.env.cpus} CPUs, ${row.env.threads} solver threads, WebGPU ${row.env.webgpu}`);
        if (row.largest.length) console.log(`     largest downloads: ${row.largest.join(', ')}`);
      }
      await context.close();
      rmSync(profile, { recursive: true, force: true });
    }
  }
  const report = { site: TARGET, at: new Date().toISOString(), cpus: CPUS, headers, rows };
  if (process.env.OUT_DIR) {
    mkdirSync(process.env.OUT_DIR, { recursive: true });
    const f = join(process.env.OUT_DIR, `report-${report.at.replace(/[:.]/g, '-')}.json`);
    writeFileSync(f, JSON.stringify(report, null, 1));
    console.log(`report: ${f}`);
  }
  if (!headers['cross-origin-embedder-policy']) console.log('warning: the site is not cross-origin isolated (no COOP/COEP headers): WebAssembly runs on one thread');
  process.exit(rows.every((r) => r.ok) ? 0 : 1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
