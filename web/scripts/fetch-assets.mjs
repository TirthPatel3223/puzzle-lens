// Puts the networks and solvers (web/public/models, web/public/solver: too big for git) in place from the GitHub
// release that web/assets.json names, and checks every file against its SHA-256. A file already there with the right
// checksum is kept, so a checkout that has them downloads nothing. Vercel runs this before the build (vercel.json).
//
//   npm run assets                 download what is missing or different
//   npm run assets -- --check      only check, download nothing (exit 1 if a file is missing or different)
//
// The release and web/assets.json are made on branch slim-app: tools/release_assets.py.
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const web = join(dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(readFileSync(join(web, 'assets.json'), 'utf8'));
const pub = process.env.ASSETS_DIR ?? join(web, 'public'); // ASSETS_DIR: somewhere else, to try a release
const checkOnly = process.argv.includes('--check');
const base = `https://github.com/${manifest.repo}/releases/download/${manifest.tag}/`;

function sha256(file) {
  return new Promise((resolve, reject) => {
    const h = createHash('sha256');
    createReadStream(file).on('data', (d) => h.update(d)).on('error', reject).on('end', () => resolve(h.digest('hex')));
  });
}

async function present(f) {
  const file = join(pub, f.path);
  return existsSync(file) && statSync(file).size === f.size && (await sha256(file)) === f.sha256;
}

async function download(f) {
  const file = join(pub, f.path);
  const part = `${file}.part`;
  mkdirSync(dirname(file), { recursive: true });
  for (let attempt = 1; ; attempt++) {
    try {
      const res = await fetch(base + encodeURIComponent(f.asset), { redirect: 'follow' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const bytes = Buffer.from(await res.arrayBuffer());
      const got = createHash('sha256').update(bytes).digest('hex');
      if (bytes.length !== f.size || got !== f.sha256) throw new Error(`checksum mismatch (${bytes.length} bytes)`);
      writeFileSync(part, bytes);
      renameSync(part, file);
      return;
    } catch (err) {
      rmSync(part, { force: true });
      if (attempt === 3) throw new Error(`${f.path} (${base}${f.asset}): ${err.message}`);
      await new Promise((r) => setTimeout(r, 2000 * attempt));
    }
  }
}

async function main() {
  const t = performance.now();
  const missing = [];
  for (const f of manifest.files) if (!(await present(f))) missing.push(f);
  const total = manifest.files.reduce((n, f) => n + f.size, 0);
  console.log(`assets ${manifest.tag}: ${manifest.files.length} files, ${(total / 1e6).toFixed(0)} MB; ` +
    `${missing.length ? `${missing.length} missing or different` : 'all present'}`);
  if (!missing.length) return;
  if (checkOnly) {
    for (const f of missing) console.log(`  ${f.path}`);
    process.exit(1);
  }
  const queue = [...missing];
  let bytes = 0;
  await Promise.all(Array.from({ length: 4 }, async () => {
    for (let f; (f = queue.shift()); ) {
      await download(f);
      bytes += f.size;
      console.log(`  ${f.path} (${(f.size / 1e6).toFixed(1)} MB)`);
    }
  }));
  console.log(`downloaded ${(bytes / 1e6).toFixed(0)} MB in ${((performance.now() - t) / 1000).toFixed(1)} s`);
}

main().catch((err) => {
  console.error(`assets: ${err.message}`);
  process.exit(1);
});
