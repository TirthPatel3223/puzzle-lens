import { copyFileSync, createReadStream, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';

/**
 * ONNX Runtime Web's own loader and WebAssembly files, served at ort/ (dev) and copied to dist/ort (build). They must
 * stay separate files: the runtime's thread workers load the loader's module, and bundled into the app's script they
 * would each start the whole app.
 */
const ORT_DIST = resolve(__dirname, 'node_modules/onnxruntime-web/dist');
const ORT_FILES = /^ort-wasm-simd-threaded.*\.(wasm|mjs)$/;

function ortRuntime(): Plugin {
  return {
    name: 'ort-runtime',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const m = /\/ort\/([^?/]+)/.exec(req.url ?? '');
        if (!m || !ORT_FILES.test(m[1]) || !existsSync(join(ORT_DIST, m[1]))) return next();
        res.setHeader('Content-Type', m[1].endsWith('.wasm') ? 'application/wasm' : 'text/javascript');
        // The runtime's thread workers load this script: without the isolation headers they never start, and a
        // session on several threads waits for them for ever.
        for (const [k, v] of Object.entries(ISOLATED)) res.setHeader(k, v);
        createReadStream(join(ORT_DIST, m[1])).pipe(res);
      });
    },
    writeBundle(options) {
      const out = join(options.dir ?? resolve(__dirname, 'dist'), 'ort');
      mkdirSync(out, { recursive: true });
      for (const f of readdirSync(ORT_DIST)) if (ORT_FILES.test(f)) copyFileSync(join(ORT_DIST, f), join(out, f));
    },
  };
}


/** Cross-origin isolation lets ONNX Runtime use several threads on the CPU. */
const ISOLATED = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

/** Everything runs in the browser (the networks in public/models, the solvers in public/solver): no server, no proxy. */
export default defineConfig({
  base: './',
  plugins: [ortRuntime()],
  server: { headers: ISOLATED, fs: { allow: ['..'] } },
  preview: { headers: ISOLATED },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: { target: 'es2022', sourcemap: true, chunkSizeWarningLimit: 2000 },
  test: { environment: 'node' },
});
