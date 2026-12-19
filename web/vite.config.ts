import { defineConfig } from 'vite';

/** The local Python server (scanner/server.py); the dev server proxies /api to it. */
export default defineConfig({
  base: './',
  server: { proxy: { '/api': { target: process.env.SCANNER_API ?? 'http://127.0.0.1:8000', changeOrigin: true } }, fs: { allow: ['..'] } },
  build: { target: 'es2022', sourcemap: true, chunkSizeWarningLimit: 2000 },
});
