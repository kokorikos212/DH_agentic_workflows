import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import path from 'path';
import {defineConfig} from 'vite';

// The Vite project root is this directory (frontend/); the compiled SPA is
// emitted to the repository-root dist/, which the FastAPI backend serves.
//
// GitHub Pages serves the site under /<repo>/, so CI passes BASE_PATH and
// every emitted asset URL (JS, CSS, public files, proof pages) carries that
// prefix. A locally built or FastAPI-served bundle keeps '/'.
const basePath = process.env.BASE_PATH || '/';

export default defineConfig(() => {
  return {
    base: basePath,
    root: __dirname,
    build: {
      // outDir sits outside the Vite root, so Vite will not empty it unless
      // told to — without emptyOutDir a stale bundle would survive a rebuild.
      outDir: path.resolve(__dirname, '..', 'dist'),
      emptyOutDir: true,
      rollupOptions: {
        // The memory proof surface is a separate page served from dist/;
        // building it beside the app keeps the proof real (same overlay,
        // same API client) without adding a dev-only route to the studio.
        input: {
          main: path.resolve(__dirname, 'index.html'),
          proof: path.resolve(__dirname, 'proof', 'memory-proof.html'),
          fixture: path.resolve(__dirname, 'proof', 'turn-fixture.html'),
          workflow: path.resolve(__dirname, 'proof', 'workflow-proof.html'),
          apopsis: path.resolve(__dirname, 'proof', 'apopsis-panel.html'),
          overview: path.resolve(__dirname, 'proof', 'debate-overview.html'),
        },
      },
    },
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        '@': __dirname,
        // The voter-alignment UI lives under subprojects/ outside this root;
        // resolve its bare React/Lucide imports from the frontend workspace.
        'react/jsx-runtime': path.resolve(__dirname, 'node_modules/react/jsx-runtime.js'),
        'react/jsx-dev-runtime': path.resolve(__dirname, 'node_modules/react/jsx-dev-runtime.js'),
        'react-dom': path.resolve(__dirname, 'node_modules/react-dom'),
        react: path.resolve(__dirname, 'node_modules/react'),
        'lucide-react': path.resolve(__dirname, 'node_modules/lucide-react'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify — file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
