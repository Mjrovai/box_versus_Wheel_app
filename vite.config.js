import { defineConfig } from 'vite';
import { existsSync, readFileSync } from 'fs';
import { join } from 'path';
import basicSsl from '@vitejs/plugin-basic-ssl';

function ortWasmPlugin() {
  const distDir = join(process.cwd(), 'node_modules', 'onnxruntime-web', 'dist');

  return {
    name: 'ort-wasm',
    // Dev only: intercept /ort-wasm*.wasm requests and serve from node_modules.
    // Without this, Vite's SPA fallback returns index.html for unknown paths,
    // which causes the "found 3c 21 44 4f (<!DO…)" compile error.
    // Production WASM is served from the jsDelivr CDN (set in inference.js).
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const match = req.url?.match(/^\/(ort-wasm[^?/]*\.wasm)/);
        if (match) {
          const wasmPath = join(distDir, match[1]);
          if (existsSync(wasmPath)) {
            res.setHeader('Content-Type', 'application/wasm');
            res.end(readFileSync(wasmPath));
            return;
          }
        }
        next();
      });
    },
  };
}

const isDev = process.env.NODE_ENV !== 'production';

export default defineConfig({
  plugins: [ortWasmPlugin(), ...(isDev ? [basicSsl()] : [])],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  build: {
    target: 'es2020',
  },
  server: {
    host: true,  // bind to 0.0.0.0 so phones on the same Wi-Fi can reach the dev server
  },
});
