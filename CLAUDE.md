# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
npm install           # install dependencies (also installs @vitejs/plugin-basic-ssl)
npm run dev           # dev server at https://localhost:5173 (HTTPS, LAN-exposed)
npm run build         # production build → dist/
npm run preview       # serve the dist/ build locally
```

There are no tests or linters configured.

## Mobile testing

The dev server binds to `0.0.0.0` (all interfaces). Open `https://<mac-lan-ip>:5173` on a phone on the same Wi-Fi. Accept the self-signed cert warning once. Camera access requires HTTPS — plain HTTP will show the "InsecureContext" error.

## Architecture

Vanilla JS + Vite. No framework. Three source files:

- **`src/inference.js`** — all ML logic. Loads `public/models/best.onnx` via `ort.InferenceSession.create`. Pre-processes video frames to a `[1, 3, 192, 192]` CHW Float32 tensor. Post-processes the `[1, 6, 756]` output tensor (4 box coords + 2 class scores × 756 anchors), then runs greedy NMS. Coordinate space is **auto-detected** at runtime: if sampled cx values are ≤ 2, treats them as normalized (0–1) and scales to display size; otherwise treats as pixel space (0–192). WASM binaries are loaded from the jsDelivr CDN to avoid local path resolution issues.

- **`src/main.js`** — UI state machine, camera, render loop, drawing. Model loads once on `init()`; camera starts only when the Start button is pressed. An `inferenceRunning` boolean gates re-entrant RAF calls. FPS is a smoothed exponential moving average of time between inference starts. Static image upload stops the camera, displays the image in the viewport, and re-runs inference whenever the confidence or NMS selector changes. `postprocess` receives `getConf()` and `getIou()` on every call so threshold changes take effect immediately without restarting anything.

- **`public/sw.js`** — service worker. Cache-first for `/models/*` and `*.wasm`; stale-while-revalidate for the app shell. Bump `CACHE = 'bvw-v1'` to invalidate on deploy.

## Model file

Place the exported ONNX model at `public/models/best.onnx`. The file is fetched at runtime and never imported. Expected output tensor shape for YOLOv8n @ 192×192, 2 classes:

```text
output0   [1, 6, 756]
```

Verify with:
```bash
python3 -c "
import onnx; m = onnx.load('public/models/best.onnx')
for o in m.graph.output:
    print(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])"
```

## Key Vite config decisions

- `ortWasmPlugin` in `vite.config.js`: in dev, a middleware intercepts `/ort-wasm*.wasm` requests and serves them from `node_modules/onnxruntime-web/dist/`. Without this, Vite's SPA fallback returns `index.html` for unknown paths, causing a "found 3c 21 44 4f (<!DO…)" compile error. Production WASM is served from the jsDelivr CDN (set in `inference.js`).
- `optimizeDeps: { exclude: ['onnxruntime-web'] }` — prevents Vite from pre-bundling the WASM binary, which would produce an invalid bundle.
- `basicSsl()` plugin is dev-only — not included in the production build.
- COOP/COEP headers are **not** set (removed after causing Chrome to block CDN WASM resources). Single-threaded WASM (`numThreads=1`) does not need `SharedArrayBuffer`.

## Deployment (Netlify)

`netlify.toml` sets `build.command = "npm run build"` and `publish = "dist"`.

## PWA

The app is installable as a PWA. See `public/manifest.json` (fullscreen, portrait orientation) and the service worker in `public/sw.js`. Icons are at `/icons/icon-192.png` and `/icons/icon-512.png`.
