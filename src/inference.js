import * as ort from 'onnxruntime-web';

const MODEL_PATH   = '/models/best.onnx';
const INPUT_W      = 192;
const INPUT_H      = 192;
const CONF_THRESH  = 0.35;
const IOU_THRESH   = 0.45;

export const CLASS_NAMES  = ['box', 'wheel'];
export const CLASS_COLORS = ['#22c55e', '#f59e0b'];

let session = null;

export async function loadModel() {
  // Load WASM binaries from CDN — no local path config needed, works in all browsers
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  session = await ort.InferenceSession.create(MODEL_PATH, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });

  return session;
}

// Viewport aspect ratio — must match #viewport { aspect-ratio } in CSS
const VIEWPORT_ASPECT = 4 / 3;

// Offscreen canvas for frame extraction — kept CPU-resident for fast getImageData
const _canvas = document.createElement('canvas');
_canvas.width  = INPUT_W;
_canvas.height = INPUT_H;
const _ctx = _canvas.getContext('2d', { willReadFrequently: true });

// source can be a <video>, <img>, or <canvas> element
export function preprocess(source) {
  // Center-crop the source to VIEWPORT_ASPECT before scaling to model input.
  // This mirrors the object-fit:cover behaviour on the display so that model
  // coordinates map 1-to-1 onto the visible viewport.
  const srcW = source.videoWidth  || source.naturalWidth  || source.width  || INPUT_W;
  const srcH = source.videoHeight || source.naturalHeight || source.height || INPUT_H;
  let sx = 0, sy = 0, sw = srcW, sh = srcH;
  const srcAspect = srcW / srcH;
  if (srcAspect > VIEWPORT_ASPECT + 0.01) {
    sw = Math.round(srcH * VIEWPORT_ASPECT);
    sx = Math.round((srcW - sw) / 2);
  } else if (srcAspect < VIEWPORT_ASPECT - 0.01) {
    sh = Math.round(srcW / VIEWPORT_ASPECT);
    sy = Math.round((srcH - sh) / 2);
  }
  _ctx.drawImage(source, sx, sy, sw, sh, 0, 0, INPUT_W, INPUT_H);
  const imgData    = _ctx.getImageData(0, 0, INPUT_W, INPUT_H).data;
  const pixelCount = INPUT_W * INPUT_H;
  const float32    = new Float32Array(3 * pixelCount);

  for (let i = 0; i < pixelCount; i++) {
    const src = i * 4;
    float32[i]                  = imgData[src]     / 255.0; // R
    float32[i + pixelCount]     = imgData[src + 1] / 255.0; // G
    float32[i + pixelCount * 2] = imgData[src + 2] / 255.0; // B
  }

  return new ort.Tensor('float32', float32, [1, 3, INPUT_H, INPUT_W]);
}

// YOLOv8n output shape: [1, 6, 756]  (4 box + 2 class scores, 756 anchors)
// Memory layout: 6 contiguous blocks of 756 floats each (NOT interleaved)
//   data[0..755]    = cx (pixel space, 0-192)
//   data[756..1511] = cy
//   data[1512..2267]= w
//   data[2268..3023]= h
//   data[3024..3779]= class-0 score (box)
//   data[3780..4535]= class-1 score (wheel)
export function postprocess(outputTensor, displayW, displayH, confThresh = CONF_THRESH, iouThresh = IOU_THRESH) {
  const data     = outputTensor.data;
  const numBoxes = outputTensor.dims[2]; // 756 for 192×192 input

  // Auto-detect coordinate space by sampling cx values.
  // Pixel space (0–192): max cx will be well above 2.
  // Normalized space (0–1): max cx stays ≤ 1.
  let maxCxSample = 0;
  const sampleN = Math.min(numBoxes, 200);
  for (let i = 0; i < sampleN; i++) maxCxSample = Math.max(maxCxSample, data[i]);
  const normalized = maxCxSample <= 2.0;

  const scaleX = normalized ? displayW       : displayW / INPUT_W;
  const scaleY = normalized ? displayH       : displayH / INPUT_H;

  let candidates = [];

  for (let i = 0; i < numBoxes; i++) {
    const cx = data[0 * numBoxes + i];
    const cy = data[1 * numBoxes + i];
    const w  = data[2 * numBoxes + i];
    const h  = data[3 * numBoxes + i];
    const s0 = data[4 * numBoxes + i];
    const s1 = data[5 * numBoxes + i];

    const conf    = Math.max(s0, s1);
    const classId = s0 >= s1 ? 0 : 1;

    if (conf < confThresh) continue;

    candidates.push({
      x1: Math.max(0, (cx - w / 2) * scaleX),
      y1: Math.max(0, (cy - h / 2) * scaleY),
      x2: Math.min(displayW, (cx + w / 2) * scaleX),
      y2: Math.min(displayH, (cy + h / 2) * scaleY),
      classId,
      conf,
    });
  }

  return nms(candidates, iouThresh);
}

function iou(a, b) {
  const ix1  = Math.max(a.x1, b.x1);
  const iy1  = Math.max(a.y1, b.y1);
  const ix2  = Math.min(a.x2, b.x2);
  const iy2  = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter);
}

function nms(boxes, iouThresh) {
  const byClass = {};
  boxes.forEach(b => { (byClass[b.classId] ??= []).push(b); });

  const kept = [];
  for (const group of Object.values(byClass)) {
    group.sort((a, b) => b.conf - a.conf);
    let remaining = group;
    while (remaining.length > 0) {
      const best = remaining.shift();
      kept.push(best);
      remaining = remaining.filter(b => iou(best, b) < iouThresh);
    }
  }
  return kept;
}
