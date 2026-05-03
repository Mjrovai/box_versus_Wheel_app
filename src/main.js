import { loadModel, preprocess, postprocess, CLASS_NAMES, CLASS_COLORS } from './inference.js';

// ── DOM refs ──────────────────────────────────────────────────────────────
const video       = document.getElementById('video');
const staticImg   = document.getElementById('static-img');
const overlay     = document.getElementById('overlay');
const ctx         = overlay.getContext('2d');
const placeholder = document.getElementById('placeholder');
const loader      = document.getElementById('loader');
const loaderMsg   = document.getElementById('loader-msg');
const errorScreen = document.getElementById('error-screen');
const errorMsg    = document.getElementById('error-msg');
const fpsBadge    = document.getElementById('fps-badge');
const btnCamera   = document.getElementById('btn-camera');
const btnUpload   = document.getElementById('btn-upload');
const fileInput   = document.getElementById('file-input');
const confSelect  = document.getElementById('conf-select');
const iouSelect   = document.getElementById('iou-select');
const viewport    = document.getElementById('viewport');

// ── State ─────────────────────────────────────────────────────────────────
let session          = null;
let cameraRunning    = false;
let inferenceRunning = false;
let rafId            = null;
let fpsSmooth        = 0;
let lastInfStart     = 0;

// ── Helpers ───────────────────────────────────────────────────────────────
function getConf() { return parseFloat(confSelect.value); }
function getIou()  { return parseFloat(iouSelect.value); }

function resizeCanvas() {
  const r = overlay.getBoundingClientRect();
  overlay.width  = Math.round(r.width);
  overlay.height = Math.round(r.height);
}

function drawBox({ x1, y1, x2, y2, classId, conf }) {
  const color = CLASS_COLORS[classId];
  const label = `${CLASS_NAMES[classId]}  ${Math.round(conf * 100)}%`;

  ctx.strokeStyle = color;
  ctx.lineWidth   = 2.5;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

  ctx.font = 'bold 12px -apple-system, sans-serif';
  const tw  = ctx.measureText(label).width;
  const ch  = 20;
  const cp  = 6;
  const cx2 = x1;
  const cy2 = y1 > ch + 4 ? y1 - ch - 2 : y1 + 2;

  ctx.fillStyle = color;
  ctx.fillRect(cx2, cy2, tw + cp * 2, ch);
  ctx.fillStyle = '#000';
  ctx.fillText(label, cx2 + cp, cy2 + 14);
}

async function runInference(source) {
  const input   = preprocess(source);
  const feeds   = { [session.inputNames[0]]: input };
  const results = await session.run(feeds);
  return postprocess(results[session.outputNames[0]], overlay.width, overlay.height, getConf(), getIou());
}

// ── Camera ────────────────────────────────────────────────────────────────
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw Object.assign(new Error('Camera requires HTTPS'), { name: 'InsecureContext' });
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise(resolve => { video.onloadedmetadata = resolve; });
  await video.play();
}

function stopCamera() {
  cameraRunning = false;
  if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  video.srcObject?.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  video.hidden    = true;
  fpsBadge.hidden = true;
  btnCamera.textContent = '▶ Start';
  btnCamera.classList.remove('running');
}

// ── Inference loop (camera) ───────────────────────────────────────────────
async function runFrame() {
  if (!cameraRunning) return;

  if (inferenceRunning) {
    rafId = requestAnimationFrame(runFrame);
    return;
  }

  inferenceRunning = true;
  const t0 = performance.now();

  try {
    const boxes = await runInference(video);
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    boxes.forEach(drawBox);

    // Smoothed FPS based on time between inference starts
    if (lastInfStart) {
      const dt = t0 - lastInfStart;
      fpsSmooth = fpsSmooth * 0.85 + (1000 / dt) * 0.15;
      fpsBadge.textContent = `${Math.round(fpsSmooth)} FPS`;
    }
    lastInfStart = t0;
  } catch (err) {
    console.error('Inference error:', err);
  }

  inferenceRunning = false;
  rafId = requestAnimationFrame(runFrame);
}

// ── Static image inference ────────────────────────────────────────────────
async function runOnStaticImage() {
  if (!staticImg.complete || staticImg.naturalWidth === 0) return;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  try {
    const boxes = await runInference(staticImg);
    boxes.forEach(drawBox);
  } catch (err) {
    console.error('Image inference error:', err);
  }
}

// ── Button: Start / Stop camera ───────────────────────────────────────────
btnCamera.addEventListener('click', async () => {
  if (cameraRunning) {
    stopCamera();
    placeholder.hidden = false;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    return;
  }

  // Stop any static image view
  staticImg.hidden = true;
  placeholder.hidden = true;
  video.hidden = false;
  fpsBadge.hidden = false;
  fpsSmooth = 0;
  lastInfStart = 0;

  try {
    await startCamera();
  } catch (err) {
    video.hidden = true;
    placeholder.hidden = false;
    fpsBadge.hidden = true;
    const msg = err.name === 'InsecureContext'
      ? 'Camera requires HTTPS. Open via https:// URL.'
      : `Camera error: ${err.message}`;
    errorMsg.textContent = msg;
    errorScreen.hidden = false;
    return;
  }

  cameraRunning = true;
  btnCamera.textContent = '⏹ Stop';
  btnCamera.classList.add('running');
  resizeCanvas();
  rafId = requestAnimationFrame(runFrame);
});

// ── Button: Upload image ──────────────────────────────────────────────────
fileInput.addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file || !session) return;

  stopCamera();
  placeholder.hidden = true;

  const url = URL.createObjectURL(file);
  staticImg.src = url;

  await new Promise((resolve, reject) => {
    staticImg.onload  = resolve;
    staticImg.onerror = reject;
  });

  staticImg.hidden = false;
  resizeCanvas();
  await runOnStaticImage();

  URL.revokeObjectURL(url);
  fileInput.value = ''; // allow re-selecting the same file
});

// ── Confidence selector ───────────────────────────────────────────────────
// During camera: automatically applies on next frame (getConf() is called per frame).
// During static image: re-run inference immediately.
confSelect.addEventListener('change', () => {
  if (!staticImg.hidden) runOnStaticImage();
});

iouSelect.addEventListener('change', () => {
  if (!staticImg.hidden) runOnStaticImage();
});

// ── Resize ────────────────────────────────────────────────────────────────
window.addEventListener('resize', resizeCanvas);

// ── Bootstrap ─────────────────────────────────────────────────────────────
async function init() {
  resizeCanvas();
  loader.hidden = false;

  try {
    session = await loadModel();
    loader.hidden = true;
    btnCamera.textContent = '▶ Start';
    btnCamera.disabled = false;
    btnUpload.classList.remove('disabled');
  } catch (err) {
    loader.hidden = true;
    errorScreen.hidden = false;
    errorMsg.textContent = `Failed to load model: ${err.message}`;
  }
}

init();

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => navigator.serviceWorker.register('/sw.js'));
}
