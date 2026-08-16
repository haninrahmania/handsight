/*
  HandSight — Gate 1: draw in the air.

  Architecture note (the important part):
  This is "Layer 1" only — pure local hand tracking, zero network, full framerate.
  It is deliberately the load-bearing piece: if drawing in the air doesn't feel
  instant and magical here, no amount of VLM cleverness later will save it.

  Pipeline per frame:
    webcam frame -> MediaPipe HandLandmarker -> 21 landmarks
      -> detect pinch (thumb tip vs index tip distance)
      -> if pinched: append smoothed fingertip point to current stroke
      -> render persistent strokes to #trail, live cursor to #overlay

  Everything is mirrored (scaleX -1 in CSS) so it feels like a mirror.
*/

import {
  HandLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const els = {
  video: document.getElementById("video"),
  trail: document.getElementById("trail"),
  overlay: document.getElementById("overlay"),
  boot: document.getElementById("boot"),
  startBtn: document.getElementById("startBtn"),
  hud: document.getElementById("hud"),
  toolbar: document.getElementById("toolbar"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  gestureHint: document.getElementById("gestureHint"),
  fps: document.getElementById("fps"),
  swatches: document.getElementById("swatches"),
};

const trailCtx = els.trail.getContext("2d");
const overlayCtx = els.overlay.getContext("2d");

// --- Tunables (these are the "feel" knobs you'll adjust at your webcam) ---
const CONFIG = {
  pinchOn: 0.05,       // normalized distance below which a pinch STARTS
  pinchOff: 0.075,     // distance above which a pinch ENDS (hysteresis: on<off
                       //   prevents flicker at the threshold)
  smoothing: 0.4,      // 0..1 exponential smoothing of the fingertip (higher =
                       //   snappier but jitterier; lower = smoother but laggier)
  minSegment: 0.002,   // ignore micro-movements below this (normalized) to
                       //   avoid fuzzy blobs when holding still
  lineWidth: 6,
  glow: 14,
};

const PALETTE = ["#7cf5d8", "#ffd166", "#ff5c7a", "#8ab4ff", "#ffffff"];
let drawColor = PALETTE[0];

// --- State ---
let landmarker = null;
let running = false;
let strokes = [];        // array of strokes; each stroke = array of {x,y}
let current = null;      // the in-progress stroke while pinched
let pinched = false;     // hysteresis state
let smooth = null;       // smoothed fingertip {x,y} in normalized coords
let lastVideoTime = -1;
let fpsEMA = 0;
let lastFrameTs = 0;

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------
async function loadModel() {
  // The Tasks Vision WASM + model are fetched from CDN. This is the only
  // network dependency and it's cached after first load.
  const filesetResolver = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  landmarker = await HandLandmarker.createFromOptions(filesetResolver, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 1,
  });
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    audio: false,
  });
  els.video.srcObject = stream;
  await new Promise((res) => (els.video.onloadedmetadata = res));
  await els.video.play();
  sizeCanvases();
}

function sizeCanvases() {
  // Match the canvas backing store to the displayed video size for crisp lines.
  const w = els.stage?.clientWidth || window.innerWidth;
  const h = window.innerHeight;
  for (const c of [els.trail, els.overlay]) {
    c.width = w;
    c.height = h;
  }
  redrawTrail();
}
window.addEventListener("resize", sizeCanvases);

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------
function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// Normalized (0..1) landmark -> canvas pixel coords.
// Landmarks are NOT pre-mirrored; the canvas is visually mirrored via CSS, so
// we draw in raw coords and the CSS transform handles the mirror for us.
function toPx(pt) {
  return { x: pt.x * els.trail.width, y: pt.y * els.trail.height };
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------
function loop() {
  if (!running) return;

  const now = performance.now();
  // FPS (exponential moving average for a stable readout)
  if (lastFrameTs) {
    const inst = 1000 / (now - lastFrameTs);
    fpsEMA = fpsEMA ? fpsEMA * 0.9 + inst * 0.1 : inst;
  }
  lastFrameTs = now;

  // Only run detection on a fresh video frame.
  if (els.video.currentTime !== lastVideoTime) {
    lastVideoTime = els.video.currentTime;
    const result = landmarker.detectForVideo(els.video, now);
    handleResult(result);
  }

  els.fps.textContent = fpsEMA ? Math.round(fpsEMA) : "–";
  requestAnimationFrame(loop);
}

function handleResult(result) {
  overlayCtx.clearRect(0, 0, els.overlay.width, els.overlay.height);

  const hand = result?.landmarks?.[0];
  if (!hand) {
    setStatus(false);
    // Lifting your hand out of frame ends the current stroke cleanly.
    endStroke();
    smooth = null;
    return;
  }
  setStatus(true);

  const indexTip = hand[8];
  const thumbTip = hand[4];
  const pinchDist = dist(indexTip, thumbTip);

  // Smooth the fingertip position (exponential smoothing).
  const raw = { x: indexTip.x, y: indexTip.y };
  if (!smooth) smooth = raw;
  else {
    smooth = {
      x: smooth.x + (raw.x - smooth.x) * CONFIG.smoothing,
      y: smooth.y + (raw.y - smooth.y) * CONFIG.smoothing,
    };
  }

  // Pinch with hysteresis so it doesn't flicker at the threshold.
  if (!pinched && pinchDist < CONFIG.pinchOn) {
    pinched = true;
    startStroke();
  } else if (pinched && pinchDist > CONFIG.pinchOff) {
    pinched = false;
    endStroke();
  }

  if (pinched && current) {
    const last = current[current.length - 1];
    if (!last || dist(last, smooth) > CONFIG.minSegment) {
      current.push({ ...smooth });
      drawTrailIncrement();
    }
  }

  drawCursor(smooth, pinched);
  els.gestureHint.textContent = pinched ? "drawing" : "pinch to draw";
}

// ---------------------------------------------------------------------------
// Stroke management
// ---------------------------------------------------------------------------
function startStroke() {
  current = [];
  strokes.push({ color: drawColor, points: current });
}
function endStroke() {
  current = null;
}

function drawTrailIncrement() {
  // Draw only the newest segment for efficiency (full redraw only on clear/resize).
  if (!current || current.length < 2) return;
  const a = toPx(current[current.length - 2]);
  const b = toPx(current[current.length - 1]);
  strokeSegment(trailCtx, a, b, drawColor);
}

function strokeSegment(ctx, a, b, color) {
  ctx.strokeStyle = color;
  ctx.lineWidth = CONFIG.lineWidth;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.shadowColor = color;
  ctx.shadowBlur = CONFIG.glow;
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.stroke();
}

function redrawTrail() {
  if (!trailCtx) return;
  trailCtx.clearRect(0, 0, els.trail.width, els.trail.height);
  for (const s of strokes) {
    for (let i = 1; i < s.points.length; i++) {
      strokeSegment(trailCtx, toPx(s.points[i - 1]), toPx(s.points[i]), s.color);
    }
  }
}

function drawCursor(pt, isPinched) {
  const p = toPx(pt);
  overlayCtx.save();
  overlayCtx.beginPath();
  const r = isPinched ? 6 : 10;
  overlayCtx.arc(p.x, p.y, r, 0, Math.PI * 2);
  overlayCtx.strokeStyle = isPinched ? drawColor : "rgba(255,255,255,.7)";
  overlayCtx.lineWidth = 2;
  overlayCtx.shadowColor = drawColor;
  overlayCtx.shadowBlur = isPinched ? 16 : 6;
  overlayCtx.stroke();
  overlayCtx.restore();
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------
function setStatus(live) {
  els.statusDot.classList.toggle("live", live);
  els.statusText.textContent = live ? "tracking" : "looking for your hand";
}

function buildSwatches() {
  PALETTE.forEach((c, i) => {
    const b = document.createElement("button");
    b.className = "swatch" + (i === 0 ? " active" : "");
    b.style.background = c;
    b.title = c;
    b.addEventListener("click", () => {
      drawColor = c;
      document.querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
      b.classList.add("active");
    });
    els.swatches.appendChild(b);
  });
}

els.toolbar.addEventListener("click", (e) => {
  const action = e.target?.dataset?.action;
  if (action === "clear") {
    strokes = [];
    current = null;
    redrawTrail();
  }
});

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
els.startBtn.addEventListener("click", async () => {
  els.startBtn.textContent = "starting…";
  els.startBtn.disabled = true;
  try {
    await loadModel();
    await startCamera();
    els.boot.classList.add("hidden");
    els.hud.classList.remove("hidden");
    els.toolbar.classList.remove("hidden");
    buildSwatches();
    running = true;
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    els.startBtn.textContent = "Camera failed — retry";
    els.startBtn.disabled = false;
    els.boot.querySelector(".tagline").textContent =
      "Couldn't start the camera. Check permissions and that no other app is using it.";
  }
});

els.stage = document.querySelector(".stage");
