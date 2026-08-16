/*
  HandSight — Gate 1: draw in the air.

  Architecture note (the important part):
  This is "Layer 1" only — pure local hand tracking, zero network, full framerate.
  It is deliberately the load-bearing piece: if drawing in the air doesn't feel
  instant and magical here, no amount of VLM cleverness later will save it.

  Pipeline per frame:
    webcam frame -> MediaPipe HandLandmarker (numHands: 2) -> up to 2 sets of
    21 landmarks, each tagged with MediaPipe's own Left/Right handedness guess
      -> assignHandedness() locks each detection onto a STABLE Left/Right
         identity (`hands.Left` / `hands.Right`), primarily via wrist-position
         continuity frame-to-frame, since the raw handedness label alone can
         flicker — see assignHandedness() below.
      -> per hand, independently: detect pinch / open palm / thumbs-up /
         pinky-up, exactly like the single-hand version, each hand running
         its own copy of the same gesture state machine
      -> pinches are special: a hand's pinch isn't dispatched to "draw"
         immediately. resolvePinchGestures() looks at BOTH hands' pinch
         state together every frame to decide what a pinch actually means:
           two hands pinching at once  -> selecting (drag a box)
           one hand pinch starts INSIDE a committed selection -> moving it
           one hand pinch anywhere else -> ordinary drawing (and clears any
             existing selection first, exactly like before two hands existed)
      -> open palm / thumbs-up / pinky-up remain single-hand gestures; each
         only differs from the original version in that firing them while a
         selection is active clears the selection first (see clearSelection),
         so a mid-erase stroke-split can never leave a selection holding
         stale stroke references.
      -> render persistent strokes to #trail, live cursors + selection UI to
         #overlay

  Two-hand selection state machine (selectMode):
    "idle"      -> nothing selected.
    "selecting" -> both hands pinching; live rectangle follows both pinch
                   points (corners are normalized on every frame, so it
                   doesn't matter which hand is top-left vs bottom-right).
    "selected"  -> committed: every stroke with any point inside the box at
                   release time is selected and highlighted. A single-hand
                   pinch starting inside the highlight grabs it (-> "moving");
                   starting outside clears it (-> "idle", and — if that pinch
                   is still active — falls straight through to a normal draw).
    "moving"    -> a single held pinch is translating every selected stroke's
                   points in place (so it persists through redraws) by that
                   hand's frame-to-frame movement delta. Releasing drops it
                   back to "selected" at the new position.

  All single-hand gestures (pinch=draw, open palm=erase, thumbs-up=undo,
  pinky-up=next color) still work with whichever hand performs them, and
  independently on each hand — e.g. you can erase with one hand while the
  other hand is idle or itself gesturing, and either hand can trigger undo /
  color-cycle. Two-hand-only: selecting and moving.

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
  fingerDebug: document.getElementById("fingerDebug"),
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
  smoothing: 0.3,      // 0..1 exponential smoothing of the fingertip (higher =
                       //   snappier but jitterier; lower = smoother but laggier)
  minSegment: 0.002,   // ignore micro-movements below this (normalized) to
                       //   avoid fuzzy blobs when holding still
  lineWidth: 6,
  glow: 14,

  // --- Open-palm erase gesture ---
  // Index/middle/ring/pinky count as "extended" when the tip is farther from
  // the wrist than the knuckle (MCP joint) is, by at least this multiplier.
  // Lower this if real extended fingers aren't being detected; raise it if a
  // relaxed/curled hand is falsely triggering erase.
  fingerExtendRatio: 1.15,
  // The thumb doesn't curl toward the wrist the way the other fingers do (it
  // sweeps sideways across the palm), so wrist-distance is a bad signal for
  // it. Instead we measure abduction: how far the thumb tip is from the
  // index knuckle vs. how far the thumb's own base is from the index
  // knuckle. Tucked-in thumb -> ratio near 1; spread-out thumb -> ratio
  // grows. Lower this if an open thumb isn't registering as extended.
  thumbExtendRatio: 1.4,
  // Number of extended fingers (0-5, thumb included) required to START
  // erasing. Kept at 4 (not 5) by default since the thumb signal is noisier
  // than the other four — raise to 5 for a stricter "fully open palm only".
  openPalmOnFingers: 4,
  // Erasing ENDS once the extended-finger count drops to/below this value.
  // Kept well below openPalmOnFingers (hysteresis) so a hand that's mid-way
  // between a fist and an open palm doesn't flicker in and out of erase mode.
  openPalmOffFingers: 2,
  // Show a live per-hand debug readout in the HUD next to the gesture hint
  // (finger counts, undo-history depth, selection mode), so you can watch
  // the raw signals while tuning the thresholds above at your webcam. Set to
  // false once you're happy with the feel.
  showFingerDebug: true,
  // Radius (in canvas px, NOT normalized) around the palm center within
  // which stroke points get erased. A palm is a broad, wipe-style eraser —
  // start big and shrink if it feels imprecise.
  eraserRadius: 55,

  // --- Thumbs-up undo gesture ---
  // Unlike the pinch/palm checks above, this one deliberately IS orientation
  // sensitive (a thumbs-up is only a thumbs-up if the thumb points up on
  // screen) and compares raw normalized y-coordinates: smaller y = higher up.
  //
  // Thumb tip must sit at least this much above (smaller y than) BOTH its IP
  // and MCP joints to count as "pointing up". Raise if a half-raised thumb
  // triggers too easily; lower if a fully raised thumb isn't registering.
  thumbUpMargin: 0.06,
  // Each of the other four fingertips must sit at least this much below
  // (larger y than) its own PIP joint to count as "curled into the fist".
  // Raise for a stricter closed-fist requirement; lower if slightly-open
  // fingers aren't being read as curled.
  curlMargin: 0.02,
  // Minimum time (ms) between undos, even across separate pose entries.
  // Guards against the edge-trigger firing twice in quick succession from
  // landmark jitter right at the pose boundary.
  undoCooldownMs: 400,
  // How long (ms) the HUD keeps showing "undo" after one fires.
  undoFlashMs: 700,

  // --- Pinky-up next-color gesture ---
  // Same y-coordinate approach as thumbUpMargin: pinky tip must sit at
  // least this much above (smaller y than) BOTH its PIP and MCP joints to
  // count as "extended upward". Raise if a half-raised pinky triggers too
  // easily; lower if a fully raised pinky isn't registering.
  pinkyUpMargin: 0.06,
  // Minimum time (ms) between color advances — same cooldown pattern as
  // undoCooldownMs, prevents a jittery pose boundary from double-firing.
  colorCycleCooldownMs: 400,
  // How long (ms) the HUD keeps showing "color: <name>" after one fires.
  colorFlashMs: 700,

  // --- Two-hand select & move ---
  // Identity matching (see assignHandedness) rejects matching a detection to
  // a hand's previous-frame identity if its wrist "jumped" more than this
  // normalized distance in one frame. Lower this if two hands working close
  // together (e.g. drawing a small selection box) occasionally swap identity
  // with each other; raise it if fast single-hand motion is getting treated
  // as a brand-new hand (shows up as gesture state unexpectedly resetting
  // mid-motion).
  handTrackingMaxJump: 0.25,
  // Padding (canvas px) added around the tight bounding box of a committed
  // selection — used both for rendering the highlight and for the "pinch
  // inside to grab" hit-test, so what you see is exactly what's grabbable.
  // Raise if grabbing a thin/sparse selection feels too fussy; lower for
  // tighter, less forgiving grabbing.
  selectionHitPadding: 20,
  // A just-released two-hand box narrower or shorter than this (canvas px)
  // is treated as accidental/degenerate and discarded rather than selecting
  // a sliver of canvas — guards against hands briefly crossing paths.
  minSelectionBoxPx: 24,
  // Colors for the three selection visual states: the live rectangle while
  // two-hand boxing, the outline around an at-rest committed selection, and
  // the outline while it's being dragged by a single-hand grab.
  selectLiveColor: "rgba(255,255,255,0.85)",
  selectRestColor: "#8ab4ff",
  selectMoveColor: "#ffd166",
};

const PALETTE = ["#7cf5d8", "#ffd166", "#ff5c7a", "#8ab4ff", "#ffffff"];
const PALETTE_NAMES = ["mint", "amber", "rose", "sky", "white"]; // for the HUD flash text
let colorIndex = 0;
let drawColor = PALETTE[colorIndex];

// --- State ---
let landmarker = null;
let running = false;
let strokes = [];        // array of strokes; each stroke = { color, points: [{x,y}] }
let historyStack = [];   // undo history: a deep `strokes` snapshot taken right
                         //   before each draw stroke, erase hold, or move begins

const HAND_SLOTS = ["Left", "Right"];

// Per-hand gesture state — each hand runs its own independent copy of the
// same single-hand state machine (pinch/erase/thumbsUp/pinkyUp hysteresis),
// keyed by a stable identity from assignHandedness() rather than raw array
// index (MediaPipe can reorder which detected hand comes first between
// frames, and its own Left/Right label can flicker — see assignHandedness).
function createHandState() {
  return {
    active: false,          // detected this frame?
    landmarks: null,        // this frame's 21 landmarks, if active
    lastWrist: null,        // last known wrist {x,y}, for identity continuity
    smooth: null,           // smoothed fingertip {x,y}, normalized
    smoothPalm: null,       // smoothed palm center {x,y}, normalized
    pinched: false,         // hysteresis state (draw/select/move)
    pinchJustStarted: false, // edge flag, recomputed each frame
    pinchJustEnded: false,   // edge flag, recomputed each frame
    erasing: false,         // hysteresis state (erase)
    thumbsUp: false,        // edge-trigger state (undo)
    lastUndoTs: -Infinity,
    pinkyUp: false,         // edge-trigger state (next color)
    lastColorCycleTs: -Infinity,
    current: null,          // the in-progress stroke object while pinched-drawing
    extendedCount: 0,       // last computed extended-finger count, for the HUD debug readout
  };
}
const hands = { Left: createHandState(), Right: createHandState() };

// Two-hand selection state (see the state-machine writeup at the top of the file).
let selectMode = "idle";     // "idle" | "selecting" | "selected" | "moving"
let selectionStrokes = [];   // direct references into `strokes` — mutating their
                             //   points (see translateSelection) persists through redraws
let selectionBox = null;     // {minX,minY,maxX,maxY} normalized, tight around selectionStrokes
let liveBoxCorners = { a: null, b: null }; // normalized pinch points while selecting
let movingHand = null;       // "Left" | "Right" | null — which hand is dragging
let moveLastPoint = null;    // normalized, moving hand's pinch point last frame

let hudFlashText = "";   // transient HUD text (e.g. "undo", "color: mint")
let hudFlashUntil = 0;   // performance.now() timestamp until which hudFlashText is shown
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
    numHands: 2,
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

// MediaPipe hand landmark indices for each non-thumb finger's [MCP knuckle,
// tip]. The thumb is handled separately in countExtendedFingers() below —
// its curl geometry (sweeps across the palm, not toward the wrist) doesn't
// fit this wrist-distance model.
const FINGERS = [
  { mcp: 5, tip: 8 },   // index
  { mcp: 9, tip: 12 },  // middle
  { mcp: 13, tip: 16 }, // ring
  { mcp: 17, tip: 20 }, // pinky
];

// Thumb "extended" test, shared by countExtendedFingers (open palm) and
// isPinkyUp (which needs the thumb to be NOT extended). The thumb doesn't
// curl toward the wrist the way the other fingers do (it sweeps sideways
// across the palm), so wrist-distance is a bad signal for it. Instead we
// measure abduction: how far the thumb tip is from the index knuckle vs.
// how far the thumb's own base is from the index knuckle. Tucked-in thumb
// -> ratio near 1; spread-out thumb -> ratio grows.
function isThumbExtended(hand) {
  const thumbTip = hand[4];
  const thumbMcp = hand[2];
  const indexMcp = hand[5];
  const thumbSpread = dist(thumbTip, indexMcp);
  const thumbBase = dist(thumbMcp, indexMcp);
  return thumbSpread > thumbBase * CONFIG.thumbExtendRatio;
}

// Count how many fingers (0-5) are "extended".
// Index/middle/ring/pinky: tip is farther from the wrist than the knuckle
// is, scaled by CONFIG.fingerExtendRatio. This is scale- and
// rotation-tolerant (unlike comparing raw y-coordinates), which matters
// because a hand held at an angle to the camera still has fingertips
// radiating outward from the wrist when open.
// Thumb: see isThumbExtended above.
function countExtendedFingers(hand) {
  const wrist = hand[0];
  let count = 0;
  for (const f of FINGERS) {
    const tipDist = dist(hand[f.tip], wrist);
    const mcpDist = dist(hand[f.mcp], wrist);
    if (tipDist > mcpDist * CONFIG.fingerExtendRatio) count++;
  }
  if (isThumbExtended(hand)) count++;
  return count;
}

// [tip, pip] landmark pairs for the four fingers checked for "curled into
// the fist" by the thumbs-up and pinky-up gestures below.
const CURL_FINGERS = [
  { tip: 8, pip: 6 },   // index
  { tip: 12, pip: 10 }, // middle
  { tip: 16, pip: 14 }, // ring
  { tip: 20, pip: 18 }, // pinky
];
// Same, minus the pinky — used by isPinkyUp, where the pinky must be
// extended rather than curled.
const NON_PINKY_CURL_FINGERS = CURL_FINGERS.filter((f) => f.tip !== 20);

// Thumbs-up: thumb tip well above (smaller y than) its own IP and MCP
// joints, AND the other four fingertips folded below (larger y than) their
// PIP joints. Deliberately orientation-sensitive (see CONFIG comment) —
// this is a distinct, held pose, not a continuous rotation-tolerant signal
// like the pinch/palm checks.
function isThumbsUp(hand) {
  const thumbTip = hand[4];
  const thumbIp = hand[3];
  const thumbMcp = hand[2];
  const thumbUp =
    thumbTip.y < thumbIp.y - CONFIG.thumbUpMargin &&
    thumbTip.y < thumbMcp.y - CONFIG.thumbUpMargin;

  const allCurled = CURL_FINGERS.every(
    (f) => hand[f.tip].y > hand[f.pip].y + CONFIG.curlMargin
  );

  return thumbUp && allCurled;
}

// Pinky-up: pinky tip well above (smaller y than) its own PIP and MCP
// joints, index/middle/ring folded below their PIP joints, AND the thumb
// NOT extended (isThumbExtended, above). This is the geometric mirror of
// thumbs-up — there the thumb is up and everything else is curled; here the
// pinky is up and everything else (including the thumb) is curled — so the
// two poses can't be confused for one another.
function isPinkyUp(hand) {
  const pinkyTip = hand[20];
  const pinkyPip = hand[18];
  const pinkyMcp = hand[17];
  const pinkyUpPose =
    pinkyTip.y < pinkyPip.y - CONFIG.pinkyUpMargin &&
    pinkyTip.y < pinkyMcp.y - CONFIG.pinkyUpMargin;

  const othersCurled = NON_PINKY_CURL_FINGERS.every(
    (f) => hand[f.tip].y > hand[f.pip].y + CONFIG.curlMargin
  );

  return pinkyUpPose && othersCurled && !isThumbExtended(hand);
}

// Palm center: average of the four finger MCP (knuckle) joints (5, 9, 13,
// 17). This is more stable than a single landmark (e.g. 9 alone) because it
// averages out per-landmark jitter from the model, and it stays put even as
// individual fingers move — it only shifts when the whole hand does.
function palmCenter(hand) {
  const pts = [hand[5], hand[9], hand[13], hand[17]];
  const x = pts.reduce((s, p) => s + p.x, 0) / pts.length;
  const y = pts.reduce((s, p) => s + p.y, 0) / pts.length;
  return { x, y };
}

// Normalized (0..1) landmark -> canvas pixel coords.
// Landmarks are NOT pre-mirrored; the canvas is visually mirrored via CSS, so
// we draw in raw coords and the CSS transform handles the mirror for us.
function toPx(pt) {
  return { x: pt.x * els.trail.width, y: pt.y * els.trail.height };
}

// ---------------------------------------------------------------------------
// Two-hand identity tracking
// ---------------------------------------------------------------------------

// MediaPipe's own per-frame Left/Right classification for detection `index`.
// Defensive about API shape: different tasks-vision releases have exposed
// this as `result.handedness` vs `result.handednesses`, and each entry as
// either a bare Category array or one wrapped in `.categories` — this reads
// whichever shape is actually present rather than assuming one.
// Note: the classification is computed from the raw (unmirrored) camera
// frame, so it reflects true anatomical Left/Right, not "which side of the
// mirrored screen it looks like" — irrelevant here since the label is only
// used as an internal identity key, never shown to the user.
function handednessLabel(result, index) {
  const list = result?.handedness ?? result?.handednesses ?? [];
  const entry = list[index];
  if (!entry) return null;
  const cat = Array.isArray(entry) ? entry[0] : entry?.categories?.[0];
  return cat?.categoryName ?? null;
}

// Assigns each of this frame's raw hand detections to a stable Left/Right
// identity. MediaPipe's own handedness label can flicker frame-to-frame for
// the same physical hand (especially when hands are close together or
// crossing), so identity is carried primarily by wrist-position continuity
// with the previous frame (within CONFIG.handTrackingMaxJump); the raw label
// is only used to seed a hand's identity the first time it appears with
// nothing nearby to match against.
function assignHandedness(detections) {
  const assigned = new Map(); // slot -> detection
  const remaining = [...detections];

  for (const slot of HAND_SLOTS) {
    const prevWrist = hands[slot].lastWrist;
    if (!prevWrist || remaining.length === 0) continue;
    let bestIdx = -1;
    let bestDist = Infinity;
    remaining.forEach((d, i) => {
      const d2 = dist(d.landmarks[0], prevWrist);
      if (d2 < bestDist) {
        bestDist = d2;
        bestIdx = i;
      }
    });
    if (bestIdx !== -1 && bestDist <= CONFIG.handTrackingMaxJump) {
      assigned.set(slot, remaining[bestIdx]);
      remaining.splice(bestIdx, 1);
    }
  }

  for (const d of remaining) {
    let slot = d.label === "Left" || d.label === "Right" ? d.label : null;
    if (!slot || assigned.has(slot)) {
      slot = HAND_SLOTS.find((s) => !assigned.has(s));
    }
    if (slot) assigned.set(slot, d);
  }

  return assigned;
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

  const rawLandmarks = result?.landmarks ?? [];
  const detections = rawLandmarks.map((lm, i) => ({
    landmarks: lm,
    label: handednessLabel(result, i),
  }));
  const assigned = assignHandedness(detections);

  const activeSlots = [];
  for (const slot of HAND_SLOTS) {
    const state = hands[slot];
    const det = assigned.get(slot);
    if (det) {
      state.active = true;
      state.landmarks = det.landmarks;
      state.lastWrist = det.landmarks[0];
      activeSlots.push(slot);
    } else {
      if (state.active) onHandLost(slot);
      state.active = false;
      state.landmarks = null;
      state.lastWrist = null;
    }
  }

  setStatus(activeSlots.length > 0);

  for (const slot of activeSlots) updateHandPose(slot);
  if (activeSlots.length > 0) resolvePinchGestures();

  for (const slot of activeSlots) {
    const state = hands[slot];
    if (state.erasing) {
      eraseAt(toPx(state.smoothPalm));
      drawEraserCursor(state.smoothPalm);
    } else {
      drawCursor(state.smooth, state.pinched);
    }
  }
  renderSelectionOverlay();

  if (CONFIG.showFingerDebug) {
    const parts = HAND_SLOTS.map((slot) => {
      const state = hands[slot];
      return state.active ? `${slot[0]}:${state.extendedCount}/5` : `${slot[0]}:–`;
    });
    els.fingerDebug.textContent =
      `${parts.join(" ")} · history ${historyStack.length} · ${selectMode}`;
  }

  updateHudText();
}

// Updates one active hand's smoothed points and its own independent gesture
// flags (pinch hysteresis, open-palm erase, thumbs-up undo, pinky-up color
// cycle) — the exact same single-hand state machine as before, just scoped
// to `hands[slot]`. Pinch is updated as a PURE boolean here (no draw/select
// side effects yet) because what a pinch means depends on the OTHER hand
// too; that dispatch happens afterward in resolvePinchGestures() once both
// hands' states are known for this frame.
function updateHandPose(slot) {
  const state = hands[slot];
  const hand = state.landmarks;

  const indexTip = hand[8];
  const thumbTip = hand[4];
  const pinchDist = dist(indexTip, thumbTip);
  state.extendedCount = countExtendedFingers(hand);
  const thumbsUpPoseNow = isThumbsUp(hand);
  const pinkyUpPoseNow = isPinkyUp(hand);

  const raw = { x: indexTip.x, y: indexTip.y };
  state.smooth = state.smooth
    ? {
        x: state.smooth.x + (raw.x - state.smooth.x) * CONFIG.smoothing,
        y: state.smooth.y + (raw.y - state.smooth.y) * CONFIG.smoothing,
      }
    : raw;

  const rawPalm = palmCenter(hand);
  state.smoothPalm = state.smoothPalm
    ? {
        x: state.smoothPalm.x + (rawPalm.x - state.smoothPalm.x) * CONFIG.smoothing,
        y: state.smoothPalm.y + (rawPalm.y - state.smoothPalm.y) * CONFIG.smoothing,
      }
    : rawPalm;

  // Pure pinch hysteresis + edge flags. No startStroke()/etc. here — see
  // resolvePinchGestures().
  const wasPinched = state.pinched;
  if (!state.pinched && pinchDist < CONFIG.pinchOn) state.pinched = true;
  else if (state.pinched && pinchDist > CONFIG.pinchOff) state.pinched = false;
  state.pinchJustStarted = !wasPinched && state.pinched;
  state.pinchJustEnded = wasPinched && !state.pinched;

  // Open-palm erase, with hysteresis on the extended-finger count so
  // hovering near the threshold doesn't flicker in and out of erase mode.
  // Gated on this hand's own !pinched/!thumbsUp/!pinkyUp exactly like the
  // single-hand version. Starting erase while a selection exists clears the
  // selection first — eraseAt() rebuilds fresh stroke objects for anything
  // it touches, which would otherwise leave selectionStrokes holding
  // references to objects no longer in `strokes`.
  if (
    !state.erasing &&
    !state.pinched &&
    !state.thumbsUp &&
    !state.pinkyUp &&
    state.extendedCount >= CONFIG.openPalmOnFingers
  ) {
    if (selectMode !== "idle") clearSelection();
    state.erasing = true;
    pushHistory();
  } else if (state.erasing && state.extendedCount <= CONFIG.openPalmOffFingers) {
    state.erasing = false;
  }

  // Thumbs-up / undo: edge-triggered per hand, same cooldown pattern as
  // before. Clears any active selection first so undo can never pop a
  // strokes snapshot out from under a live selectionStrokes reference.
  if (!state.erasing && !state.pinched && !state.pinkyUp) {
    if (!state.thumbsUp && thumbsUpPoseNow) {
      state.thumbsUp = true;
      const now = performance.now();
      if (now - state.lastUndoTs >= CONFIG.undoCooldownMs) {
        state.lastUndoTs = now;
        if (selectMode !== "idle") clearSelection();
        undo();
        flashHud("undo", CONFIG.undoFlashMs);
      }
    } else if (state.thumbsUp && !thumbsUpPoseNow) {
      state.thumbsUp = false;
    }
  } else {
    state.thumbsUp = false;
  }

  // Pinky-up / next color: same edge-trigger + cooldown pattern, same
  // selection-clearing rule as undo above.
  if (!state.erasing && !state.pinched && !state.thumbsUp) {
    if (!state.pinkyUp && pinkyUpPoseNow) {
      state.pinkyUp = true;
      const now = performance.now();
      if (now - state.lastColorCycleTs >= CONFIG.colorCycleCooldownMs) {
        state.lastColorCycleTs = now;
        if (selectMode !== "idle") clearSelection();
        nextColor();
        flashHud(`color: ${PALETTE_NAMES[colorIndex]}`, CONFIG.colorFlashMs);
      }
    } else if (state.pinkyUp && !pinkyUpPoseNow) {
      state.pinkyUp = false;
    }
  } else {
    state.pinkyUp = false;
  }
}

// The draw-vs-select-vs-move disambiguator. Runs once per frame after both
// hands' pinch states are known. Priority order, matching the spec exactly:
//   1. Both hands pinching right now -> selecting (always wins; finalizes
//      any single-hand draw/move in progress first so nothing is left dangling).
//   2. Otherwise, per hand, on a fresh pinch (edge-triggered):
//        inside an existing selection's box -> grab it (start moving)
//        anywhere else -> clear any existing selection, then draw normally
//   3. An already-held pinch continues whatever it's already doing (moving
//      or drawing); a release ends that stroke or drops the moved selection.
function resolvePinchGestures() {
  const L = hands.Left;
  const R = hands.Right;
  const bothPinching = L.active && R.active && L.pinched && R.pinched;

  if (bothPinching) {
    if (selectMode !== "selecting") {
      // Fresh box, from idle OR replacing whatever selection/move existed.
      // End any half-open stroke on either hand so this switch never leaves
      // one dangling.
      endStroke("Left");
      endStroke("Right");
      clearSelection();
      selectMode = "selecting";
    }
    liveBoxCorners.a = { ...L.smooth };
    liveBoxCorners.b = { ...R.smooth };
    return; // fully handled; no per-hand dispatch needed this frame
  }

  if (selectMode === "selecting") {
    // Was both-pinching last frame and isn't anymore -> commit using the
    // last live corners (at most one frame stale, imperceptible).
    commitSelection(liveBoxCorners.a, liveBoxCorners.b);
    selectMode = selectionStrokes.length ? "selected" : "idle";
    liveBoxCorners.a = liveBoxCorners.b = null;
  }

  for (const slot of HAND_SLOTS) {
    const state = hands[slot];
    if (!state.active) continue;
    const other = hands[slot === "Left" ? "Right" : "Left"];
    const otherPinching = other.active && other.pinched;

    if (state.pinchJustStarted && !otherPinching) {
      if (selectMode === "selected" && isInsideSelectionBox(state.smooth)) {
        selectMode = "moving";
        movingHand = slot;
        moveLastPoint = { ...state.smooth };
        pushHistory(); // so a move is undoable too, like draw/erase
      } else {
        if (selectMode === "selected" || selectMode === "moving") {
          clearSelection();
        }
        pushHistory();
        startStroke(slot);
      }
    } else if (state.pinched && selectMode === "moving" && movingHand === slot) {
      const dx = state.smooth.x - moveLastPoint.x;
      const dy = state.smooth.y - moveLastPoint.y;
      if (dx || dy) {
        translateSelection(dx, dy);
        moveLastPoint = { ...state.smooth };
      }
    } else if (state.pinched && state.current) {
      appendDrawPoint(slot);
    }

    if (state.pinchJustEnded) {
      if (selectMode === "moving" && movingHand === slot) {
        selectMode = "selected"; // drop it in place
        movingHand = null;
        moveLastPoint = null;
      } else if (state.current) {
        endStroke(slot);
      }
    }
  }
}

// A hand dropped out of tracking entirely this frame. Mirrors the old
// single-hand "no hand" cleanup, scoped to just that hand, plus resolving
// any two-hand state that hand was party to (never leave a move or a box
// stuck waiting on a hand that's no longer there).
function onHandLost(slot) {
  const state = hands[slot];
  if (state.current) endStroke(slot);
  state.erasing = false;
  state.thumbsUp = false;
  state.pinkyUp = false;
  state.pinched = false;
  state.smooth = null;
  state.smoothPalm = null;

  if (movingHand === slot) {
    // Lost tracking mid-grab — drop the selection where it is rather than
    // leaving "moving" stuck with no hand to drive it.
    selectMode = "selected";
    movingHand = null;
    moveLastPoint = null;
  }
  if (selectMode === "selecting") {
    // A box needs two simultaneous corners; losing one hand mid-box means
    // abandoning the in-progress box (it was never committed, so there's
    // nothing to fall back to) rather than committing a stale rectangle.
    selectMode = "idle";
    liveBoxCorners.a = liveBoxCorners.b = null;
  }
}

// Briefly override the gestureHint HUD text (e.g. "undo", "color: mint").
// Shared by every edge-triggered gesture so only one flash is ever "live" —
// a new flash simply replaces whatever was showing.
function flashHud(text, ms) {
  hudFlashText = text;
  hudFlashUntil = performance.now() + ms;
}

function describeHand(state) {
  if (!state.active) return null;
  if (state.erasing) return "erasing";
  if (state.pinched) return "drawing";
  return null;
}

function updateHudText() {
  const flashing = performance.now() < hudFlashUntil;
  let modeText;
  if (flashing) {
    modeText = hudFlashText;
  } else if (selectMode === "selecting") {
    modeText = "selecting";
  } else if (selectMode === "moving") {
    modeText = "moving";
  } else if (selectMode === "selected") {
    modeText = "selected — pinch inside to move";
  } else {
    const left = describeHand(hands.Left);
    const right = describeHand(hands.Right);
    modeText = left && right ? `${left} · ${right}` : left || right || "pinch to draw";
  }
  els.gestureHint.textContent = modeText;
  els.gestureHint.classList.toggle("flash", flashing);
}

// ---------------------------------------------------------------------------
// Stroke management
// ---------------------------------------------------------------------------
function startStroke(slot) {
  const strokeObj = { color: drawColor, points: [] };
  strokes.push(strokeObj);
  hands[slot].current = strokeObj;
}
function endStroke(slot) {
  hands[slot].current = null;
}

function appendDrawPoint(slot) {
  const state = hands[slot];
  const pts = state.current.points;
  const last = pts[pts.length - 1];
  if (!last || dist(last, state.smooth) > CONFIG.minSegment) {
    pts.push({ ...state.smooth });
    drawTrailIncrement(state.current);
  }
}

// Snapshot the current stroke list onto the undo history. This is a DEEP
// copy (fresh stroke objects, fresh point objects) rather than a shallow
// one: startStroke()/eraseAt() never mutate an existing point in place, but
// translateSelection() (move) does — it edits point.x/point.y directly so
// selected strokes keep their identity across a drag. A shallow copy would
// share those exact point objects with the live snapshot, so "undoing" a
// move would just show the already-moved position. Deep copy sidesteps that
// for every action uniformly, at a cost that's negligible at this scale.
function pushHistory() {
  historyStack.push(
    strokes.map((s) => ({ color: s.color, points: s.points.map((p) => ({ ...p })) }))
  );
}

// Reverts the last action — a whole draw stroke, erase hold, or move,
// whichever happened most recently — by restoring the strokes snapshot
// taken right before that action began. No-ops if there's no history yet.
function undo() {
  if (historyStack.length === 0) return;
  strokes = historyStack.pop();
  redrawTrail();
}

function drawTrailIncrement(strokeObj) {
  // Draw only the newest segment for efficiency (full redraw only on clear/resize).
  const pts = strokeObj.points;
  if (pts.length < 2) return;
  const a = toPx(pts[pts.length - 2]);
  const b = toPx(pts[pts.length - 1]);
  strokeSegment(trailCtx, a, b, strokeObj.color);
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

// Remove stroke points within CONFIG.eraserRadius px of centerPx, actually
// trimming them out of `strokes` (not just painting over them) so the erase
// survives a redraw/resize. Erasing a run of points from the middle of a
// stroke splits it into two separate strokes, so the trail doesn't draw a
// connecting line straight across the erased gap.
function eraseAt(centerPx) {
  const r2 = CONFIG.eraserRadius * CONFIG.eraserRadius;
  let changed = false;
  const next = [];

  for (const s of strokes) {
    let segment = [];
    for (const pt of s.points) {
      const p = toPx(pt);
      const dx = p.x - centerPx.x;
      const dy = p.y - centerPx.y;
      if (dx * dx + dy * dy <= r2) {
        changed = true;
        if (segment.length) {
          next.push({ color: s.color, points: segment });
          segment = [];
        }
      } else {
        segment.push(pt);
      }
    }
    if (segment.length) next.push({ color: s.color, points: segment });
  }

  if (changed) {
    strokes = next;
    redrawTrail();
  }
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

// Distinct eraser cursor: a large hollow (dashed) circle at the actual
// eraser radius, centered on the palm, so you can see exactly where and how
// big the eraser is — visually different from the small draw cursor.
function drawEraserCursor(pt) {
  const p = toPx(pt);
  overlayCtx.save();
  overlayCtx.beginPath();
  overlayCtx.setLineDash([6, 6]);
  overlayCtx.arc(p.x, p.y, CONFIG.eraserRadius, 0, Math.PI * 2);
  overlayCtx.strokeStyle = "rgba(255,255,255,.9)";
  overlayCtx.lineWidth = 2;
  overlayCtx.shadowBlur = 0;
  overlayCtx.stroke();
  overlayCtx.restore();

  // Small solid dot at the exact erase center for precision.
  overlayCtx.save();
  overlayCtx.beginPath();
  overlayCtx.arc(p.x, p.y, 3, 0, Math.PI * 2);
  overlayCtx.fillStyle = "rgba(255,255,255,.9)";
  overlayCtx.fill();
  overlayCtx.restore();
}

// ---------------------------------------------------------------------------
// Two-hand selection: geometry, hit-testing, rendering
// ---------------------------------------------------------------------------

function computeBoundingBox(strokeList) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const s of strokeList) {
    for (const p of s.points) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
  }
  return { minX, minY, maxX, maxY };
}

// Commits a selection from the two live box corners (normalized coords, any
// order — min/max below normalizes them regardless of which hand was
// top-left vs bottom-right). Selects every stroke with ANY point inside the
// box. selectionBox itself is then the TIGHT bounding box of just the
// selected strokes (not the drawn rectangle) — that's what's highlighted
// and what the "pinch inside to grab" hit-test uses, so the grabbable area
// always matches the visible content, not empty margin from a loosely-drawn box.
function commitSelection(a, b) {
  selectionStrokes = [];
  selectionBox = null;
  if (!a || !b) return;

  const minX = Math.min(a.x, b.x), maxX = Math.max(a.x, b.x);
  const minY = Math.min(a.y, b.y), maxY = Math.max(a.y, b.y);

  // Ignore accidental/degenerate boxes (e.g. hands briefly crossing paths)
  // rather than "selecting" a sliver of canvas.
  const wPx = (maxX - minX) * els.trail.width;
  const hPx = (maxY - minY) * els.trail.height;
  if (wPx < CONFIG.minSelectionBoxPx || hPx < CONFIG.minSelectionBoxPx) return;

  selectionStrokes = strokes.filter((s) =>
    s.points.some((p) => p.x >= minX && p.x <= maxX && p.y >= minY && p.y <= maxY)
  );
  if (selectionStrokes.length) selectionBox = computeBoundingBox(selectionStrokes);
}

function isInsideSelectionBox(normPt) {
  if (!selectionBox) return false;
  const tl = toPx({ x: selectionBox.minX, y: selectionBox.minY });
  const br = toPx({ x: selectionBox.maxX, y: selectionBox.maxY });
  const p = toPx(normPt);
  return (
    p.x >= tl.x - CONFIG.selectionHitPadding &&
    p.x <= br.x + CONFIG.selectionHitPadding &&
    p.y >= tl.y - CONFIG.selectionHitPadding &&
    p.y <= br.y + CONFIG.selectionHitPadding
  );
}

// Translates every selected stroke's points by (dx, dy) — normalized delta
// — IN PLACE. These are the same point objects referenced by `strokes`, so
// this is a real, persistent edit to the stroke data (survives redraws,
// resizes, etc.), not a rendering-only offset.
function translateSelection(dx, dy) {
  for (const s of selectionStrokes) {
    for (const p of s.points) {
      p.x += dx;
      p.y += dy;
    }
  }
  if (selectionBox) {
    selectionBox.minX += dx;
    selectionBox.maxX += dx;
    selectionBox.minY += dy;
    selectionBox.maxY += dy;
  }
  redrawTrail();
}

function clearSelection() {
  selectionStrokes = [];
  selectionBox = null;
  selectMode = "idle";
  movingHand = null;
  moveLastPoint = null;
}

function renderSelectionOverlay() {
  if (selectMode === "selecting" && liveBoxCorners.a && liveBoxCorners.b) {
    drawLiveSelectionBox(liveBoxCorners.a, liveBoxCorners.b);
  } else if (selectionBox && (selectMode === "selected" || selectMode === "moving")) {
    drawSelectionHighlight(selectionBox, selectMode === "moving");
  }
}

// (a) Live rectangle while two-hand boxing: dashed, neutral color, drawn
// directly between the two current pinch points every frame.
function drawLiveSelectionBox(aNorm, bNorm) {
  const a = toPx(aNorm), b = toPx(bNorm);
  const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
  const w = Math.abs(a.x - b.x), h = Math.abs(a.y - b.y);
  overlayCtx.save();
  overlayCtx.setLineDash([8, 6]);
  overlayCtx.strokeStyle = CONFIG.selectLiveColor;
  overlayCtx.lineWidth = 2;
  overlayCtx.strokeRect(x, y, w, h);
  overlayCtx.restore();
}

// (b) Committed selection at rest vs (c) being moved: same shape (the
// padded selectionBox), distinguished by color/weight/glow/dash so the two
// states are unmistakable at a glance.
function drawSelectionHighlight(box, moving) {
  const tl = toPx({ x: box.minX, y: box.minY });
  const br = toPx({ x: box.maxX, y: box.maxY });
  const pad = CONFIG.selectionHitPadding;
  const x = tl.x - pad, y = tl.y - pad;
  const w = br.x - tl.x + pad * 2, h = br.y - tl.y + pad * 2;
  const color = moving ? CONFIG.selectMoveColor : CONFIG.selectRestColor;

  overlayCtx.save();
  overlayCtx.setLineDash(moving ? [] : [4, 4]);
  overlayCtx.strokeStyle = color;
  overlayCtx.lineWidth = moving ? 3 : 2;
  overlayCtx.shadowColor = color;
  overlayCtx.shadowBlur = moving ? 20 : 10;
  overlayCtx.strokeRect(x, y, w, h);
  overlayCtx.restore();
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------
function setStatus(live) {
  els.statusDot.classList.toggle("live", live);
  els.statusText.textContent = live ? "tracking" : "looking for your hand";
}

// Single source of truth for "which color is active", used by both the
// mouse-click swatches and the pinky-up gesture so they can't drift out of
// sync — sets drawColor, colorIndex, and the swatch highlight together.
function setActiveColor(index) {
  colorIndex = ((index % PALETTE.length) + PALETTE.length) % PALETTE.length;
  drawColor = PALETTE[colorIndex];
  els.swatches
    .querySelectorAll(".swatch")
    .forEach((s, i) => s.classList.toggle("active", i === colorIndex));
}

function nextColor() {
  setActiveColor(colorIndex + 1);
}

function buildSwatches() {
  PALETTE.forEach((c, i) => {
    const b = document.createElement("button");
    b.className = "swatch";
    b.style.background = c;
    b.title = c;
    b.addEventListener("click", () => setActiveColor(i));
    els.swatches.appendChild(b);
  });
  setActiveColor(colorIndex);
}

els.toolbar.addEventListener("click", (e) => {
  const action = e.target?.dataset?.action;
  if (action === "clear") {
    strokes = [];
    hands.Left.current = null;
    hands.Right.current = null;
    historyStack = [];
    clearSelection();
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
