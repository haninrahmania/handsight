# HandSight

Turn your webcam into a lens where **reality becomes interactive**. Pinch your
fingers in the air to draw. Pick up real objects to wield them as tools. Circle
text to translate it. Point at anything to identify it — all in real time, with
the fast stuff running entirely on your device.

> **Status:** Gate 1 — air-drawing. This is the load-bearing piece: pure local
> hand tracking, no network, full framerate. If drawing in the air feels
> instant and magical, the rest of the roadmap builds on the same engine.

## The idea

Most "AI vision" demos are one slow round-trip: send a picture, wait, get text
back. HandSight splits the work across three speeds so the moment-to-moment
interaction feels alive:

| Layer | Runs | Speed | Job |
|-------|------|-------|-----|
| **1 — Hand & gesture** | every frame | ~30fps, local | tracks your hand, drives instant feedback (the drawing, the cursor) |
| **2 — Object presence** | every few frames | ~5–10fps, local | knows roughly where real objects are, so pointing highlights instantly |
| **3 — Understanding** | on gesture only | ~1–2s, API | identifies *what* an object/word is — the smart reveal, fired only when you point/grab/circle |

The trick: you never *feel* Layer 3's latency, because Layers 1–2 respond
instantly and the intelligence arrives a beat later as a bonus, not a blocking
wait.

**Gate 1 (this commit) is Layer 1 only.**

## Run it

No build step. Serve the folder over HTTP (the webcam and ES modules need a
real origin, not `file://`):

```bash
# any static server works, e.g.
npx serve .
# or
python3 -m http.server 8000
```

Then open the local URL, click **Turn on camera**, and pinch your thumb and
index finger together to draw.

Requires a modern browser (Chrome/Edge/Safari) and a webcam. Everything in
Gate 1 runs locally — no data leaves your machine.

## Controls

- **Pinch** (thumb + index tip together) → draw
- **Release** the pinch → stop
- **clear** button → wipe the canvas
- **swatches** → change ink color

## Tuning the feel

The "does it feel magical" knobs live in `CONFIG` at the top of
[`src/js/main.js`](src/js/main.js):

- `pinchOn` / `pinchOff` — pinch sensitivity (hysteresis prevents flicker)
- `smoothing` — higher is snappier but jitterier; lower is smoother but laggier
- `minSegment` — ignores micro-jitter when holding still

These are meant to be adjusted live at your own webcam — lighting, camera, and
hand size all shift the sweet spot.

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). Short version:

1. ✅ **Air-drawing** — pinch to draw (Layer 1)
2. ⬜ **Identify** — point at anything, VLM tells you what it is (adds Layer 3)
3. ⬜ **Objects as tools** — grab a pen → draw, grab a cup → pour (Layers 2+3)
4. ⬜ **Text** — circle a word → translate / define / explain

## Tech

- [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe) — hand landmarks, in-browser, GPU-accelerated
- Vanilla JS + Canvas (no framework yet; migrates to Next.js when Layer 3's API proxy lands)
- Later: a lightweight in-browser object detector (Layer 2) + Gemini Flash via a serverless proxy (Layer 3)

## License

MIT — see [LICENSE](LICENSE).
