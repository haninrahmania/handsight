# Roadmap

The guiding principle: **build the load-bearing magic first, bare-bones, before
layering intelligence on top.** Each stage reuses the engine built in the last.

## Stage 1 — Air-drawing ✅ (current)

**Goal:** prove that drawing in the air feels instant and magical.

- [x] Webcam + MediaPipe hand tracking at framerate
- [x] Pinch detection with hysteresis (no flicker)
- [x] Smoothed fingertip → glowing trail
- [x] Clear + color controls

**Gate:** if this doesn't feel crisp and lag-free, tune `CONFIG` before moving
on. Nothing downstream matters if the core interaction feels laggy.

## Stage 2 — Identify

**Goal:** point at / dwell on anything → it tells you what it is.

- [ ] Add a serverless proxy (Next.js API route) holding the API key
- [ ] On a dwell-point gesture, crop the region around the fingertip
- [ ] Send crop to Gemini Flash → "what is this?" → floating label
- [ ] This is the simplest Layer-3 feature and unlocks object recognition for Stage 3

Why identify is next: it's one VLM call on a crop, and it's the same machinery
every later feature needs. Simplest possible introduction of Layer 3.

## Stage 3 — Objects as tools

**Goal:** grab a real object → wield its power. Pen → draw. Cup → pour. Etc.

- [ ] Add local object detection (Layer 2) so pointing highlights real objects instantly
- [ ] Grab-pose detection (hand closing over an object)
- [ ] Map recognized object → tool mode (pen→draw, eraser→erase, cup→pour)
- [ ] Per-tool effects driven by Layer-1 hand motion (all instant, no API mid-use)

The interaction-design challenge lives here: disambiguating point-to-highlight
vs. dwell-to-identify vs. grab-to-use so it feels intuitive, not cluttered.

## Stage 4 — Text

**Goal:** circle a word → translate / define / explain.

- [ ] Circle-gesture detection → capture the enclosed region
- [ ] Send crop to Gemini Flash for read + translate/define (one call)
- [ ] Result lifts off the page with a glow

Deliberately last: OCR-on-live-video is fiddly, and it reuses the
gesture→crop→VLM→overlay pipeline from Stages 2–3, so it's cheapest to add once
that exists.

## Cross-cutting polish (ongoing)

- [ ] Sound effects per tool
- [ ] Hand-motion particle trails
- [ ] Reduced-motion + keyboard-accessible fallbacks
- [ ] Deploy (static for Stages 1; Vercel + API route from Stage 2)
