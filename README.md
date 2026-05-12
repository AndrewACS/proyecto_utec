---
title: Lemon Defect Detection
emoji: 🍋
colorFrom: yellow
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Lemon Defect Detection

Two-stage inference pipeline for lemon quality control.

**Stage 1 — Classifier:** Binary CNN → healthy / unhealthy  
**Stage 2 — YOLOv8 Segmentor:** Detects blemish, gangrene, illness, mould, dark_style_remains

## Usage
1. Go to **Models** tab → upload `lemon_classifier.onnx` and `lemon_seg.onnx`
2. Go to **Run inference** → upload lemon images → click **Run pipeline**
