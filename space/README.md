---
title: PiDi-Edge
emoji: 🔳
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
pinned: false
license: mit
short_description: Lightweight PiDiNet-sized edge detectors (Nano/Small/Base)
---

# PiDi-Edge demo

Edge detection with the released PiDi-Edge checkpoints, running on CPU.

| Model | Parameters (deploy) | Same size as |
|---|---|---|
| Nano | 87,997 | PiDiNet-Tiny |
| Small | 189,043 | PiDiNet-Small |
| Base | 720,709 | PiDiNet |

- **BSDS recipe** (BSDS500 + PASCAL VOC): object contours, as annotated in BSDS500.
- **BIPED recipe** (BIPEDv2): every visible edge, texture included.
- **General mix**: trained on both kinds of data.

The weights are the first training seed of each model. Results, the pre-registration record and a
script that recomputes every reported number are in the GitHub repository.

Example images come from scikit-image's bundled data: `astronaut` (NASA, public domain),
`coffee` (Rachel Michetti, CC0) and `chelsea` (Stéfan van der Walt, CC0).
