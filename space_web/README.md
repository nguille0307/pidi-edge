---
title: PiDi-Edge
emoji: 🔳
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Lightweight edge detectors running in your browser
---

# PiDi-Edge demo

Edge detection with the released PiDi-Edge checkpoints. The models run **in your browser** (ONNX Runtime Web):
the image is never uploaded anywhere.

| Model | Parameters (deploy) | Same size as |
|---|---|---|
| Nano | 87,997 | PiDiNet-Tiny |
| Small | 189,043 | PiDiNet-Small |
| Base | 720,709 | PiDiNet |

- **BIPED recipe** (BIPEDv2): every visible edge, texture included.
- **BSDS recipe** (BSDS500 + PASCAL VOC): object contours, as annotated in BSDS500.
- **General mix**: trained on both kinds of data.

The weights are the first training seed of each model.

## What to expect

ODS (0 to 1, higher is better) on tests opened once; mean of 3 seeds (2 for Base), official rival checkpoints.

| Test | PiDi-Edge | Rival | Result |
|---|---|---|---|
| BIPEDv2 | Nano 0.8862 | TEED 0.8592 | more accurate; TEED is smaller and about twice as fast |
| BSDS500 | Nano 0.7801 | PiDiNet-Tiny 0.7905 | less accurate at the same cost |
| BSDS500 | Small 0.7853 | PiDiNet-Small 0.7985 | less accurate at the same cost |
| BSDS500 | Base 0.7951 | PiDiNet 0.8076 | less accurate at the same cost |

- For every visible edge, use a BIPED-recipe model. For object contours, the official PiDiNet is better than
  our BSDS recipe.
- On UDED-29, TEED scores highest (0.8282; our best is Small with the BIPED recipe, 0.8172). It is not a clean
  test for us, because 25 of its 29 images guided our development.
- The network is PiDiNet's; only the training differs.

**Work in progress (December 2026).** Five improvement runs are prepared and not launched. The GitHub
repository, with the conclusions, the pre-registration record and a script that recomputes the test results,
stays private until the work is finished.

Example images come from scikit-image's bundled data: `astronaut` (NASA, public domain),
`coffee` (Rachel Michetti, CC0) and `chelsea` (Stéfan van der Walt, CC0).
