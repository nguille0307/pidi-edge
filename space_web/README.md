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

**Keep the photo's colours** (optional) copies the photo's colours onto the edges, on black. It is a drawing step
after the model: the edges and the scores below do not change.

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

**First version (December 2026).** Five more training runs were done after the test and none was adopted. The
conclusions, the pre-registration record and a script that recomputes the test results are in the
[GitHub repository](https://github.com/nguille0307/pidi-edge). The paper is a
[preprint on Zenodo](https://doi.org/10.5281/zenodo.25703664).

**License.** The code is MIT. The weights were trained on BSDS500 (research-only), PASCAL VOC and BIPEDv2, so use
them within the terms of those datasets.

Example images come from scikit-image's bundled data: `astronaut` (NASA, public domain),
`coffee` (Rachel Michetti, CC0) and `chelsea` (Stéfan van der Walt, CC0).
