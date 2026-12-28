# PiDi-Edge

> **Try it in your browser:** [the demo on Hugging Face](https://huggingface.co/spaces/guille0307/pidi-edge). The models run on
> your device, so your image is not uploaded.
>
> **Read the paper:** [preprint on Zenodo](https://doi.org/10.5281/zenodo.25703664), DOI `10.5281/zenodo.25703664`.
>
> **Status (December 2026): first version.** The results below come from the single opening of the official
> tests and do not change. Five more pre-registered runs were trained afterwards and none was adopted
> (see [`CONCLUSIONS.md`](experiments/neural_edge_pidi/CONCLUSIONS.md)).

Lightweight edge detectors (Nano / Small / Base) with the exact architecture and cost of
PiDiNet-Tiny / -Small / PiDiNet, trained with per-dataset recipes and compared against the
official PiDiNet and TEED checkpoints under one validated evaluator. Everything was
pre-registered and the official tests were opened **once** (`experiments/neural_edge_pidi/test/OPENED.json`).

<p align="center"><img src="docs/demo.gif" alt="Animated walk-through of the PiDi-Edge data flow" width="680"></p>

*How an image flows through the network, step by step (illustrative hand-picked weights, not the
trained model). Interactive version: open [`docs/demo.html`](docs/demo.html) in a browser.*

## Results (ODS, single scale, `maxDist` 0.0075; mean of seeds, 95 % paired-bootstrap CI)

| Claim | Ours | Rival | Δ [95 % CI] | Verdict |
|---|---|---|---|---|
| A1 BSDS | Nano 0.7801 | PiDiNet-Tiny 0.7905 | −0.0103 [−0.0153, −0.0059] | loses |
| A2 BSDS | Small 0.7853 | PiDiNet-Small 0.7985 | −0.0131 [−0.0187, −0.0079] | loses |
| A3 BSDS | Base 0.7951 | PiDiNet 0.8076 | −0.0125 [−0.0178, −0.0077] | loses |
| A4 BIPEDv2 | Nano 0.8862 | TEED 0.8592 | +0.0270 [+0.0157, +0.0442] | **beats** |

Nano/Small/Base have the same parameters, GMAC and CPU latency as their PiDiNet
counterparts; Nano costs 1.5× TEED's GMAC. Every score on every test set and the speed table
follow below; the whole pre-registration history is in
[`experiments/neural_edge_pidi/README.md`](experiments/neural_edge_pidi/README.md) (Spanish).

## Conclusions so far

- The test shows a more accurate detector than TEED on BIPEDv2 (at a higher cost) and a less accurate one than
  PiDiNet on BSDS500 (at the same cost). The network is PiDiNet's, so the BSDS gap is training and data.
- Two earlier statements were corrected: the comparison with PiDiNet's own recipe is **withdrawn** (our copy
  of it had a bug), and 25 of UDED's 29 images guided our development, so it is not a clean test.
- Five more runs were trained after the test and judged on validation only. **None was adopted.** With our bug fixed,
  the copy of PiDiNet's recipe is level with ours on BSDS validation, so we do not claim a better recipe.

The reasons, the ideas that failed and the results of those runs are in
[`CONCLUSIONS.md`](experiments/neural_edge_pidi/CONCLUSIONS.md).

## All test scores

ODS / OIS / AP on every set each model was scored on (the scope was fixed before the tests were
opened). Our rows are the mean over seeds; rivals are the official checkpoints. Generated from
`experiments/neural_edge_pidi/test/results.json`.

**BSDS500 test (200 images)**

| Model | Seeds | ODS | OIS | AP |
|---|---|---|---|---|
| Nano · BSDS recipe | 3 | 0.7801 | 0.7973 | 0.8150 |
| Small · BSDS recipe | 3 | 0.7853 | 0.8014 | 0.8196 |
| Base · BSDS recipe | 2 | 0.7951 | 0.8090 | 0.8267 |
| PiDiNet-Tiny (official) | 1 | 0.7905 | 0.8073 | 0.8196 |
| PiDiNet-Small (official) | 1 | 0.7985 | 0.8146 | 0.8283 |
| PiDiNet (official) | 1 | 0.8076 | 0.8243 | 0.8355 |

**BIPEDv2 test (50 images)**

| Model | Seeds | ODS | OIS | AP |
|---|---|---|---|---|
| Nano · BIPED recipe | 3 | 0.8862 | 0.8916 | 0.9325 |
| Small · BIPED recipe | 3 | 0.8915 | 0.8964 | 0.9356 |
| Base · BIPED recipe | 2 | 0.8981 | 0.9027 | 0.9357 |
| TEED (official) | 1 | 0.8592 | 0.8689 | 0.8945 |

**UDED-29 (29 images; 25 were our development guard, none in our training; PiDiNet's published training list contains 3 of them)**

| Model | Seeds | ODS | OIS | AP |
|---|---|---|---|---|
| Nano · BSDS recipe | 3 | 0.7276 | 0.7429 | 0.6400 |
| Small · BSDS recipe | 3 | 0.7171 | 0.7349 | 0.6332 |
| Base · BSDS recipe | 2 | 0.7016 | 0.7279 | 0.6232 |
| Nano · BIPED recipe | 3 | 0.8111 | 0.8251 | 0.7700 |
| Small · BIPED recipe | 3 | 0.8172 | 0.8275 | 0.7740 |
| Base · BIPED recipe | 2 | 0.8089 | 0.8172 | 0.7428 |
| Nano · general mix | 1 | 0.7656 | 0.7797 | 0.6862 |
| Small · general mix | 1 | 0.7549 | 0.7690 | 0.6680 |
| PiDiNet-Tiny (official) | 1 | 0.7007 | 0.7129 | 0.5882 |
| PiDiNet-Small (official) | 1 | 0.6975 | 0.7084 | 0.5872 |
| PiDiNet (official) | 1 | 0.6979 | 0.7071 | 0.5795 |
| TEED (official) | 1 | 0.8282 | 0.8361 | 0.7540 |

Not scored, by the pre-registered scope: PiDiNet on BIPEDv2, TEED on BSDS500, the BSDS-recipe
models on BIPEDv2, the BIPED-recipe models on BSDS500, and the general models on both.

## Speed (CPU, 1280×720, PyTorch, deployed models)

Median [Q1–Q3] of 20 rounds after 3 warm-up rounds, on one laptop CPU. Generated from
`experiments/neural_edge_pidi/test/latency.json`.

| Model | Parameters | GMAC | ms, 6 threads | ms, 1 thread |
|---|---|---|---|---|
| Nano | 87,997 | 9.71 | 750.0 [742.9–755.8] | 1118.5 [1113.5–1131.8] |
| PiDiNet-Tiny | 87,997 | 9.71 | 763.4 [759.0–771.6] | 1125.5 [1120.0–1144.6] |
| Small | 189,043 | 20.24 | 1018.1 [1001.3–1031.3] | 1703.6 [1688.9–1720.4] |
| PiDiNet-Small | 189,043 | 20.24 | 1024.6 [1000.8–1035.7] | 1743.5 [1719.8–1779.6] |
| Base | 720,709 | 74.64 | 2456.7 [2435.1–2487.3] | 4978.7 [4937.7–5026.8] |
| PiDiNet | 720,709 | 74.64 | 2482.7 [2443.5–2501.8] | 4973.0 [4948.4–5074.7] |
| TEED | 58,910 | 6.40 | 357.9 [354.2–363.3] | 810.2 [807.9–817.7] |

## Where it wins, where it loses

- **BIPEDv2:** all three sizes beat TEED on ODS, OIS and AP, but TEED is smaller and about twice as
  fast. More accurate at a higher cost, not a better trade-off. Same training data as TEED but a
  larger network, so the gain is architecture and recipe together; they were not separated.
- **BSDS500:** at identical architecture and speed, the official PiDiNet checkpoints are better at
  every size. For BSDS-style object contours, use PiDiNet.
- **UDED-29:** TEED has the best ODS and OIS; our BIPED-recipe models come next, and the
  BSDS-recipe models score above PiDiNet (no intervals were computed for this set).
- **What differs from PiDiNet:** only the training recipe (loss, schedule, augmentation and a
  per-dataset data mix); the network is identical and the data nearly so. Which part of the recipe
  matters was not ablated.
- **Why use it:** a drop-in, retrained replacement for PiDiNet at each size, a BIPED-style detector
  more accurate than TEED, and a record in which every number can be recomputed.


## Use the weights

Download a checkpoint from the [v1.0 release](https://github.com/nguille0307/pidi-edge/releases/tag/v1.0) into `weights/`
(`space/README.md` describes which recipe suits which images), then:

```python
import torch
from pidiedge.pidi_edge import build_pidi_edge, reparameterize

state = torch.load("weights/biped_nano_s0.pt", map_location="cpu", weights_only=True)
model = build_pidi_edge(state["variant"], **state["overrides"])
model.load_state_dict(state["model"])
model = reparameterize(model.eval())       # plain convolutions, same output
edges = model(image)                        # image: float RGB in [0, 1], shape (N, 3, H, W)
```

`space_web/` is a demo page that runs the models in the browser ([the Hugging Face Space](https://huggingface.co/spaces/guille0307/pidi-edge)),
with an option to draw the edges in the photo's own colours;
`space/` is the same idea as a local Gradio app.

## Check every number

No dataset or GPU needed: the per-image match counts of every scored model are in the repo.

```
pip install -e .
python experiments/neural_edge_pidi/verify.py
```

It re-hashes the counts, recomputes every ODS/OIS/AP and every claim (same bootstrap,
seed 0) and the validation-stage decisions, and fails on any mismatch. It also writes
`numbers.json`; `verify.py --check <file>` lists any number in a document that has no
source there or in `external_numbers.json` (values quoted from other papers).

## Layout

| Path | What |
|---|---|
| `src/pidiedge/` | model (`pidi_edge.py`), data, training, evaluator (`pidi_eval.py`, validated against the MATLAB BSDS benchmark) |
| `experiments/neural_edge_pidi/manage.py` | every step: data manifests, Colab/Kaggle packages, scoring, rival maps, the one-shot test, latency |
| `experiments/neural_edge_pidi/CONCLUSIONS.md` | conclusions, corrections, failed ideas and wave 1; `INFORME.md` and `MEJORAS_V2.md` have the full reports (Spanish) |
| `experiments/neural_edge_pidi/plans/` | frozen training plans (E1–E9) and the plan of wave 1 (`w1.json`) |
| `experiments/neural_edge_pidi/local_measurements/` | speed and ablation measurements without retraining |
| `experiments/neural_edge_pidi/splits/` | frozen split manifests with per-file SHA-256 (no images) |
| `experiments/neural_edge_pidi/records/` | validation-stage scores, decisions, training verification and counts |
| `experiments/neural_edge_pidi/test/` | test lock, results, latency, rival-map hashes, weight hashes, counts |
| `docs/` | `demo.gif` (the animation above), the interactive `demo.html` it is rendered from (English/Spanish), and the two scripts that regenerate the GIF |
| `paper/` | the source of [the paper](https://doi.org/10.5281/zenodo.25703664) (Typst); every number is read from `numbers.json` at compile time: `typst compile --root . paper/paper.typ`. Figure 1 comes from `experiments/neural_edge_pidi/make_qualitative.py` |
| `space_web/` | Hugging Face Space: a static page that runs the models in the browser; `python space_web/build_web.py <dir>` exports the weights to ONNX, checks them against PyTorch and assembles it |
| `space/` | the demo as a Gradio app for local use; `python space/build_space.py <dir>` assembles it with the weights |
| `PROVENANCE.json` | lab SHA-256 of every copied file and the two text substitutions applied. Three modules changed after training to add wave 1; the exact code that trained the released models is at commit `a25c2f9` |

Datasets (BSDS500, BIPEDv2, UDED, PASCAL-Context/VOC 2010) are not redistributed; the
split manifests record the source and hash of every file. The 18 final checkpoints are in the
[v1.0 release](https://github.com/nguille0307/pidi-edge/releases/tag/v1.0) with a `SHA256SUMS` file; the same hashes are in `test/weights.json`.

## License

Code: MIT (see `LICENSE`). Datasets keep their own licenses (BSDS500 is research-only); the released
weights were trained on them, so use the weights within those terms.
