# PiDi-Edge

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
counterparts; Nano costs 1.5× TEED's GMAC. Full tables, secondary results (UDED-29,
Small/Base vs TEED) and the whole pre-registration history are in
[`experiments/neural_edge_pidi/README.md`](experiments/neural_edge_pidi/README.md) (Spanish).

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
| `experiments/neural_edge_pidi/plans/` | frozen training plans (E1–E9) |
| `experiments/neural_edge_pidi/splits/` | frozen split manifests with per-file SHA-256 (no images) |
| `experiments/neural_edge_pidi/records/` | validation-stage scores, decisions, training verification and counts |
| `experiments/neural_edge_pidi/test/` | test lock, results, latency, rival-map hashes, weight hashes, counts |
| `docs/` | `demo.gif` (the animation above), the interactive `demo.html` it is rendered from (English/Spanish), and the two scripts that regenerate the GIF |
| `paper/` | the paper (Typst); every number is read from `numbers.json` at compile time: `typst compile --root . paper/paper.typ` |
| `space/` | Hugging Face Space (Gradio demo); `python space/build_space.py <dir>` assembles it with the weights |
| `PROVENANCE.json` | lab SHA-256 of every copied file and the two text substitutions applied |

Datasets (BSDS500, BIPEDv2, UDED, PASCAL-Context/VOC 2010) are not redistributed; the
split manifests record the source and hash of every file. Final weights (18 checkpoints)
are distributed separately; their hashes are in `test/weights.json`.

## License

Code: MIT (see `LICENSE`). Datasets keep their own licenses (BSDS500 is research-only).
