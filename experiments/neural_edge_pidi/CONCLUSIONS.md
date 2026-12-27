# What we have concluded so far (December 2026)

ODS is the F-score of the edges at one threshold for the whole dataset, from 0 to 1. Intervals are 95 %
paired bootstraps over images (1,000 resamples). The numbers on this page are listed with their source file
in `numbers.json`, or in `external_numbers.json` when they come from another paper.

## What the one-shot test showed

- **BIPEDv2: more accurate than TEED, at a higher cost.** Nano +0.0270 [+0.0157, +0.0442]. All three sizes
  are ahead, but TEED is smaller and about twice as fast in PyTorch.
- **BSDS500: worse than PiDiNet at the same architecture and cost.** Nano −0.0103, Small −0.0131,
  Base −0.0125, with all three intervals below zero.
- **UDED-29: TEED is best.** It is not a clean test for us: 25 of its 29 images guided our development.

Since the network is PiDiNet's, the BSDS gap comes from training and data, not from the architecture.

## Corrections to what we said before

1. **Our copy of PiDiNet's recipe was broken.** PiDiNet sums the per-pixel error and we averaged it, but we
   kept its weight decay, which then drove most weights to zero. The claim that our recipe beats theirs on
   the same model is **withdrawn**. The released models use another optimizer and are not affected.
2. **UDED was described as cleaner than it is.** None of its images were used in our training, but 25 were a
   development guard, and PiDiNet's published training list contains 3.
3. **UDED favours TEED's official code**, which enlarges small images 1.5× while ours does not. Enlarging
   every UDED-dev image 1.5× gives our Small +0.0216 [+0.0024, +0.0377], at more than twice the cost. This does
   not show that we would win: both models have to be measured with and without that rule.
4. **BSDS scores have some slack.** With several annotators there is more than one valid pixel matching: the
   same maps score 0.7599 or 0.7635. We always use one evaluator for both sides, so differences of a few
   thousandths against numbers from other papers mean nothing.

## Where the BSDS gap probably comes from (not proven)

- **PASCAL VOC helps us far less than it helps PiDiNet.** It adds 0.019 to PiDiNet on BSDS validation
  (0.757 → 0.776 in their paper) and 0.004 to our Small (0.7562 → 0.7599). The model sizes differ, so this
  is a lead, not proof. We also rotate, scale and mix VOC differently.
- **Black borders** appear when we rotate or shrink the training photos and create false contrasts.

## What we tried and dropped

Trained and rejected by a rule fixed in advance: extra augmentation, longer training and weight averaging on
the mixed recipe, self-distillation (first version), focal loss, one random annotator per step, dilation only
in deep stages, opponent-colour input, TEED's label lift and distilling DiffusionEdge.

Measured on the trained models without retraining (validation images, one model per size):

| Idea | Result |
|---|---|
| Remove the first side output of Small | BSDS val +0.0001 [−0.0005, +0.0006]; BIPEDv2 val −0.0028 [−0.0044, −0.0012] |
| Prune the 10 % least useful channels | BIPEDv2 val −0.0043 [−0.0077, −0.0019] |
| Edge thinning with the annotators' own orientation | BSDS val −0.0057; BIPEDv2 val −0.0038 |
| Surround inhibition after the network | all six settings lower BSDS val; the best loses 0.0010 |
| Input at 0.75× | UDED-dev −0.0419 |
| INT8 weights | the Nano used here (a diagnostic one) loses up to 0.0387 on UDED-dev and runs slower: 471.7 ms against 320.7 ms |

## Speed

ONNX Runtime takes Nano from 692.7 to 296.8 ms (1280×720, 6 threads), with no measurable ODS change on
validation. That does **not** make us faster than TEED: TEED takes 347.1 ms in PyTorch, and its 506.5 ms in
ONNX Runtime include 214.4 ms in an operation that does nothing (`PixelShuffle(1)`).

A narrower Small (132,585 parameters instead of 189,043) takes 271.0 ms against 528.9 ms. Those runs used
random weights, so they show speed and say nothing about accuracy. Wave 1, below, has the trained version.

## Wave 1: nothing adopted (2026-12-26)

Five runs, each changing one thing against an existing control, with the pass rule written before training
(`README.md` in this folder, section "Ola 1", and `plans/w1.json`):

Result, one seed each, difference against the mean of two retrained controls:

| Run | Result | Verdict |
|---|---|---|
| `w1_port_wd0` | BSDS val 0.7606 (it was 0.7102) | confirmed: the low score came from our bug |
| `w1_voc_official` | BSDS val +0.0022 [−0.0010, +0.0057] | does not pass |
| `w1_reflect` | BSDS val −0.0015 [−0.0051, +0.0019] | does not pass |
| `w1_selfdistill` | BSDS val −0.0043 [−0.0074, −0.0014] | worse; the idea is closed |
| `w1_slim` | BIPEDv2 val −0.0031 [−0.0050, −0.0012]; 905 ms against 1,806 ms (ONNX Runtime, 1 thread) | passes at the limit; treated as inconclusive |

The lower bound of `w1_slim` is −0.004997 against a margin of −0.005. Other bootstrap draws fall on either side, and it
fails the first margin, 0.003. We are not repeating it for now, so it is not adopted and the released models do not change.

The rules, as fixed before training:

| Run | Change | Passes if |
|---|---|---|
| `w1_port_wd0` | PiDiNet's recipe with our bug fixed (a check, not an improvement) | BSDS val ≥ 0.745 |
| `w1_voc_official` | VOC used the way PiDiNet does | BSDS val +0.003 and the interval above 0 |
| `w1_reflect` | mirrored photo instead of black borders | same |
| `w1_selfdistill` | self-distillation that replaces the label in every output | same |
| `w1_slim` | the narrower Small | BIPEDv2 val interval above −0.005, UDED-dev drop of at most 0.005, and faster |

Amended on 2026-12-24, before any training: the two controls are trained again next to the candidates, with two seeds
each (nine runs in total), because the old ones came from another platform. The margin of `w1_slim` went from 0.003 to
0.005: with the old one, a model identical to its control would have failed most of the time.

The rejected ideas were not going to be retuned; `w1_selfdistill` departs from that because the first version
did not reproduce the published method. One seed adopts nothing: whatever passes is repeated with two more.
The BSDS500 and BIPEDv2 tests are already spent, so any new public claim needs a test nobody has opened yet.

## More detail (Spanish)

- `INFORME.md`: the final report of the test.
- `MEJORAS_V2.md`: the research behind wave 1, with sources, rivals and the full list of experiments.
- `local_measurements/`: the raw results of the measurements without retraining.
