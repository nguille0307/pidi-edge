// PiDi-Edge paper (draft). Compile from the repository root:
//   typst compile --root . paper/paper.typ paper/paper.pdf
// Every result below is read from numbers.json at compile time (written by verify.py,
// which recomputes it from the committed per-image counts). Unknown keys stop the build.

#let N = json("/experiments/neural_edge_pidi/numbers.json")
#let val(k) = {
  if k not in N { panic("number not in numbers.json: " + k) }
  N.at(k).value
}
#let fx(x, d) = {
  let a = calc.round(calc.abs(x), digits: d)
  let parts = str(a).split(".")
  let frac = if parts.len() > 1 { parts.at(1) } else { "" }
  let body = if d > 0 { parts.at(0) + "." + frac + "0" * (d - frac.len()) } else { parts.at(0) }
  if x < 0 and a != 0 { "−" + body } else { body }
}
#let n(k, d: 4) = fx(val(k), d)
#let sn(k, d: 4) = if val(k) >= 0 { "+" + fx(val(k), d) } else { fx(val(k), d) }
#let ci(k, d: 4) = "[" + sn(k + ".ci_low", d: d) + ", " + sn(k + ".ci_high", d: d) + "]"
#let ni(k) = {
  let s = str(int(calc.round(val(k))))
  let out = ""
  for (i, c) in s.clusters().enumerate() {
    if i > 0 and calc.rem(s.len() - i, 3) == 0 { out += "," }
    out += c
  }
  out
}
#let x(k) = n(k, d: 1) + "×"

#set document(title: "PiDi-Edge")
#set page(paper: "a4", margin: (x: 2cm, y: 2cm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.58em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.1em, below: 0.6em)
#set table(stroke: (x, y) => if y <= 1 { (top: 0.5pt) } else { none }, inset: (x: 5pt, y: 3pt))
#show table: set text(size: 8.5pt)
#show figure.where(kind: table): set figure.caption(position: top)

#align(center)[
  #text(size: 15pt, weight: "bold")[PiDi-Edge: same architecture as PiDiNet, per-dataset recipes,\ and a pre-registered one-shot test against PiDiNet and TEED]
  #v(0.4em)
  [AUTHOR NAME] #h(1em) · #h(1em) Code, data manifests and every number: #link("https://github.com/nguille0307/pidi-edge")[`github.com/nguille0307/pidi-edge`]
]

#block(inset: (x: 1.2cm))[
  *Abstract.* We train three lightweight edge detectors whose architecture, parameter count and cost are
  identical to PiDiNet-Tiny, PiDiNet-Small and PiDiNet, so that against PiDiNet, trained on nearly the same
  data, any difference in accuracy comes from the training recipe. With one recipe per dataset, the
  88k-parameter Nano model beats TEED on BIPEDv2 (ODS #n("A4.mean") vs #n("A4.rival"), Δ #sn("A4.delta")
  #ci("A4"), mean of three seeds), and the larger models widen the margin; TEED has the same training data
  but a smaller network, so this gain belongs to architecture and recipe together. On BSDS500 the same family falls short of the official PiDiNet checkpoints by
  #fx(-val("A1.delta"), 3)–#fx(-val("A2.delta"), 3) ODS at every size. The hypotheses, verdict rules and
  test scope were fixed in advance, the evaluator was validated against the MATLAB benchmark, rivals were
  re-measured in the same harness, and the official tests were opened once. A script recomputes every
  number in this paper from committed per-image counts.
]

= Introduction

Lightweight edge detectors such as PiDiNet @su2021pidinet and TEED @soria2023teed are compared through
numbers reported under slightly different training data, evaluation code and test conditions. We ask a
narrow question: *if the architecture is held exactly fixed, how much does the training recipe matter, and
does it change the ranking against these two models?* To answer it without fooling ourselves we
pre-registered the hypotheses and the decision rules, validated the evaluator, and opened the official test
sets only once, after training had finished.

Contributions: (i) PiDi-Edge Nano / Small / Base, byte-for-byte the PiDiNet-Tiny / -Small / PiDiNet
architecture (equal parameters, GMAC and measured CPU latency); (ii) a fair, pre-registered comparison
with multi-seed paired bootstrap confidence intervals; (iii) the result that PiDiNet's network with a
per-dataset recipe beats TEED on BIPEDv2 at all three sizes, using TEED's training data at a higher cost, but
does not reach PiDiNet on BSDS500; (iv) a public record, including
the ideas that failed, and a verifier that recomputes every reported number.

= Model

PiDi-Edge follows PiDiNet @su2021pidinet. A pixel-difference stem feeds four stages of 3, 4, 4 and 4
residual blocks (widths $C$, $2C$, $4C$, $4C$; max-pooling between stages). Each block is a depthwise
pixel-difference convolution, ReLU and a pointwise convolution; the difference type cycles through
central (cd), angular (ad), radial (rd) and vanilla (cv). Every stage has a side output made of a compact
dilation module (four dilated $3 times 3$ convolutions, dilations 5–11) and a compact spatial attention
mask, reduced to one channel, upsampled and fused by a $1 times 1$ convolution, as in HED/RCF-style deep
supervision @xie2015hed @liu2017rcf. At deployment the pixel-difference convolutions are folded into plain
convolutions, so the deployed models are ordinary CNNs. Our code also contains a colour stem and a
refinement head; both were switched off because they did not pass the validation rule (Section 4).

#figure(
  table(
    columns: 5,
    align: (left, right, right, left, right),
    table.header([Ours], [Parameters], [GMAC (1280×720)], [Same as], [Parameters]),
    [Nano ($C = 20$)], [#ni("latency.pidi-edge-nano.parameters")], [#n("latency.pidi-edge-nano.gmac", d: 2)], [PiDiNet-Tiny], [#ni("latency.pidinet-tiny.parameters")],
    [Small ($C = 30$)], [#ni("latency.pidi-edge-small.parameters")], [#n("latency.pidi-edge-small.gmac", d: 2)], [PiDiNet-Small], [#ni("latency.pidinet-small.parameters")],
    [Base ($C = 60$)], [#ni("latency.pidi-edge-base.parameters")], [#n("latency.pidi-edge-base.gmac", d: 2)], [PiDiNet], [#ni("latency.pidinet.parameters")],
    [TEED (reference)], [#ni("latency.teed.parameters")], [#n("latency.teed.gmac", d: 2)], [—], [—],
  ),
  caption: [Deployed (reparameterized) size and cost. GMAC are counted on a 1280×720 input.],
) <cost>

= Training

All runs use AdamW (learning rate $2 dot 10^(-3)$, weight decay $10^(-4)$, cosine schedule with 5 % warm-up),
batch 8, random 320 px crops, mixed precision and #ni("train.e9.steps") steps; the loss is the RCF weighted
binary cross-entropy on the four side maps and the fused map plus 0.3 × a Tanimoto term. Only the final
checkpoint is kept. Training uses train+val, the protocol of the published baselines: BSDS500
@arbelaez2011bsds (300 images, consensus labels with $eta = 0.3$) and the 200 training images of BIPEDv2
@soria2023dexined. Three recipes were frozen before training:

- *BSDS row*: 2/3 BSDS + 1/3 PASCAL-Context/VOC 2010 @mottaghi2014context @everingham2010voc, full
  augmentation (16 rotations × 3 scales × flips, as in HED/RCF/PiDiNet). Nano ×3, Small ×3, Base ×2 seeds.
- *BIPED row*: BIPEDv2 only, 90° rotations and flips. Same seeds.
- *General*: 50 % BIPEDv2 + 50 % BSDS, one seed of Nano and Small (used for the demo).

The 18 runs took about #n("train.e9.gpu_hours_est", d: 1) T4 GPU-hours. The rivals are the official
checkpoints, already trained on the same data (PiDiNet: BSDS train+val + VOC; TEED: BIPEDv2 train), which
favours them: they are their authors' best published versions.

= Protocol

*Evaluator.* We re-implemented the Berkeley benchmark (NMS, correspondence with `maxDist` 0.0075, ODS, OIS,
AP) in Python. On the official PiDiNet BSDS test outputs it gives ODS #n("bench.validate_pidinet_bsds_200.ours.ods")
against #n("bench.validate_pidinet_bsds_200.matlab.ods") from MATLAB (difference
#n("bench.validate_pidinet_bsds_200.difference.ods", d: 3)), and the six official PiDiNet variants
reproduce their paper's Table 5 within 0.0015.

*Development.* All design decisions were taken on validation splits (BSDS val, BIPEDv2 val, a UDED
development split) with a pre-registered paired-bootstrap rule. Seven ideas (self-distillation, focal loss,
single-annotator labels, deeper dilation, a colour stem, label lifting and distillation from a diffusion
model) were screened and none passed; they are reported in the repository. An audit showed that the
recipe, not the model, explained our early gap on BSDS: with the same network, our recipe scores
#sn("cmp.audit_ours_vs_pidinet_recipe.bsds_val.delta", d: 3) #ci("cmp.audit_ours_vs_pidinet_recipe.bsds_val", d: 3)
BSDS-val ODS over PiDiNet's recipe ported to our code, but loses on BIPEDv2 val and UDED, which motivated
one recipe per dataset.

*Claims and verdicts.* Four primary claims were fixed before training: A1–A3 compare Nano, Small and Base
(BSDS row) with PiDiNet-Tiny, -Small and PiDiNet on the BSDS500 test set (#ni("test.bsds_test.images")
images); A4 compares Nano (BIPED row) with TEED on the BIPEDv2 test set (#ni("test.biped2_test.images")
images). The statistic is a multi-seed paired bootstrap over images (#ni("test.resamples") resamples) of
the difference in ODS between the mean of our seeds and the rival. A claim *beats* if the whole 95 % CI is
above zero, *loses* if it is below, and *ties* otherwise. Small and Base vs TEED (S1, S2) and the UDED
results are secondary and reported without verdicts. UDED-29 is UDED @soria2023teed without one image that
belongs to BSDS val, now training data for us and for PiDiNet.

*One-shot test.* The scoring code and the rival maps were committed and hashed before our models were
scored; the opening is recorded in `OPENED.json` (commit `0a3341b`, 15 December 2026). All evaluations are
single-scale.

= Results

#figure(
  table(
    columns: 5,
    align: (left, left, left, left, left),
    table.header([Claim], [Ours (mean ± s.d. of seeds)], [Rival], [Δ ODS [95 % CI]], [Verdict]),
    [A1 · BSDS], [Nano #n("A1.mean") ± #n("A1.std")], [PiDiNet-Tiny #n("A1.rival")], [#sn("A1.delta") #ci("A1")], [loses],
    [A2 · BSDS], [Small #n("A2.mean") ± #n("A2.std")], [PiDiNet-Small #n("A2.rival")], [#sn("A2.delta") #ci("A2")], [loses],
    [A3 · BSDS], [Base #n("A3.mean") ± #n("A3.std")], [PiDiNet #n("A3.rival")], [#sn("A3.delta") #ci("A3")], [loses],
    [*A4 · BIPEDv2*], [*Nano #n("A4.mean") ± #n("A4.std")*], [*TEED #n("A4.rival")*], [*#sn("A4.delta") #ci("A4")*], [*beats*],
    [S1 · BIPEDv2], [Small #n("S1.mean") ± #n("S1.std")], [TEED #n("S1.rival")], [#sn("S1.delta") #ci("S1")], [(secondary)],
    [S2 · BIPEDv2], [Base #n("S2.mean") ± #n("S2.std")], [TEED #n("S2.rival")], [#sn("S2.delta") #ci("S2")], [(secondary)],
  ),
  caption: [Pre-registered claims on the official test sets (ODS, single scale).],
) <claims>

#let row(name, key, split) = (
  [#name], [#n("test." + key + "." + split + ".ods" + if key.contains("_") { "_mean" } else { "" })],
  [#n("test." + key + "." + split + ".ois" + if key.contains("_") { "_mean" } else { "" })],
  [#n("test." + key + "." + split + ".ap" + if key.contains("_") { "_mean" } else { "" })],
)

#figure(
  grid(
    columns: 2, gutter: 1em,
    table(
      columns: 4, align: (left, right, right, right),
      table.header([BIPEDv2 test], [ODS], [OIS], [AP]),
      ..row("Nano (BIPED row)", "biped_nano", "biped2_test"),
      ..row("Small (BIPED row)", "biped_small", "biped2_test"),
      ..row("Base (BIPED row)", "biped_base", "biped2_test"),
      ..row("TEED", "teed", "biped2_test"),
      table.hline(stroke: 0.3pt),
      [BSDS500 test], [], [], [],
      ..row("Nano (BSDS row)", "bsds_nano", "bsds_test"),
      ..row("PiDiNet-Tiny", "pidinet-tiny", "bsds_test"),
      ..row("Base (BSDS row)", "bsds_base", "bsds_test"),
      ..row("PiDiNet", "pidinet", "bsds_test"),
    ),
    table(
      columns: 4, align: (left, right, right, right),
      table.header([UDED-29 (unseen)], [ODS], [OIS], [AP]),
      ..row("Nano (BIPED row)", "biped_nano", "uded29"),
      ..row("Small (BIPED row)", "biped_small", "uded29"),
      ..row("Base (BIPED row)", "biped_base", "uded29"),
      ..row("Nano (general)", "general_nano", "uded29"),
      ..row("Nano (BSDS row)", "bsds_nano", "uded29"),
      ..row("Base (BSDS row)", "bsds_base", "uded29"),
      ..row("TEED", "teed", "uded29"),
      ..row("PiDiNet-Tiny", "pidinet-tiny", "uded29"),
      ..row("PiDiNet", "pidinet", "uded29"),
    ),
  ),
  caption: [All three metrics. Our rows are means over seeds; rivals are the official checkpoints.],
) <metrics>

*BIPEDv2.* A4 holds: Nano beats TEED by #sn("A4.delta", d: 3) ODS, and Small and Base widen the gap
(#sn("S1.delta", d: 3) and #sn("S2.delta", d: 3)); OIS and AP move the same way (@metrics). *BSDS500.* All
three sizes lose to PiDiNet by about 0.01 ODS, with every interval below zero. *UDED-29.* TEED has the best
ODS (#n("test.teed.uded29.ods", d: 3)); our BIPED row is next (#n("test.biped_base.uded29.ods_mean", d: 3)–#n("test.biped_small.uded29.ods_mean", d: 3)).
Our BSDS row (#n("test.bsds_base.uded29.ods_mean", d: 3)–#n("test.bsds_nano.uded29.ods_mean", d: 3)) generalizes
better than PiDiNet (#n("test.pidinet.uded29.ods", d: 3)–#n("test.pidinet-tiny.uded29.ods", d: 3)), trained on the same data.

#figure(
  table(
    columns: 5, align: (left, right, right, right, right),
    table.header([1280×720, CPU, median ms], [Ours, 6 threads], [Rival, 6 threads], [Ours, 1 thread], [Rival, 1 thread]),
    [Nano vs PiDiNet-Tiny], [#n("latency.pidi-edge-nano.ms_6t.median", d: 0)], [#n("latency.pidinet-tiny.ms_6t.median", d: 0)], [#n("latency.pidi-edge-nano.ms_1t.median", d: 0)], [#n("latency.pidinet-tiny.ms_1t.median", d: 0)],
    [Small vs PiDiNet-Small], [#n("latency.pidi-edge-small.ms_6t.median", d: 0)], [#n("latency.pidinet-small.ms_6t.median", d: 0)], [#n("latency.pidi-edge-small.ms_1t.median", d: 0)], [#n("latency.pidinet-small.ms_1t.median", d: 0)],
    [Base vs PiDiNet], [#n("latency.pidi-edge-base.ms_6t.median", d: 0)], [#n("latency.pidinet.ms_6t.median", d: 0)], [#n("latency.pidi-edge-base.ms_1t.median", d: 0)], [#n("latency.pidinet.ms_1t.median", d: 0)],
    [Nano vs TEED], [#n("latency.pidi-edge-nano.ms_6t.median", d: 0)], [#n("latency.teed.ms_6t.median", d: 0)], [#n("latency.pidi-edge-nano.ms_1t.median", d: 0)], [#n("latency.teed.ms_1t.median", d: 0)],
  ),
  caption: [CPU latency (PyTorch, deployed models, median of 20 rounds after 3 warm-up rounds, one laptop CPU).],
) <latency>

*Cost.* Each PiDi-Edge model runs at the speed of its PiDiNet counterpart (@latency). Nano is not cheaper
than TEED: it has #x("ratio.pidi-edge-nano_vs_teed.gmac") TEED's GMAC and is #x("ratio.pidi-edge-nano_vs_teed.ms_6t")
slower with 6 threads. The BIPEDv2 result is therefore *more accurate at a higher cost*, not a better
trade-off.

= Discussion and limitations

The two comparisons isolate different things. Against PiDiNet the network is identical and the data nearly
so, and the official recipe still wins on BSDS. Against TEED the data is identical but the network is not:
the BIPEDv2 gain measures our architecture and recipe together, and we did not train TEED with our recipe to
separate them. Nor did we ablate which part of the recipe matters (loss, augmentation or data mix). The
BSDS-row models do generalize better to UDED than PiDiNet trained on the same data. We could
not close the BSDS gap. Untested suspects are our reconstruction of the VOC training data (the original
package is no longer available), input normalization and full-image training; this test set is spent and
will not be used to tune them. Further limitations: Nano and Base inherit the Small recipe without their
own length tuning; BIPEDv2 test has 50 images and UDED-29 has 29; PiDiNet was not scored on BIPEDv2 and
TEED was not scored on BSDS (outside the pre-registered scope); latency was measured on one CPU.

= Reproducibility

The repository contains the code, the frozen training plans, split manifests with per-file SHA-256 (no
images), the validation records of every experiment, the pre-registration history and the per-image test
counts. `verify.py` recomputes all scores, claims and decisions from those counts and writes
`numbers.json`; this paper reads its numbers from that file when it is compiled. The 18 final checkpoints
are released with their hashes as a GitHub release, and a small Gradio app in the repository runs them
on CPU.

#bibliography("refs.bib", style: "ieee")
