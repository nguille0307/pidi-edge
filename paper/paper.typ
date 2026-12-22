// PiDi-Edge paper (draft). Compile from the repository root:
//   typst compile --root . paper/paper.typ paper/paper.pdf
// Every result below is read from numbers.json at compile time (written by verify.py, which
// recomputes the accuracy numbers from the committed per-image counts). Unknown keys stop the
// build. Hand-typed constants (hyper-parameters, dataset sizes, seeds) come from plans/ and splits/.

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
#set page(paper: "a4", margin: (x: 2cm, y: 1.7cm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.58em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.1em, below: 0.6em)
#set table(stroke: (x, y) => if y <= 1 { (top: 0.5pt) } else { none }, inset: (x: 5pt, y: 3pt))
#show table: set text(size: 8.5pt)
#show figure.where(kind: table): set figure.caption(position: top)

// largest gap between the six re-measured PiDiNet variants and the ODS printed in their paper
#let repro = calc.max(..("pidinet", "pidinet-l", "pidinet-small", "pidinet-small-l", "pidinet-tiny", "pidinet-tiny-l").map(m => {
  let k = "bench.pidinet." + m + ".result."
  calc.abs(val(k + "ods") - val(k + "paper_ods"))
}))

#align(center)[
  #text(size: 15pt, weight: "bold")[PiDi-Edge: same architecture as PiDiNet, per-dataset recipes,\ and a pre-registered one-shot test against PiDiNet and TEED]
  #v(0.4em)
  [AUTHOR NAME] #h(1em) · #h(1em) Repository: #link("https://github.com/nguille0307/pidi-edge")[`github.com/nguille0307/pidi-edge`]
]

#block(inset: (x: 1.2cm))[
  *Abstract.* We train three lightweight edge detectors with the architecture, parameter count and GMAC of
  PiDiNet-Tiny, PiDiNet-Small and PiDiNet, and compare them with the official PiDiNet and TEED checkpoints
  in one evaluator. Against PiDiNet only the training differs. On BSDS500 our recipe loses at every size, by
  #fx(-val("A1.delta"), 3)–#fx(-val("A2.delta"), 3) ODS. On BIPEDv2 the 88k-parameter Nano beats TEED (ODS
  #n("A4.mean") vs #n("A4.rival"), Δ #sn("A4.delta") #ci("A4"), mean of three seeds). TEED has the same
  training images but a smaller and faster network, so this gain belongs to architecture and recipe
  together. Claims and verdict rules were fixed before the final training, and our models were scored on the
  official tests once. A script recomputes every accuracy figure from per-image counts.
]

= Introduction

Published scores of lightweight edge detectors such as PiDiNet @su2021pidinet and TEED @soria2023teed can
differ in training data and evaluation code as well as in the model. We ask a narrow question: *with
the architecture held fixed, how much does the training recipe matter, and does it change the ranking
against these two models?*

We contribute (i) PiDi-Edge Nano, Small and Base, which are PiDiNet-Tiny, -Small and PiDiNet retrained with
one recipe per dataset; (ii) a pre-registered comparison with paired bootstrap confidence intervals over
several seeds; (iii) one positive result (BIPEDv2 against TEED, at a higher cost) and one negative result
(BSDS500 against PiDiNet); and (iv) the record of the ideas that failed, with a script that recomputes the
scores.

= Model

PiDi-Edge uses the PiDiNet network @su2021pidinet. A pixel-difference stem feeds four stages of 3, 4, 4 and 4
residual blocks (widths $C$, $2C$, $4C$, $4C$; max-pooling between stages). A block is a depthwise
pixel-difference convolution, a ReLU and a pointwise convolution; the difference type cycles through
central, angular, radial and vanilla. Each stage has a side output (four dilated $3 times 3$ convolutions,
dilations 5–11, and a spatial attention mask) that is reduced to one channel, upsampled and fused by a
$1 times 1$ convolution, with deep supervision as in HED and RCF @xie2015hed @liu2017rcf. For deployment the
pixel-difference convolutions are folded into plain convolutions. @cost gives the resulting size and cost.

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

The final runs use AdamW (learning rate $2 dot 10^(-3)$, weight decay $10^(-4)$, cosine schedule, 5 % warm-up),
batch 8, random 320 px crops, inputs in [0, 1], mixed precision and #ni("train.e9.steps") steps. The loss is
the RCF weighted binary cross-entropy on the four side maps and the fused map (counted twice), plus 0.3 × a
Tanimoto term on the fused map. Only the last checkpoint is kept. Training uses train+val: the 300
images of BSDS500 @arbelaez2011bsds (consensus labels, $eta = 0.3$) and the 200 training images of BIPEDv2
@soria2023dexined. Three recipes were frozen before these runs:

- *BSDS row*: 2/3 BSDS + 1/3 PASCAL-Context on VOC 2010 @mottaghi2014context @everingham2010voc, with the
  augmentation of PiDiNet (16 rotations × 3 scales × flips). Three seeds for Nano and Small, two for Base.
- *BIPED row*: BIPEDv2 only, 90° rotations and flips. Same seeds.
- *General*: 1/2 BIPEDv2 + 1/2 BSDS, 90° rotations and flips. One seed for Nano and Small.

The 18 runs took about #n("train.e9.gpu_hours_est", d: 1) T4 GPU-hours. The rivals are the official
checkpoints, not retrained. TEED was trained on the same 200 BIPEDv2 images. PiDiNet was trained on BSDS
train+val and VOC Context as well, but not on identical files: the edge maps it used are no longer
at their original address, so we rebuilt ours from the PASCAL-Context annotations.

= Protocol

*Evaluator.* We re-implemented the Berkeley benchmark (non-maximum suppression, matching with `maxDist`
0.0075, ODS, OIS, AP) in Python. On the BSDS500 test maps published by PiDiNet it gives ODS
#n("bench.validate_pidinet_bsds_200.ours.ods"), against #n("bench.validate_pidinet_bsds_200.matlab.ods") from
MATLAB. The six official PiDiNet checkpoints reproduce the ODS of their paper within #fx(repro, 4).

*Development.* Changes were screened on BSDS val, BIPEDv2 val and 25 UDED images. A change was adopted if it
raised ODS by at least 0.003 on its target set, with a paired-bootstrap 95 % CI above zero, and did not lower
the other sets by more than 0.003. None of the changes in @negatives passed. With a single recipe
the datasets conflict: training on BSDS alone, with full augmentation and #ni("train.e9.steps")
steps, changes ODS by
#sn("cmp.audit.audit_ours_bsds_full_40k_vs_diag.bsds_val.delta", d: 3) #ci("cmp.audit.audit_ours_bsds_full_40k_vs_diag.bsds_val", d: 3)
on BSDS val but by #sn("cmp.audit.audit_ours_bsds_full_40k_vs_diag.biped2_val.delta", d: 3)
#ci("cmp.audit.audit_ours_bsds_full_40k_vs_diag.biped2_val", d: 3) on BIPEDv2 val. We therefore use one
recipe per dataset, judged only on its own set. Adding VOC to the BSDS row passed narrowly
(#sn("cmp.r1_voc21_vs_audit.bsds_val.delta") #ci("cmp.r1_voc21_vs_audit.bsds_val")).

We withdraw one development comparison, with the optimizer and loss of PiDiNet ported to our pipeline. The port
was wrong: it averaged the cross-entropy over pixels, where PiDiNet sums it, but kept the L2 penalty of Adam,
and most weights collapsed to zero. The final runs use AdamW (decoupled weight decay) and are not affected.

#let neg(name, k) = ([#name], [#sn("cmp." + k + ".bsds_val.delta")], [#ci("cmp." + k + ".bsds_val")])
#let negtable(title, ..rows) = table(
  columns: 3, align: (left, right, left),
  table.header([#title], [Δ ODS], [95 % CI]),
  ..rows.pos().flatten(),
)
#figure(
  grid(
    columns: 2, gutter: 1.5em, align: top,
    negtable([Screened idea],
      neg([EMA self-distillation], "s1.s_e4_selfdistill_vs_diag"),
      neg([Hybrid focal loss], "s1.s_e6_focal_vs_diag"),
      neg([Random single annotator], "s1.s_e6_annotator_vs_diag"),
      neg([Dilation in stages 3–4 only#super[a]], "s1.s_e7_deepdilation_vs_diag"),
      neg([Opponent-colour stem#super[b]], "s1.s_e8_color_vs_diag"),
      neg([TEED-style label lift], "s2.s_e6_labellift_vs_diag"),
      neg([Distillation, DiffusionEdge @ye2024diffusionedge], "s2.s_e5_diffusionedge_vs_diag"),
    ),
    negtable([Recipe variant],
      neg([Full augmentation], "e1.small_full_vs_diag"),
      neg([16 rotations], "e1b.small_rot16_vs_diag"),
      neg([16 rotations + upscaling], "e1b.small_rot16_up_vs_diag"),
      neg([VOC:BSDS 1:1], "e2.small_voc11_vs_diag"),
      neg([VOC:BSDS 1:2], "e2.small_voc12_vs_diag"),
      neg([Weight EMA], "e3.small_ema_10k_vs_diag"),
      neg([Weight EMA, 30k steps], "e3.small_ema_30k_vs_diag"),
      neg([Weight EMA, 60k steps], "e3.small_ema_60k_vs_diag"),
      neg([Full augmentation, 30k#super[c]], "e3_full_vs_30k"),
    ),
  ),
  caption: [Negative results: change in BSDS-val ODS against the mixed recipe (1/2 BIPEDv2 + 1/2 BSDS, 10k
    steps; Small, one seed). All were rejected. #super[a] Tested for non-inferiority; rejected on UDED
    (#sn("cmp.s1.s_e7_deepdilation_vs_diag.uded_dev.delta") #ci("cmp.s1.s_e7_deepdilation_vs_diag.uded_dev")).
    #super[b] Its target was UDED (#sn("cmp.s1.s_e8_color_vs_diag.uded_dev.delta")
    #ci("cmp.s1.s_e8_color_vs_diag.uded_dev")). #super[c] Against the 30k-step run in the row for that length.],
) <negatives>

*Claims.* Four primary claims were fixed before the final training. A1–A3 compare Nano, Small and Base (BSDS
row) with PiDiNet-Tiny, -Small and PiDiNet on the #ni("test.bsds_test.images") BSDS500 test images; A4
compares Nano (BIPED row) with TEED on the #ni("test.biped2_test.images") BIPEDv2 test images. The statistic
is the mean ODS of our seeds minus the ODS of the rival, with a paired bootstrap over images
(#ni("test.resamples") resamples, thresholds re-selected in each). A model *beats* its rival if the 95 % CI is
above zero, *loses* if it is below, and *ties* otherwise. Small and Base against TEED (S1, S2) and all UDED
results are secondary and carry no verdict.

*One-shot test.* Scoring code and rival maps were committed and hashed before our models were scored, once,
on 15 December 2026 (`OPENED.json`, commit `0a3341b` of the development history). Which model is scored on
which set was fixed the same day, before opening. The rivals had been scored on these tests
earlier, to validate the evaluator and set baselines, so their results were known when the claims were fixed. All evaluations
are single-scale.

*UDED-29* is UDED @soria2023teed without the one image that belongs to BSDS val. It is not an untouched test:
25 of its #ni("test.uded29.images") images are the ones used in development. We trained on none of them; the
published training list of PiDiNet contains three.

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

// Forest plot of the six comparisons, drawn from numbers.json
#let forest = {
  let lo = -0.03
  let hi = 0.07
  let w = 9.6cm
  let lab = 5.4cm
  let rh = 0.46cm
  let rows = (
    ("A1", [A1 · Nano vs PiDiNet-Tiny], true), ("A2", [A2 · Small vs PiDiNet-Small], true),
    ("A3", [A3 · Base vs PiDiNet], true), ("A4", [A4 · Nano vs TEED], true),
    ("S1", [S1 · Small vs TEED], false), ("S2", [S2 · Base vs TEED], false),
  )
  let px(v) = lab + (v - lo) / (hi - lo) * w
  let bottom = rh * rows.len() + 0.1cm
  set text(size: 8.5pt)
  box(width: lab + w, height: bottom + 0.95cm, {
    place(line(start: (px(0), 0cm), end: (px(0), bottom), stroke: (paint: black, thickness: 0.7pt, dash: "dashed")))
    place(line(start: (px(lo), bottom), end: (px(hi), bottom), stroke: 0.5pt))
    for v in (-0.02, 0, 0.02, 0.04, 0.06) {
      place(line(start: (px(v), bottom), end: (px(v), bottom + 0.1cm), stroke: 0.5pt))
      place(dx: px(v) - 1cm, dy: bottom + 0.17cm, box(width: 2cm, align(center, if v == 0 [0] else if v > 0 { "+" + fx(v, 2) } else { fx(v, 2) })))
    }
    place(dx: lab, dy: bottom + 0.58cm, box(width: w, align(center)[ODS difference, ours − rival]))
    for (i, (k, label, primary)) in rows.enumerate() {
      let y = rh * (i + 0.5)
      place(dx: 0cm, dy: y - 0.14cm, box(width: lab - 0.2cm, align(left, label)))
      let (a, b, m) = (px(val(k + ".ci_low")), px(val(k + ".ci_high")), px(val(k + ".delta")))
      place(line(start: (a, y), end: (b, y), stroke: 1pt))
      for e in (a, b) { place(line(start: (e, y - 0.08cm), end: (e, y + 0.08cm), stroke: 1pt)) }
      place(dx: m - 0.09cm, dy: y - 0.09cm, circle(radius: 0.09cm, fill: if primary { black } else { white }, stroke: 1pt))
    }
  })
}
#figure(
  forest,
  caption: [ODS difference with 95 % CI. A1–A3 on BSDS500 test; A4, S1 and S2 on BIPEDv2 test. Filled:
    primary claims; open: secondary.],
) <forest>

#let row(name, key, split) = (
  [#name], [#n("test." + key + "." + split + ".ods" + if key.contains("_") { "_mean" } else { "" })],
  [#n("test." + key + "." + split + ".ois" + if key.contains("_") { "_mean" } else { "" })],
  [#n("test." + key + "." + split + ".ap" + if key.contains("_") { "_mean" } else { "" })],
)

#figure(
  grid(
    columns: 2, gutter: 1.5em,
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
      ..row("Small (BSDS row)", "bsds_small", "bsds_test"),
      ..row("PiDiNet-Small", "pidinet-small", "bsds_test"),
      ..row("Base (BSDS row)", "bsds_base", "bsds_test"),
      ..row("PiDiNet", "pidinet", "bsds_test"),
    ),
    table(
      columns: 4, align: (left, right, right, right),
      table.header([UDED-29], [ODS], [OIS], [AP]),
      ..row("Nano (BIPED row)", "biped_nano", "uded29"),
      ..row("Small (BIPED row)", "biped_small", "uded29"),
      ..row("Base (BIPED row)", "biped_base", "uded29"),
      ..row("Nano (general)", "general_nano", "uded29"),
      ..row("Small (general)", "general_small", "uded29"),
      ..row("Nano (BSDS row)", "bsds_nano", "uded29"),
      ..row("Small (BSDS row)", "bsds_small", "uded29"),
      ..row("Base (BSDS row)", "bsds_base", "uded29"),
      ..row("TEED", "teed", "uded29"),
      ..row("PiDiNet-Tiny", "pidinet-tiny", "uded29"),
      ..row("PiDiNet-Small", "pidinet-small", "uded29"),
      ..row("PiDiNet", "pidinet", "uded29"),
    ),
  ),
  caption: [All three metrics. Our rows are means over seeds (general: one seed); rivals are the official checkpoints.],
) <metrics>

*BSDS500.* All three sizes lose to PiDiNet, with every interval below zero (@claims, @forest). *BIPEDv2.*
Nano beats TEED, and the point estimates grow with model size (#sn("A4.delta", d: 3), #sn("S1.delta", d: 3),
#sn("S2.delta", d: 3)); OIS and AP are also higher (@metrics). *UDED-29.* TEED has the best ODS
(#n("test.teed.uded29.ods", d: 3)), followed by our BIPED row
(#n("test.biped_base.uded29.ods_mean", d: 3)–#n("test.biped_small.uded29.ods_mean", d: 3)). Our BSDS row
(#n("test.bsds_base.uded29.ods_mean", d: 3)–#n("test.bsds_nano.uded29.ods_mean", d: 3)) scores above PiDiNet
(#n("test.pidinet-small.uded29.ods", d: 3)–#n("test.pidinet-tiny.uded29.ods", d: 3)); we computed no
intervals for UDED.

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

*Cost.* Each model runs at about the speed of its PiDiNet counterpart (@latency). Nano has
#x("ratio.pidi-edge-nano_vs_teed.gmac") the GMAC of TEED and takes
#x("ratio.pidi-edge-nano_vs_teed.ms_6t") as long with 6 threads. The BIPEDv2 result is higher accuracy at a
higher cost, not a better trade-off.

= Discussion and limitations

The two comparisons isolate different things. Against PiDiNet the network is the same, so the BSDS deficit
comes from training. We did not isolate the cause; the main suspect is our use of VOC (labels, augmentation,
mixing): without VOC our Small reaches the BSDS-val level that PiDiNet reports, but VOC helps us less than it
helps their full-size model. Against TEED both network and recipe differ; we did
not separate them, nor ablate the parts of the final recipes.

Other limits: Nano and Base inherit the recipe tuned on Small; screening used one seed; each rival is a
single checkpoint; BIPEDv2 test has #ni("test.biped2_test.images") images; PiDiNet was not scored on BIPEDv2
nor TEED on BSDS500 (outside the fixed scope); latency was measured on one CPU. Both official tests are now
spent and will not be used for tuning.

= Reproducibility

The repository contains the code, training plans, split manifests with SHA-256 hashes (no images), validation
records, pre-registration history, per-image test counts, hashes of the 18 final checkpoints and a demo.
`verify.py` recomputes all scores, claims and screening decisions
from the counts and writes `numbers.json`, from which this paper reads its results when compiled.

#set text(size: 8pt)
#set par(leading: 0.5em, spacing: 0.65em)
#bibliography("refs.bib", style: "ieee")
