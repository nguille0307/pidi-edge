// PiDi-Edge paper. Compile from the repository root:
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

// ---------- look ----------
// One colour per model family, everywhere in the paper.
#let ours = rgb("#257de0")
#let pidi = rgb("#f47230")
#let teed = rgb("#00b894")
#let ink = rgb("#191919")
#let muted = rgb("#666666")
#let hair = rgb("#e7e7e7")
#let base = rgb("#c2c2c2")
#let tint = rgb("#f1f6fd")
#let navy = rgb("#0f4a96")
#let sans = ("Segoe UI", "Libertinus Serif")
#let small(body) = text(font: sans, size: 7.5pt, body)

#set document(title: "PiDi-Edge", author: "Nelson Guillermo Sanchez Beard")
#set page(paper: "a4", margin: (x: 1.9cm, top: 1.5cm, bottom: 1.6cm), footer: context [
  #set text(font: sans, size: 7.5pt, fill: muted)
  PiDi-Edge #h(1fr) #counter(page).display("1 / 1", both: true)
])
#set text(size: 9.8pt, lang: "en", fill: ink)
#set par(justify: true, leading: 0.56em, spacing: 0.85em)
#set heading(numbering: "1")
#show heading.where(level: 1): it => block(above: 1.15em, below: 0.6em, {
  set text(font: sans, size: 12pt, weight: "bold", fill: navy)
  if it.numbering != none { counter(heading).display(); h(0.6em) }
  it.body
})
#let run(t) = text(font: sans, size: 8.8pt, weight: "bold", fill: navy)[#t.]
#set table(inset: (x: 5pt, y: 3.1pt), stroke: none, fill: (_, y) => if y == 0 { tint })
#show table: set text(font: sans, size: 7.8pt)
#show table: set par(justify: false)
#show table.cell.where(y: 0): set text(weight: "bold", fill: navy)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => block(width: 100%, align(left, text(size: 8.6pt)[
  #text(font: sans, size: 7.8pt, weight: "bold", fill: navy)[#it.supplement #context it.counter.display(it.numbering).] #it.body]))
#show figure: set block(above: 1.1em, below: 1.1em)
#show link: set text(fill: navy)
#let mk(c) = box(baseline: 0.5pt, circle(radius: 2.6pt, fill: c))
#let rule = table.hline(stroke: 0.5pt + base)

// largest gap between the six re-measured PiDiNet variants and the ODS printed in their paper
#let repro = calc.max(..("pidinet", "pidinet-l", "pidinet-small", "pidinet-small-l", "pidinet-tiny", "pidinet-tiny-l").map(m => {
  let k = "bench.pidinet." + m + ".result."
  calc.abs(val(k + "ods") - val(k + "paper_ods"))
}))

// ---------- title ----------
#block(width: 100%, inset: (bottom: 7pt), stroke: (bottom: 1.6pt + ours))[
  #text(font: sans, size: 19pt, weight: "bold", fill: navy)[PiDi-Edge]
  #v(-0.75em)
  #text(font: sans, size: 11.2pt)[Same architecture as PiDiNet, one recipe per dataset, and a pre-registered\ one-shot test against PiDiNet and TEED]
  #v(-0.35em)
  #small[Nelson Guillermo Sanchez Beard, independent researcher #h(0.7em) · #h(0.7em) December 2026 #h(0.7em) · #h(0.7em) #link("https://github.com/nguille0307/pidi-edge")[github.com/nguille0307/pidi-edge]]
]

#let card(c, big, what) = block(width: 100%, height: 1.75cm, inset: (x: 8pt, y: 7pt), fill: tint, stroke: (left: 2.5pt + c))[
  #text(font: sans, size: 13pt, weight: "bold")[#big]
  #v(-0.65em)
  #small(text(fill: muted, par(justify: false, leading: 0.45em, what)))
]
#grid(columns: (1fr, 1.15fr, 1.1fr, 0.95fr), gutter: 7pt,
  card(teed)[#sn("A4.delta", d: 3) ODS][Nano *beats* TEED on BIPEDv2 test, at a higher cost],
  card(pidi)[#fx(val("A2.delta"), 3) to #fx(val("A1.delta"), 3)][ODS on BSDS500 test: *loses* to PiDiNet at all three sizes],
  card(ours)[#fx(val("latency.pidi-edge-nano.parameters") / 1000, 0)k · #fx(val("latency.pidi-edge-small.parameters") / 1000, 0)k · #fx(val("latency.pidi-edge-base.parameters") / 1000, 0)k][parameters: Nano, Small and Base, as the three PiDiNets],
  card(navy)[1 opening][of the official tests, with claims and verdict rules fixed before],
)

#block(above: 0.9em)[
  #run[Abstract] We train three lightweight edge detectors with the architecture, parameter count and GMAC of
  PiDiNet-Tiny, PiDiNet-Small and PiDiNet, and compare them with the official PiDiNet and TEED checkpoints
  in one evaluator. Against PiDiNet only the training differs, and on BSDS500 our recipe loses at every size, by
  #fx(-val("A1.delta"), 3)–#fx(-val("A2.delta"), 3) ODS. On BIPEDv2 the 88k-parameter Nano beats TEED (ODS
  #n("A4.mean") vs #n("A4.rival"), Δ #sn("A4.delta") #ci("A4"), mean of three seeds). TEED has the same
  training images but a smaller network, so this gain belongs to architecture and recipe together. Claims and
  verdict rules were fixed before the final training, and our models were scored on the official tests once. A
  script recomputes every accuracy figure from per-image counts.
]

#let ph(n, m) = image("img/" + n + "_" + m, width: 100%)
#let head(c, a, b) = align(center, small[#if c != none { mk(c); h(2pt) }*#a*\ #text(fill: muted)[#b]])
#figure(
  grid(columns: (1fr,) * 5, column-gutter: 4pt, row-gutter: 4pt,
    head(none)[Input][photo], head(ours)[Nano][BSDS recipe], head(pidi)[PiDiNet-Tiny][BSDS500 + VOC],
    head(ours)[Nano][BIPED recipe], head(teed)[TEED][BIPEDv2],
    ..("coffee", "chelsea").map(n => (ph(n, "input.jpg"), ph(n, "nano_bsds.png"), ph(n, "pidinet_tiny.png"),
      ph(n, "nano_biped.png"), ph(n, "teed.png"))).flatten()),
  caption: [The training set decides what counts as an edge. BSDS-trained models draw object contours;
    BIPED-trained models also draw texture. Raw network output, inverted, before thinning; each model runs with its own
    test pipeline. Illustration only: two demo photos, not test images.],
) <qual>

= Introduction

Published scores of lightweight edge detectors such as PiDiNet @su2021pidinet and TEED @soria2023teed can
differ in training data and evaluation code as well as in the model. We ask a narrow question: *with
the architecture held fixed, how much does the training recipe matter, and does it change the ranking
against these two models?* We contribute:

#grid(columns: (1fr, 1fr), column-gutter: 1.4em, row-gutter: 0.8em,
  [*(i)* PiDi-Edge Nano, Small and Base: PiDiNet-Tiny, -Small and PiDiNet retrained with one recipe per dataset;],
  [*(ii)* a pre-registered comparison with paired bootstrap confidence intervals over several seeds;],
  [*(iii)* one positive result (BIPEDv2 against TEED) and one negative result (BSDS500 against PiDiNet);],
  [*(iv)* the record of the ideas that failed, and a script that recomputes the scores.])

= Model

PiDi-Edge is the PiDiNet network @su2021pidinet (@arch). Each block is a depthwise pixel-difference
convolution, a ReLU and a pointwise convolution with a residual shortcut; the difference type cycles through central, angular, radial
and vanilla. Every stage has a side output with deep supervision, as in HED and RCF @xie2015hed @liu2017rcf. For
deployment the pixel-difference convolutions are folded into plain convolutions.

// ---------- architecture diagram ----------
#let arch = {
  let bw = 3.2cm
  let gap = 0.65cm
  let x0 = 2.35cm
  let bx(i) = x0 + i * (bw + gap)
  let arrow(a, b, c: muted) = {
    place(line(start: a, end: b, stroke: 0.8pt + c))
    let d = 0.09cm
    if a.at(1) == b.at(1) {
      place(polygon(fill: c, (b.at(0), b.at(1)), (b.at(0) - 0.15cm, b.at(1) - d), (b.at(0) - 0.15cm, b.at(1) + d)))
    } else {
      place(polygon(fill: c, (b.at(0), b.at(1)), (b.at(0) - d, b.at(1) - 0.15cm), (b.at(0) + d, b.at(1) - 0.15cm)))
    }
  }
  let node(x, y, w, h, fillc, strokec, body) = place(dx: x, dy: y, rect(width: w, height: h, radius: 3pt, fill: fillc,
    stroke: 0.7pt + strokec, inset: 2pt, align(center + horizon, small(body))))
  let stages = (("Stage 1", "3 blocks", $C$, "full size"), ("Stage 2", "4 blocks", $2C$, "1/2"),
    ("Stage 3", "4 blocks", $4C$, "1/4"), ("Stage 4", "4 blocks", $4C$, "1/8"))
  box(width: 17.2cm, height: 4.75cm, {
    node(0cm, 0.05cm, 1.9cm, 1.15cm, white, base)[*Image*\ stem, $C$]
    for (i, (a, b, c, d)) in stages.enumerate() {
      arrow((if i == 0 { 1.9cm } else { bx(i) - gap }, 0.62cm), (bx(i), 0.62cm))
      node(bx(i), 0.05cm, bw, 1.15cm, rgb("#cce3fd"), ours)[*#a* · #b\ width #c · #d]
      arrow((bx(i) + bw / 2, 1.2cm), (bx(i) + bw / 2, 1.6cm))
      node(bx(i), 1.6cm, bw, 1.05cm, tint, rgb("#84b9f3"))[4 dilated 3×3 (5–11)\ + spatial attention]
      arrow((bx(i) + bw / 2, 2.65cm), (bx(i) + bw / 2, 3.05cm))
      node(bx(i), 3.05cm, bw, 0.5cm, white, rgb("#84b9f3"))[1×1, upsample]
      arrow((bx(i) + bw / 2, 3.55cm), (bx(i) + bw / 2, 4.05cm))
    }
    node(bx(0), 4.05cm, 4 * bw + 3 * gap, 0.6cm, ours, ours)[#text(fill: white)[*1×1 fusion → edge map* (supervised, as are the four side maps)]]
    place(dx: 0cm, dy: 1.85cm, box(width: 2cm, small(text(fill: muted)[Side outputs])))
  })
}
#figure(arch, kind: image, caption: [The network. Stages are joined by 2× max-pooling. $C$ = 20, 30 and 60 for Nano, Small and Base.]) <arch>

#figure(
  table(
    columns: (1.2fr, 1fr, 1fr, 1.2fr, 1fr),
    align: (left, right, right, left, right),
    table.header([Ours], [Parameters], [GMAC, 1280×720], [Same as], [Parameters]),
    [#mk(ours) Nano], [#ni("latency.pidi-edge-nano.parameters")], [#n("latency.pidi-edge-nano.gmac", d: 2)], [#mk(pidi) PiDiNet-Tiny], [#ni("latency.pidinet-tiny.parameters")],
    [#mk(ours) Small], [#ni("latency.pidi-edge-small.parameters")], [#n("latency.pidi-edge-small.gmac", d: 2)], [#mk(pidi) PiDiNet-Small], [#ni("latency.pidinet-small.parameters")],
    [#mk(ours) Base], [#ni("latency.pidi-edge-base.parameters")], [#n("latency.pidi-edge-base.gmac", d: 2)], [#mk(pidi) PiDiNet], [#ni("latency.pidinet.parameters")],
    rule,
    [#mk(teed) TEED (reference)], [#ni("latency.teed.parameters")], [#n("latency.teed.gmac", d: 2)], [—], [—],
  ),
  caption: [Deployed size and cost.],
) <cost>

= Training

#figure(
  table(
    columns: (auto, 1.3fr, 1.35fr, 1fr),
    align: left,
    table.header([Recipe], [Images per batch], [Augmentation], [Seeds]),
    [*BSDS*], [2/3 BSDS500 @arbelaez2011bsds, 1/3 PASCAL-Context on VOC 2010 @mottaghi2014context @everingham2010voc], [16 rotations × 3 scales × flips, as PiDiNet uses for BSDS], [3 Nano, 3 Small, 2 Base],
    [*BIPED*], [BIPEDv2 @soria2023dexined], [90° rotations and flips], [3 Nano, 3 Small, 2 Base],
    [*General*], [1/2 BIPEDv2, 1/2 BSDS500], [90° rotations and flips], [1 Nano, 1 Small],
  ),
  caption: [The three recipes, frozen before the 18 final runs (about #n("train.e9.gpu_hours_est", d: 1) T4 GPU-hours).],
) <recipes>

All runs use AdamW (learning rate $2 dot 10^(-3)$, weight decay $10^(-4)$, cosine schedule, 5 % warm-up),
batch 8, random 320 px crops, inputs in [0, 1], mixed precision and #ni("train.e9.steps") steps; only the last
checkpoint is kept. The loss is the RCF weighted cross-entropy on the four side maps and the fused map (counted
twice), plus 0.3 × a Tanimoto term on the fused map. We train on train+val: 300 BSDS500 images (consensus labels,
$eta = 0.3$) and the 200 BIPEDv2 training images.

The rivals are the official checkpoints, not retrained. TEED was trained on the same 200 BIPEDv2 images. PiDiNet
was trained on BSDS train+val and VOC Context as well, but not on identical files: its edge maps are no longer at
their original address, so we rebuilt ours from the PASCAL-Context annotations.

= Protocol

#run[Evaluator] We re-implemented the Berkeley benchmark (non-maximum suppression, matching with `maxDist`
0.0075, ODS, OIS, AP) in Python. On the BSDS500 test maps published by PiDiNet it gives ODS
#n("bench.validate_pidinet_bsds_200.ours.ods"), against #n("bench.validate_pidinet_bsds_200.matlab.ods") from
MATLAB. The six official PiDiNet checkpoints reproduce the ODS of their paper within #fx(repro, 4). All
evaluations are single-scale.

#run[Claims] Four primary claims were fixed before the final training. A1–A3 compare Nano, Small and Base
(BSDS recipe) with their PiDiNet counterparts on the #ni("test.bsds_test.images") BSDS500 test images; A4 compares Nano (BIPED
recipe) with TEED on the #ni("test.biped2_test.images") BIPEDv2 test images. The statistic is the mean ODS of our
seeds minus the ODS of the rival, with a paired bootstrap over images (#ni("test.resamples") resamples,
thresholds re-selected in each). A model *beats* its rival if the 95 % CI is above zero, *loses* if it is below, and
*ties* otherwise. S1, S2 (Small and Base against TEED) and all UDED results are secondary and carry no verdict.

#run[One-shot test] Scoring code and rival maps were committed and hashed before our models were scored, once,
on 15 December 2026. That record is commit `0a3341b` of a private development history, so readers cannot check
the order of events themselves. Which model is scored on which set was fixed the same day, before opening. The
rivals had been scored on these tests earlier, so their results were known when the claims were fixed. The BIPEDv2
test images had also served as the internal test of earlier, different models of ours.

#run[Development] Changes were screened on BSDS val, BIPEDv2 val and 25 UDED images. A change was adopted if it
raised ODS by at least 0.003 on its target set, with a 95 % CI above zero, and did not lower the other sets by more
than 0.003. None of the changes in @negatives passed. One recipe cannot serve both datasets: training on BSDS alone,
with full augmentation and #ni("train.e9.steps") steps, changes ODS by
#sn("cmp.audit.audit_ours_bsds_full_40k_vs_diag.bsds_val.delta", d: 3) #ci("cmp.audit.audit_ours_bsds_full_40k_vs_diag.bsds_val", d: 3)
on BSDS val but by #sn("cmp.audit.audit_ours_bsds_full_40k_vs_diag.biped2_val.delta", d: 3)
#ci("cmp.audit.audit_ours_bsds_full_40k_vs_diag.biped2_val", d: 3) on BIPEDv2 val. We therefore use one
recipe per dataset, judged only on its own set. Adding VOC to the BSDS recipe passed narrowly
(#sn("cmp.r1_voc21_vs_audit.bsds_val.delta") #ci("cmp.r1_voc21_vs_audit.bsds_val")).

= Results

// ---------- forest plots ----------
#let forest(rows, lo, hi, ticks, w: 7cm, lab: 5cm, rh: 0.5cm, val-w: 4.6cm, d: 4, mark: none, axis: none) = {
  let px(v) = lab + (v - lo) / (hi - lo) * w
  let bottom = rh * rows.len()
  box(width: lab + w + val-w, height: bottom + 0.42cm + if axis == none { 0cm } else { 0.35cm }, {
    set text(font: sans, size: 7.8pt)
    for v in ticks {
      place(line(start: (px(v), 0cm), end: (px(v), bottom), stroke: if v == 0 { 0.9pt + muted } else { 0.5pt + hair }))
      place(dx: px(v) - 1cm, dy: bottom + 0.1cm, box(width: 2cm, align(center, text(size: 7pt, fill: muted, if v == 0 [0] else if v > 0 { "+" + fx(v, 2) } else { fx(v, 2) }))))
    }
    if mark != none { place(line(start: (px(mark), 0cm), end: (px(mark), bottom), stroke: (paint: ours, thickness: 0.7pt, dash: "dashed"))) }
    if axis != none { place(dx: lab, dy: bottom + 0.42cm, box(width: w, align(center, text(size: 7pt, fill: muted, axis)))) }
    for (i, (k, label, c, solid, verdict)) in rows.enumerate() {
      let y = rh * (i + 0.5)
      place(dx: 0cm, dy: y - rh / 2, box(width: lab - 0.15cm, height: rh, align(left + horizon, label)))
      let (a, b, m) = (px(val(k + ".ci_low")), px(val(k + ".ci_high")), px(val(k + ".delta")))
      place(line(start: (a, y), end: (b, y), stroke: (paint: c, thickness: 1.7pt, cap: "round")))
      place(dx: m - 0.11cm, dy: y - 0.11cm, circle(radius: 0.11cm, fill: if solid { c } else { white }, stroke: 1.3pt + c))
      place(dx: lab + w + 0.2cm, dy: y - rh / 2, box(width: val-w - 0.2cm, height: rh, align(left + horizon)[#sn(k + ".delta", d: d) #text(fill: muted, ci(k, d: d)) #verdict]))
    }
  })
}
#let cl(id, a, k, r) = [*#id* #h(2pt) #a #text(fill: muted)[#n(k + ".mean") vs #r #n(k + ".rival")]]
#figure(
  forest((
    ("A1", cl("A1", "Nano", "A1", "PiDiNet-Tiny"), pidi, true, [*loses*]),
    ("A2", cl("A2", "Small", "A2", "PiDiNet-Small"), pidi, true, [*loses*]),
    ("A3", cl("A3", "Base", "A3", "PiDiNet"), pidi, true, [*loses*]),
    ("A4", cl("A4", "Nano", "A4", "TEED"), teed, true, [*beats*]),
    ("S1", cl("S1", "Small", "S1", "TEED"), teed, false, []),
    ("S2", cl("S2", "Base", "S2", "TEED"), teed, false, []),
  ), -0.025, 0.065, (-0.02, 0, 0.02, 0.04, 0.06), w: 6.6cm, lab: 5.9cm, axis: [ODS difference, ours − rival]),
  kind: image,
  caption: [The pre-registered claims: ODS difference with its 95 % CI. #mk(pidi) against PiDiNet on BSDS500 test;
    #mk(teed) against TEED on BIPEDv2 test. Filled: primary claims; open: secondary, without verdict.],
) <claims>

// ---------- accuracy against cost ----------
#let scatter(title, ylo, yhi, yt, series) = {
  let (w, h, l) = (6.6cm, 3.7cm, 1.05cm)
  let px(g) = l + (calc.log(g) - calc.log(4.5)) / (calc.log(120) - calc.log(4.5)) * w
  let py(v) = 0.5cm + h - (v - ylo) / (yhi - ylo) * h
  box(width: l + w, height: h + 1.35cm, {
    set text(font: sans, size: 7.5pt)
    place(dx: 0cm, dy: 0cm, text(weight: "bold", fill: navy, title))
    for v in yt {
      place(line(start: (l, py(v)), end: (l + w, py(v)), stroke: 0.5pt + hair))
      place(dx: 0cm, dy: py(v) - 0.12cm, box(width: l - 0.15cm, align(right, text(size: 7pt, fill: muted, fx(v, 2)))))
    }
    place(line(start: (l, py(ylo)), end: (l + w, py(ylo)), stroke: 0.6pt + base))
    for g in (5, 10, 20, 50, 100) { place(dx: px(g) - 0.5cm, dy: py(ylo) + 0.09cm, box(width: 1cm, align(center, text(size: 7pt, fill: muted, str(g))))) }
    place(dx: l, dy: py(ylo) + 0.42cm, box(width: w, align(center, text(size: 7pt, fill: muted)[GMAC at 1280×720 (log scale)])))
    for (c, pts) in series {
      for i in range(pts.len() - 1) {
        place(line(start: (px(pts.at(i).at(0)), py(pts.at(i).at(1))), end: (px(pts.at(i + 1).at(0)), py(pts.at(i + 1).at(1))), stroke: 1.5pt + c))
      }
      for (g, v, lb, up) in pts {
        place(dx: px(g) - 0.115cm, dy: py(v) - 0.115cm, circle(radius: 0.115cm, fill: c, stroke: 1pt + white))
        place(dx: px(g) - if up { 2.9cm } else { 1.5cm }, dy: py(v) + if up { -0.42cm } else { 0.19cm }, box(width: 3cm, align(if up { right } else { center }, lb)))
      }
    }
  })
}
#let g(k) = val("latency." + k + ".gmac")
#let o(k, s) = val("test." + k + "." + s + ".ods" + if k.contains("_") { "_mean" } else { "" })
#figure(
  grid(columns: 2, column-gutter: 1cm,
    scatter([BSDS500 test, ODS], 0.77, 0.815, (0.77, 0.78, 0.79, 0.80, 0.81), (
      (pidi, ((g("pidinet-tiny"), o("pidinet-tiny", "bsds_test"), [PiDiNet-Tiny], true), (g("pidinet-small"), o("pidinet-small", "bsds_test"), [PiDiNet-Small], true), (g("pidinet"), o("pidinet", "bsds_test"), [PiDiNet], true))),
      (ours, ((g("pidi-edge-nano"), o("bsds_nano", "bsds_test"), [Nano], false), (g("pidi-edge-small"), o("bsds_small", "bsds_test"), [Small], false), (g("pidi-edge-base"), o("bsds_base", "bsds_test"), [Base], false))),
    )),
    scatter([BIPEDv2 test, ODS], 0.85, 0.905, (0.85, 0.86, 0.87, 0.88, 0.89, 0.90), (
      (teed, ((g("teed"), o("teed", "biped2_test"), [TEED], true),)),
      (ours, ((g("pidi-edge-nano"), o("biped_nano", "biped2_test"), [Nano], false), (g("pidi-edge-small"), o("biped_small", "biped2_test"), [Small], false), (g("pidi-edge-base"), o("biped_base", "biped2_test"), [Base], false))),
    ))),
  kind: image,
  caption: [Accuracy against cost. Left: at the same cost, PiDiNet is ahead. Right: we are ahead of TEED at a higher
    cost. The vertical axes differ and do not start at zero.],
) <pareto>

#run[BSDS500] All three sizes lose to PiDiNet, with every interval below zero (@claims). The network is the same, so
the deficit comes from training.

#run[BIPEDv2] Nano beats TEED, and the point estimates grow with model size
(#sn("A4.delta", d: 3), #sn("S1.delta", d: 3), #sn("S2.delta", d: 3)); OIS and AP are also higher (@metrics).

#run[Cost] Each model runs at about the speed of its PiDiNet counterpart (@latency). Nano has
#x("ratio.pidi-edge-nano_vs_teed.gmac") the GMAC of TEED and takes #x("ratio.pidi-edge-nano_vs_teed.ms_6t") as
long with 6 threads: higher accuracy at a higher cost, not a better trade-off.

#run[UDED-29] This is UDED @soria2023teed without the one image that belongs to BSDS val. TEED has the best ODS
(#n("test.teed.uded29.ods", d: 3)), followed by our BIPED recipe
(#n("test.biped_base.uded29.ods_mean", d: 3)–#n("test.biped_small.uded29.ods_mean", d: 3)). Our BSDS recipe
(#n("test.bsds_base.uded29.ods_mean", d: 3)–#n("test.bsds_nano.uded29.ods_mean", d: 3)) scores above PiDiNet
(#n("test.pidinet-small.uded29.ods", d: 3)–#n("test.pidinet-tiny.uded29.ods", d: 3)); we computed no intervals. It is
not an untouched test: 25 of its #ni("test.uded29.images") images guided our development, and the published training
list of PiDiNet contains three. The pipelines also differ: TEED enlarges small images 1.5× before the network, and
ours does not.

#let ms(k, t) = [#n("latency." + k + ".ms_" + t + ".median", d: 0)]
#figure(
  table(
    columns: (1.5fr, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right),
    table.header([Median ms, 1280×720], [Ours, 6 threads], [Rival, 6 threads], [Ours, 1 thread], [Rival, 1 thread]),
    [Nano vs #mk(pidi) PiDiNet-Tiny], ms("pidi-edge-nano", "6t"), ms("pidinet-tiny", "6t"), ms("pidi-edge-nano", "1t"), ms("pidinet-tiny", "1t"),
    [Small vs #mk(pidi) PiDiNet-Small], ms("pidi-edge-small", "6t"), ms("pidinet-small", "6t"), ms("pidi-edge-small", "1t"), ms("pidinet-small", "1t"),
    [Base vs #mk(pidi) PiDiNet], ms("pidi-edge-base", "6t"), ms("pidinet", "6t"), ms("pidi-edge-base", "1t"), ms("pidinet", "1t"),
    [Nano vs #mk(teed) TEED], ms("pidi-edge-nano", "6t"), ms("teed", "6t"), ms("pidi-edge-nano", "1t"), ms("teed", "1t"),
  ),
  caption: [CPU latency in PyTorch: deployed models, median of 20 rounds after 3 warm-up rounds, one laptop CPU.],
) <latency>

= What did not work

#let neg(name, k) = ("cmp." + k + ".bsds_val", name, muted, true, [])
#let nf(rows, ax) = forest(rows, -0.022, 0.016, (-0.02, -0.01, 0, 0.01), w: 7.2cm, lab: 5.7cm, rh: 0.41cm, val-w: 4.3cm, mark: 0.003, axis: ax)
#figure(
  stack(spacing: 0.25cm,
    align(left, small[*Ideas*]),
    nf((
      neg([EMA self-distillation], "s1.s_e4_selfdistill_vs_diag"),
      neg([Hybrid focal loss], "s1.s_e6_focal_vs_diag"),
      neg([Random single annotator], "s1.s_e6_annotator_vs_diag"),
      neg([Dilation in stages 3–4 only#super[a]], "s1.s_e7_deepdilation_vs_diag"),
      neg([Opponent-colour stem#super[b]], "s1.s_e8_color_vs_diag"),
      neg([TEED-style label lift], "s2.s_e6_labellift_vs_diag"),
      neg([Distillation from DiffusionEdge @ye2024diffusionedge], "s2.s_e5_diffusionedge_vs_diag"),
    ), none),
    align(left, small[*Recipe variants*]),
    nf((
      neg([Full augmentation], "e1.small_full_vs_diag"),
      neg([Full augmentation, 30k steps#super[c]], "e3_full_vs_30k"),
      neg([16 rotations], "e1b.small_rot16_vs_diag"),
      neg([16 rotations + upscaling], "e1b.small_rot16_up_vs_diag"),
      neg([VOC:BSDS 1:1], "e2.small_voc11_vs_diag"),
      neg([VOC:BSDS 1:2], "e2.small_voc12_vs_diag"),
      neg([Weight EMA], "e3.small_ema_10k_vs_diag"),
      neg([Weight EMA, 30k steps], "e3.small_ema_30k_vs_diag"),
      neg([Weight EMA, 60k steps], "e3.small_ema_60k_vs_diag"),
    ), [BSDS-val ODS difference]),
  ),
  kind: image,
  caption: [Rejected changes: BSDS-val ODS difference and 95 % CI against the mixed recipe (1/2 BIPEDv2 + 1/2 BSDS, 10k
    steps, Small, one seed). Dashed: the +0.003 needed to adopt. #super[a] Tested for non-inferiority; rejected on UDED
    (#sn("cmp.s1.s_e7_deepdilation_vs_diag.uded_dev.delta") #ci("cmp.s1.s_e7_deepdilation_vs_diag.uded_dev")).
    #super[b] Its target was UDED (#sn("cmp.s1.s_e8_color_vs_diag.uded_dev.delta")
    #ci("cmp.s1.s_e8_color_vs_diag.uded_dev")). #super[c] Against the 30k-step run.],
) <negatives>

#run[A withdrawn comparison] We ported the optimizer and loss of PiDiNet to our pipeline, and the port was wrong: it averaged the
cross-entropy over pixels, where PiDiNet sums it, but kept the L2 penalty of Adam, and most weights collapsed to
zero. The final runs use AdamW (decoupled weight decay) and are not affected. With the penalty removed, the port goes from
#n("val.audit.audit_pidinet_recipe_40k/state_040000.bsds_val.ods") to #n("w1.w1_port_wd0.bsds_val.ods") on BSDS val without
VOC (Small, one seed), level with our BSDS recipe, which uses VOC
(#n("val.w1.c_bsds_s0/state_040000.bsds_val.ods") and #n("val.w1.c_bsds_s1/state_040000.bsds_val.ods"), two seeds). We
therefore do not claim that our recipe is better than theirs.

#run[After the test] We pre-registered four more changes to Small and trained them on the training split, one seed each,
against two retrained controls; they were judged on validation only. Three aimed at BSDS val and failed: VOC sampled and
augmented as in PiDiNet, #sn("w1.w1_voc_official.bsds_val.delta") #ci("w1.w1_voc_official.bsds_val")\; mirrored instead of
black borders, #sn("w1.w1_reflect.bsds_val.delta") #ci("w1.w1_reflect.bsds_val")\; and self-distillation in every output,
#sn("w1.w1_selfdistill.bsds_val.delta") #ci("w1.w1_selfdistill.bsds_val"). The fourth, a narrower Small with
#ni("w1.slim.parameters") parameters, takes #ni("w1.speed.w1_slim.ms_1t") ms instead of #ni("w1.speed.c_biped_s0.ms_1t") ms
(ONNX Runtime, 1 thread) and changes BIPEDv2 val by #sn("w1.w1_slim.biped2_val.delta") #ci("w1.w1_slim.biped2_val"). It
meets its non-inferiority margin of #n("w1.rule_n.margin", d: 3) only at the limit: the lower bound is
#n("w1.w1_slim.biped2_val.ci_low", d: 6), other bootstrap draws fall on either side, and it fails the margin of 0.003 that we
had set first and widened before training. We treat it as inconclusive. Nothing was adopted, and the released models are unchanged.

= Limitations

#run[The cause of the BSDS deficit is open] The main suspect is VOC: without it our Small reaches the BSDS-val level
that PiDiNet reports, but VOC helps us less than it helps their full-size model. Sampling and augmenting VOC as they do gave no
conclusive gain (Section 6). Our VOC labels, rebuilt from the annotations, were not tested separately.

#run[Two factors against TEED] Network and recipe both differ; we did not separate them, nor ablate the parts of the
final recipes.

#run[Scope] Nano and Base inherit the recipe tuned on Small; screening used one seed; each rival is a single
checkpoint; BIPEDv2 test has #ni("test.biped2_test.images") images; PiDiNet was not scored on BIPEDv2 nor TEED on
BSDS500 (outside the fixed scope); latency was measured on one CPU. Both official tests are now spent and will not be
used for tuning.

= Reproducibility

The repository contains the code, training plans, split manifests with SHA-256 hashes (no images), validation
records, pre-registration history, per-image test counts, hashes of the 18 final checkpoints and a demo.
`verify.py` recomputes all scores, claims, screening decisions and post-test runs from the counts and writes `numbers.json`, from
which this paper reads its results, tables and plots when compiled.

#let row(name, key, split) = (
  [#name], [#n("test." + key + "." + split + ".ods" + if key.contains("_") { "_mean" } else { "" })],
  [#n("test." + key + "." + split + ".ois" + if key.contains("_") { "_mean" } else { "" })],
  [#n("test." + key + "." + split + ".ap" + if key.contains("_") { "_mean" } else { "" })],
)
#let r(c, name, key, split) = { let cells = row("", key, split); ([#mk(c) #name], ..cells.slice(1)) }
#figure(
  grid(
    columns: (1fr, 1fr), column-gutter: 1em, align: top,
    table(
      columns: (1.9fr, 1fr, 1fr, 1fr), align: (left, right, right, right),
      table.header([BIPEDv2 test], [ODS], [OIS], [AP]),
      ..r(ours, "Nano (BIPED)", "biped_nano", "biped2_test"),
      ..r(ours, "Small (BIPED)", "biped_small", "biped2_test"),
      ..r(ours, "Base (BIPED)", "biped_base", "biped2_test"),
      ..r(teed, "TEED", "teed", "biped2_test"),
      table.cell(fill: tint, text(weight: "bold", fill: navy)[BSDS500 test]), table.cell(fill: tint)[], table.cell(fill: tint)[], table.cell(fill: tint)[],
      ..r(ours, "Nano (BSDS)", "bsds_nano", "bsds_test"),
      ..r(pidi, "PiDiNet-Tiny", "pidinet-tiny", "bsds_test"),
      ..r(ours, "Small (BSDS)", "bsds_small", "bsds_test"),
      ..r(pidi, "PiDiNet-Small", "pidinet-small", "bsds_test"),
      ..r(ours, "Base (BSDS)", "bsds_base", "bsds_test"),
      ..r(pidi, "PiDiNet", "pidinet", "bsds_test"),
    ),
    table(
      columns: (1.9fr, 1fr, 1fr, 1fr), align: (left, right, right, right),
      table.header([UDED-29], [ODS], [OIS], [AP]),
      ..r(ours, "Nano (BIPED)", "biped_nano", "uded29"),
      ..r(ours, "Small (BIPED)", "biped_small", "uded29"),
      ..r(ours, "Base (BIPED)", "biped_base", "uded29"),
      ..r(ours, "Nano (general)", "general_nano", "uded29"),
      ..r(ours, "Small (general)", "general_small", "uded29"),
      ..r(ours, "Nano (BSDS)", "bsds_nano", "uded29"),
      ..r(ours, "Small (BSDS)", "bsds_small", "uded29"),
      ..r(ours, "Base (BSDS)", "bsds_base", "uded29"),
      ..r(teed, "TEED", "teed", "uded29"),
      ..r(pidi, "PiDiNet-Tiny", "pidinet-tiny", "uded29"),
      ..r(pidi, "PiDiNet-Small", "pidinet-small", "uded29"),
      ..r(pidi, "PiDiNet", "pidinet", "uded29"),
    ),
  ),
  kind: table,
  caption: [Every score on every test set. Recipe in brackets. Ours: mean over seeds (general: one seed). Rivals: official checkpoints.],
) <metrics>

#set text(size: 7.6pt)
#set par(leading: 0.45em, spacing: 0.55em)
#bibliography("refs.bib", style: "ieee")
