// Presentation: built by `make results/slides.pdf` (Typst). Numbers and figures come from results/ and figures/.
// UCF colours: gold #FFC904 and black. Put the real logo at slides/ucf_logo.png (a placeholder is drawn if absent).
#let dark = true                     // one-line switch: false = white background, black text
#let gold = rgb("#FFC904")
#let bg = if dark { black } else { white }
#let fg = if dark { white } else { black }
#let title-ink = if dark { gold } else { black }
#let email = "sazzad@ucf.edu"        // shown in the footer; change here

#let r = json("/results/results.json")
#let ev = json("/results/evaluation.json")
#let an = json("/results/analysis.json")
#let f(x, d: 3) = {
  let s = str(calc.round(x, digits: d))
  let parts = s.split(".")
  if parts.len() == 1 { s + "." + "0" * d } else { s + "0" * (d - parts.at(1).len()) }
}
#let n(x) = {
  let s = str(calc.round(x))
  let out = ""
  let k = 0
  for ch in s.rev().clusters() {
    if k > 0 and calc.rem(k, 3) == 0 { out = "," + out }
    out = ch + out
    k += 1
  }
  out
}
#let t = r.test
#let m = t.model.overall
#let neg = t.dummy.overall
#let perm = t.permuted.overall
#let pos = t.planted.overall
#let tuned = ev.tuned.overall
#let boot = ev.bootstrap
#let srcs = ("emps", "hrtem", "co3o4").filter(s => s in ev.tuned)
#let src-label = (emps: "EMPS", hrtem: "HRTEM", co3o4: "Co₃O₄")
#let by-dice = srcs.sorted(key: s => ev.tuned.at(s).dice)
#let pva = an.predicted_vs_actual
#let worst = by-dice.first()
#let best = by-dice.last()
#let db = an.database
#let n-img = srcs.map(s => db.at(s).images).sum()
#let n-part = srcs.map(s => db.at(s).particles).sum()

#set page(
  width: 33.867cm, height: 19.05cm, margin: (x: 1.6cm, top: 1.4cm, bottom: 2.6cm), fill: bg,
  footer: context [
    #set text(size: 16pt, fill: gold)
    #move(dx: -1.6cm, block(width: 100% + 3.2cm, height: 2.6cm, fill: black, stroke: (top: 4pt + gold), inset: (x: 1.6cm, y: 0.15cm))[
      #grid(columns: (1fr, 1fr, 1fr), align: (left + horizon, center + horizon, right + horizon),
        image("/slides/ucf_logo.png", height: 2.1cm), email, [#counter(page).display()])
    ])
  ],
  footer-descent: 0pt,
)
#set text(font: ("Times New Roman", "Liberation Serif", "Libertinus Serif"), size: 30pt, fill: fg)   // first one found is used
#set par(leading: 0.7em)
#set list(spacing: 1.1em)
#show heading.where(level: 1): it => { pagebreak(weak: true); set text(size: 40pt, fill: title-ink, weight: "bold"); block(below: 0.9em, it.body) }
#show figure.caption: set text(size: 12pt)

// ---- title ----
#page(footer: none, margin: 0cm)[
  #align(center + horizon)[
    #block(width: 100%, height: 100%, fill: bg, inset: 2.5cm)[
      #v(1fr)
      #text(size: 40pt, weight: "bold", fill: title-ink)[Segmenting nanoparticles \ in electron microscopy images]
      #v(0.6cm)
      #text(size: 22pt)[A small U-Net on three public datasets, one reproducible pipeline]
      #v(1.2cm)
      #text(size: 20pt)[Sakibul Islam Sazzad · EMA 5937, AI/ML for Materials Science · Project A]
      #v(1fr)
      #image("/slides/ucf_logo.png", height: 2cm)
    ]
  ]
]

= The question
- Particle size and shape come from EM images; segmentation is the first step
- Public EM data differ in file format, label type and pixel scale
- Pictures from one paper or one session look alike: a random split *leaks* and inflates the score
- Goal: one leak-free pipeline, a baseline model, and honest controls

= Three public sources, one database
#grid(columns: (1.15fr, 1fr), gutter: 1cm,
  [
    - *EMPS*: literature TEM/SEM, instance masks
    - *HRTEM*: raw `.dm3`, binary masks
    - *Co₃O₄*: binary masks, no pixel size
    - One DuckDB file, one schema, nm per pixel
    - #n(n-img) images, #n(n-part) labelled particles
  ],
  table(columns: (auto, auto, auto), align: (left, right, right), stroke: 0.5pt + gray,
    table.header[*source*][*images*][*particles*],
    ..srcs.map(s => (src-label.at(s), n(db.at(s).images), n(db.at(s).particles))).flatten()),
)

= `just` runs everything
#align(center)[
  #set text(size: 22pt)
  `just` → Containerfile → Makefile → scripts → `dataset.db` → tensors → `results.json` → report and slides
]
- `make` rebuilds only what changed
- Scale bars of EMPS read with a *human in the loop* (automatic detection matched 3 of 30 banners)
- Checks: no group, picture or tile on both sides of the split; rebuilds are byte-identical

= Splits by group, not by picture
- Group = paper (EMPS), session (HRTEM), image (Co₃O₄)
- #n(r.data.train_tiles) training, #n(r.data.val_tiles) validation, #n(r.data.test_tiles) held-out test tiles of #r.data.tile × #r.data.tile
- Particles are #{ f(r.data.test_foreground_rate * 100, d: 1) } % of test pixels: accuracy would be meaningless, so we use AUC, AP, Dice, IoU

= Model and controls
- U-Net, #n(r.model.parameters) parameters, BCE + Dice loss, AdamW with one-cycle schedule, #r.model.epochs epochs on CPU
- Threshold chosen on validation, applied once to the test set
- *Negative controls*: constant score; masks shuffled across tiles
- *Positive control*: the true mask is given as an input

= Held-out result next to the controls
#grid(columns: (1fr, 1.1fr), gutter: 1cm, align: horizon,
  image("/figures/roc.png", height: 10.5cm),
  [
    #set text(size: 26pt)
    #table(columns: (1fr, auto), stroke: 0.5pt + gray, align: (left, right),
      [*trained U-Net, AUC*], [*#f(m.auc)*],
      [95 % CI (groups)], [#f(boot.auc.low)–#f(boot.auc.high)],
      [negative: constant], [#f(neg.auc)],
      [negative: shuffled masks], [#f(perm.auc)],
      [positive: mask given], [#f(pos.auc)],
      [Dice at tuned threshold], [#f(tuned.dice)],
    )
  ],
)

= Where the model works
#image("/figures/confusion.png", width: 100%)
Best on #src-label.at(best) (Dice #f(ev.tuned.at(best).dice)), weakest on #src-label.at(worst) (Dice #f(ev.tuned.at(worst).dice))

= Predicted versus actual
#align(center, image("/figures/predicted_vs_actual.png", height: 8.2cm))
#text(size: 24pt)[Particle fraction agrees well (R² = #f(pva.fg_true.r2, d: 2)); particle counts and sizes much less (R² = #f(pva.n_true.r2, d: 2) and #f(pva.diam_true_px.r2, d: 2))]

= What the network learned
#grid(columns: (1.5fr, 1fr), gutter: 0.8cm, align: horizon,
  image("/figures/umap.png", width: 100%), image("/figures/shap_bar.png", height: 7.2cm))
#text(size: 24pt)[#upper(an.embedding.method) of the model's bottleneck features (left); SHAP of a surrogate that predicts per-tile Dice (right)]

= Limits and next steps
- Small baseline model, one split; metrics are per pixel, and particle counts and sizes are not yet reliable
- Validation AUC was still rising at the last epoch: longer training should help
- Co₃O₄ has no pixel size or session information, so its split is the weakest
- Next: larger or pre-trained encoders, instance-aware training, repeated runs over the cross-validation folds

= Take-away
- One command reproduces the data, model, report and these slides
- AUC #f(m.auc) and Dice #f(tuned.dice) on held-out groups, bracketed by negative and positive controls
- Code and report: github.com/SakibulIslamSazzad/emparticles_sazzad
