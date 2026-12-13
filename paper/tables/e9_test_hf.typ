// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 5,
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Scorer*], [*k=1*], [*k=2*], [*k=3 (native)*], [*k=4*],
    table.hline(stroke: 0.5pt),
    [bare Inkling letters], table.cell(fill: rgb("#e5f5f2"))[35.50 / 0.681], table.cell(fill: rgb("#e1f4f0"))[37.75 / 0.687], table.cell(fill: rgb("#d8f0eb"))[43.00 / 0.597], table.cell(fill: rgb("#daf1ed"))[41.50 / 0.635],
    [bare + temperature], table.cell(fill: rgb("#e5f5f2"))[35.50 / 0.619], table.cell(fill: rgb("#e1f4f0"))[37.75 / 0.619], table.cell(fill: rgb("#d8f0eb"))[43.00 / 0.597], table.cell(fill: rgb("#daf1ed"))[41.50 / 0.628],
    [CLM head, one per k], table.cell(fill: rgb("#d7f0eb"))[43.50 / 0.609], table.cell(fill: rgb("#ccece6"))[49.75 / 0.585], table.cell(fill: rgb("#caebe4"))[51.25 / 0.551], table.cell(fill: rgb("#d4efe9"))[45.25 / 0.613],
    [CLM head, elastic], table.cell(fill: rgb("#d3efe9"))[45.75 / 0.595], table.cell(fill: rgb("#c9ebe4"))[51.50 / 0.574], table.cell(fill: rgb("#ccece5"))[50.00 / 0.562], table.cell(fill: rgb("#d3efe9"))[45.50 / 0.612],
    [E2 chat LoRA, letters], table.cell(fill: rgb("#def3ee"))[39.50 / 0.649], table.cell(fill: rgb("#cfede7"))[48.25 / 0.587], table.cell(fill: rgb("#ccece6"))[49.75 / 0.592], table.cell(fill: rgb("#d1eee8"))[47.00 / 0.597],
    [E2 chat LoRA + elastic head], table.cell(fill: rgb("#d6f0eb"))[44.00 / 0.602], table.cell(fill: rgb("#c8eae3"))[52.25 / 0.576], table.cell(fill: rgb("#c5e9e2"))[54.00 / 0.564], table.cell(fill: rgb("#cbebe5"))[50.75 / 0.582],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA, letters*], table.cell(fill: rgb("#cbebe5"))[50.75 / 0.572], table.cell(fill: rgb("#b8e4db"))[61.75 / 0.491], table.cell(fill: rgb("#a9dfd4"))[*70.50* / 0.393], table.cell(fill: rgb("#ade0d6"))[68.25 / 0.414],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA + head*], table.cell(fill: rgb("#c8ebe4"))[52.00 / 0.565], table.cell(fill: rgb("#b6e4db"))[*62.75* / 0.487], table.cell(fill: rgb("#a9dfd4"))[*70.50* / 0.392], table.cell(fill: rgb("#ade0d6"))[68.00 / 0.411],
    [unfrozen core, letters], table.cell(fill: rgb("#c2e8e0"))[*55.75* / 0.531], table.cell(fill: rgb("#b7e4db"))[62.25 / 0.517], table.cell(fill: rgb("#ade0d6"))[68.25 / 0.451], table.cell(fill: rgb("#ace0d6"))[*68.50* / 0.462],
    [unfrozen core + head], table.cell(fill: rgb("#c3e9e1"))[55.00 / 0.530], table.cell(fill: rgb("#b6e4db"))[62.50 / 0.515], table.cell(fill: rgb("#aee0d6"))[67.75 / 0.450], table.cell(fill: rgb("#ade0d6"))[68.25 / 0.459],
    table.hline(),
  ),
  caption: [Accuracy (%) / multiclass Brier score on held-out public datasets (n = 400). Lower Brier is better. One training run per setting. Bold: best in each column; darker shading means higher accuracy.],
) <tab:e9-test-hf>
