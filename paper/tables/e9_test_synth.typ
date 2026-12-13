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
    [bare Inkling letters], table.cell(fill: rgb("#def3ef"))[39.05 / 0.673], table.cell(fill: rgb("#daf1ec"))[41.75 / 0.704], table.cell(fill: rgb("#c2e8e0"))[55.99 / 0.537], table.cell(fill: rgb("#dcf2ee"))[40.45 / 0.643],
    [bare + temperature], table.cell(fill: rgb("#def3ef"))[39.05 / 0.625], table.cell(fill: rgb("#daf1ec"))[41.75 / 0.624], table.cell(fill: rgb("#c2e8e0"))[55.99 / 0.537], table.cell(fill: rgb("#dcf2ee"))[40.45 / 0.635],
    [CLM head, one per k], table.cell(fill: rgb("#d2eee8"))[46.39 / 0.608], table.cell(fill: rgb("#c7eae3"))[52.97 / 0.534], table.cell(fill: rgb("#b8e4db"))[61.70 / 0.469], table.cell(fill: rgb("#cfede7"))[47.90 / 0.602],
    [CLM head, elastic], table.cell(fill: rgb("#d3eee9"))[45.95 / 0.613], table.cell(fill: rgb("#cbebe5"))[50.49 / 0.562], table.cell(fill: rgb("#bae5dd"))[60.41 / 0.490], table.cell(fill: rgb("#d2eee9"))[46.17 / 0.611],
    [E2 chat LoRA, letters], table.cell(fill: rgb("#d8f0eb"))[42.93 / 0.630], table.cell(fill: rgb("#cfede7"))[48.33 / 0.575], table.cell(fill: rgb("#c3e9e1"))[54.91 / 0.541], table.cell(fill: rgb("#d1eee8"))[46.71 / 0.630],
    [E2 chat LoRA + elastic head], table.cell(fill: rgb("#cbebe5"))[50.59 / 0.564], table.cell(fill: rgb("#c1e8e0"))[56.42 / 0.507], table.cell(fill: rgb("#b7e4db"))[62.46 / 0.460], table.cell(fill: rgb("#bfe7df"))[57.61 / 0.495],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA, letters*], table.cell(fill: rgb("#bde6de"))[58.90 / 0.455], table.cell(fill: rgb("#aadfd5"))[69.69 / 0.367], table.cell(fill: rgb("#a4ddd1"))[73.57 / 0.337], table.cell(fill: rgb("#a6ded2"))[72.28 / 0.345],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA + head*], table.cell(fill: rgb("#bce6de"))[59.01 / 0.456], table.cell(fill: rgb("#abdfd5"))[69.47 / 0.369], table.cell(fill: rgb("#a4ddd1"))[73.35 / 0.338], table.cell(fill: rgb("#a6ded2"))[72.17 / 0.346],
    [unfrozen core, letters], table.cell(fill: rgb("#b6e3da"))[*63.00* / 0.431], table.cell(fill: rgb("#a5ddd2"))[72.60 / 0.345], table.cell(fill: rgb("#a0dbcf"))[*75.73* / 0.320], table.cell(fill: rgb("#a3dcd1"))[74.11 / 0.335],
    [unfrozen core + head], table.cell(fill: rgb("#b6e4da"))[62.89 / 0.432], table.cell(fill: rgb("#a4ddd2"))[*73.03* / 0.345], table.cell(fill: rgb("#a1dcd0"))[75.30 / 0.319], table.cell(fill: rgb("#a2dcd1"))[*74.33* / 0.333],
    table.hline(),
  ),
  caption: [Accuracy (%) / multiclass Brier score on held-out synthetic sources (n = 927). Lower Brier is better. One training run per setting. Bold: best in each column; darker shading means higher accuracy.],
) <tab:e9-test-synth>
