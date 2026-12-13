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
    [bare Inkling letters], table.cell(fill: rgb("#edf8f6"))[30.7 / 0.752], table.cell(fill: rgb("#e3f4f1"))[36.6 / 0.729], table.cell(fill: rgb("#a9dfd4"))[70.2 / 0.376], table.cell(fill: rgb("#ddf2ee"))[39.8 / 0.694],
    [frozen + elastic head], table.cell(fill: rgb("#e6f6f3"))[34.5 / 0.715], table.cell(fill: rgb("#d1eee8"))[47.2 / 0.625], table.cell(fill: rgb("#a8ded4"))[70.8 / 0.391], table.cell(fill: rgb("#dbf2ed"))[41.0 / 0.675],
    [E2 chat LoRA, letters], table.cell(fill: rgb("#d9f1ec"))[42.2 / 0.663], table.cell(fill: rgb("#c2e8e1"))[55.6 / 0.529], table.cell(fill: rgb("#a3ddd1"))[73.9 / 0.345], table.cell(fill: rgb("#c2e8e1"))[55.6 / 0.531],
    [E2 chat LoRA + head], table.cell(fill: rgb("#caebe5"))[50.9 / 0.620], table.cell(fill: rgb("#b7e4db"))[62.4 / 0.471], table.cell(fill: rgb("#a1dcd0"))[74.8 / 0.335], table.cell(fill: rgb("#b1e2d8"))[65.5 / 0.451],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA, letters*], table.cell(fill: rgb("#ace0d5"))[68.9 / 0.403], table.cell(fill: rgb("#8ed5c7"))[86.0 / 0.180], table.cell(fill: rgb("#87d2c3"))[90.1 / 0.125], table.cell(fill: rgb("#87d2c3"))[90.4 / 0.130],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA + head*], table.cell(fill: rgb("#aadfd5"))[69.6 / 0.401], table.cell(fill: rgb("#8ed5c6"))[*86.3* / 0.179], table.cell(fill: rgb("#87d2c3"))[90.4 / 0.124], table.cell(fill: rgb("#86d2c3"))[90.7 / 0.129],
    [unfrozen core, letters], table.cell(fill: rgb("#a8ded4"))[70.8 / 0.389], table.cell(fill: rgb("#90d6c8"))[84.8 / 0.178], table.cell(fill: rgb("#84d1c1"))[*92.2* / 0.102], table.cell(fill: rgb("#85d1c2"))[*91.6* / 0.115],
    [unfrozen core + head], table.cell(fill: rgb("#a7ded3"))[*71.4* / 0.385], table.cell(fill: rgb("#90d5c7"))[85.1 / 0.176], table.cell(fill: rgb("#85d1c2"))[91.3 / 0.101], table.cell(fill: rgb("#85d1c2"))[*91.6* / 0.113],
    table.hline(),
  ),
  caption: [Accuracy (%) / Brier score on 322 questions from 5 of the author's Python projects. These questions were reserved for evaluation. Bold: best in each column; darker shading means higher accuracy.],
) <tab:e9-local>
