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
    [bare Inkling letters], table.cell(fill: rgb("#fdfefe"))[21.43 / 0.940], table.cell(fill: rgb("#eaf7f5"))[32.14 / 0.825], table.cell(fill: rgb("#83d0c1"))[92.86 / 0.138], table.cell(fill: rgb("#e7f6f3"))[33.93 / 0.706],
    [bare + temperature], table.cell(fill: rgb("#fdfefe"))[21.43 / 0.749], table.cell(fill: rgb("#eaf7f5"))[32.14 / 0.713], table.cell(fill: rgb("#83d0c1"))[92.86 / 0.138], table.cell(fill: rgb("#e7f6f3"))[33.93 / 0.705],
    [CLM head, one per k], table.cell(fill: rgb("#ade0d6"))[67.86 / 0.384], table.cell(fill: rgb("#9bdacd"))[78.57 / 0.272], table.cell(fill: rgb("#89d3c4"))[89.29 / 0.183], table.cell(fill: rgb("#a1dcd0"))[75.00 / 0.387],
    [CLM head, elastic], table.cell(fill: rgb("#ade0d6"))[67.86 / 0.419], table.cell(fill: rgb("#9edbcf"))[76.79 / 0.336], table.cell(fill: rgb("#83d0c1"))[92.86 / 0.126], table.cell(fill: rgb("#ade0d6"))[67.86 / 0.390],
    [E2 chat LoRA, letters], table.cell(fill: rgb("#b6e4db"))[62.50 / 0.502], table.cell(fill: rgb("#95d7ca"))[82.14 / 0.247], table.cell(fill: rgb("#80cfbf"))[94.64 / 0.088], table.cell(fill: rgb("#89d3c4"))[89.29 / 0.175],
    [E2 chat LoRA + elastic head], table.cell(fill: rgb("#9bdacd"))[78.57 / 0.255], table.cell(fill: rgb("#89d3c4"))[89.29 / 0.127], table.cell(fill: rgb("#83d0c1"))[92.86 / 0.085], table.cell(fill: rgb("#83d0c1"))[92.86 / 0.119],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA, letters*], table.cell(fill: rgb("#95d7ca"))[*82.14* / 0.287], table.cell(fill: rgb("#89d3c4"))[89.29 / 0.113], table.cell(fill: rgb("#7fcfbf"))[*96.43* / 0.078], table.cell(fill: rgb("#83d0c1"))[92.86 / 0.075],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA + head*], table.cell(fill: rgb("#95d7ca"))[*82.14* / 0.287], table.cell(fill: rgb("#86d2c2"))[*91.07* / 0.112], table.cell(fill: rgb("#7fcfbf"))[*96.43* / 0.077], table.cell(fill: rgb("#80cfbf"))[*94.64* / 0.073],
    [unfrozen core, letters], table.cell(fill: rgb("#9bdacd"))[78.57 / 0.278], table.cell(fill: rgb("#89d3c4"))[89.29 / 0.136], table.cell(fill: rgb("#80cfbf"))[94.64 / 0.094], table.cell(fill: rgb("#80cfbf"))[*94.64* / 0.098],
    [unfrozen core + head], table.cell(fill: rgb("#9bdacd"))[78.57 / 0.277], table.cell(fill: rgb("#89d3c4"))[89.29 / 0.135], table.cell(fill: rgb("#80cfbf"))[94.64 / 0.093], table.cell(fill: rgb("#80cfbf"))[*94.64* / 0.098],
    table.hline(),
  ),
  caption: [Accuracy (%) / multiclass Brier score on E6/E7/E8 decision suites (n = 56). Lower Brier is better. One training run per setting. Bold: best in each column; darker shading means higher accuracy.],
) <tab:e9-bench>
