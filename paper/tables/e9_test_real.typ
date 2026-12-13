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
    [bare Inkling letters], table.cell(fill: rgb("#f0faf8"))[28.50 / 0.758], table.cell(fill: rgb("#d0ede7"))[47.75 / 0.657], table.cell(fill: rgb("#90d5c7"))[85.25 / 0.234], table.cell(fill: rgb("#dcf2ed"))[40.75 / 0.690],
    [bare + temperature], table.cell(fill: rgb("#f0faf8"))[28.50 / 0.725], table.cell(fill: rgb("#d0ede7"))[47.75 / 0.696], table.cell(fill: rgb("#90d5c7"))[85.25 / 0.234], table.cell(fill: rgb("#dcf2ed"))[40.75 / 0.690],
    [CLM head, one per k], table.cell(fill: rgb("#d2eee8"))[46.50 / 0.651], table.cell(fill: rgb("#ade0d6"))[68.00 / 0.414], table.cell(fill: rgb("#90d6c8"))[84.75 / 0.213], table.cell(fill: rgb("#d0eee8"))[47.25 / 0.648],
    [CLM head, elastic], table.cell(fill: rgb("#d2eee9"))[46.25 / 0.676], table.cell(fill: rgb("#b4e3da"))[63.75 / 0.515], table.cell(fill: rgb("#93d6c9"))[83.50 / 0.244], table.cell(fill: rgb("#d6f0eb"))[44.00 / 0.677],
    [E2 chat LoRA, letters], table.cell(fill: rgb("#c8eae3"))[52.50 / 0.594], table.cell(fill: rgb("#a6ded2"))[72.25 / 0.382], table.cell(fill: rgb("#94d7c9"))[82.75 / 0.227], table.cell(fill: rgb("#a5ddd2"))[73.00 / 0.361],
    [E2 chat LoRA + elastic head], table.cell(fill: rgb("#bce6de"))[59.25 / 0.519], table.cell(fill: rgb("#9fdbcf"))[76.50 / 0.328], table.cell(fill: rgb("#90d6c8"))[84.75 / 0.216], table.cell(fill: rgb("#9bdacd"))[78.50 / 0.299],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA, letters*], table.cell(fill: rgb("#9cdace"))[77.75 / 0.308], table.cell(fill: rgb("#89d3c4"))[*89.25* / 0.162], table.cell(fill: rgb("#85d1c2"))[*91.25* / 0.142], table.cell(fill: rgb("#88d2c3"))[89.75 / 0.150],
    table.cell(fill: rgb("#e6f4f1"))[*decision LoRA + head*], table.cell(fill: rgb("#9cdace"))[*78.00* / 0.307], table.cell(fill: rgb("#89d3c4"))[*89.25* / 0.161], table.cell(fill: rgb("#86d2c2"))[91.00 / 0.142], table.cell(fill: rgb("#88d2c3"))[89.75 / 0.149],
    [unfrozen core, letters], table.cell(fill: rgb("#a0dbd0"))[75.50 / 0.343], table.cell(fill: rgb("#8fd5c7"))[85.75 / 0.208], table.cell(fill: rgb("#88d2c3"))[90.00 / 0.158], table.cell(fill: rgb("#87d2c3"))[*90.50* / 0.159],
    [unfrozen core + head], table.cell(fill: rgb("#a1dcd0"))[75.25 / 0.340], table.cell(fill: rgb("#8ed5c7"))[86.00 / 0.206], table.cell(fill: rgb("#88d2c3"))[90.00 / 0.156], table.cell(fill: rgb("#87d2c3"))[*90.50* / 0.157],
    table.hline(),
  ),
  caption: [Accuracy (%) / multiclass Brier score on held-out real repositories (n = 400). Lower Brier is better. One training run per setting. Bold: best in each column; darker shading means higher accuracy.],
) <tab:e9-test-real>
