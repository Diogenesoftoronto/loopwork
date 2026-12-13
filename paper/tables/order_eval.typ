// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Depth*], [*Base (%)*], [*Halo LoRA (%)*], [*Δ (pp)*], [*95% interval*], [*Repos up*],
    table.hline(stroke: 0.5pt),
    [k=1], [30.58], [50.58], [#text(fill: rgb("#047857"), weight: "bold")[+20.00]], [[+15.0, +25.6]], [8/8],
    [k=2], [46.08], [68.58], [#text(fill: rgb("#047857"), weight: "bold")[+22.50]], [[+18.3, +27.0]], [8/8],
    [k=3], [81.92], [80.33], [#text(fill: rgb("#b91c1c"), weight: "bold")[-1.58]], [[-3.2, +0.1]], [2/8],
    [k=4], [43.50], [71.58], [#text(fill: rgb("#047857"), weight: "bold")[+28.08]], [[+25.9, +30.3]], [8/8],
    table.cell(fill: rgb("#e6f4f1"))[*Mean*], table.cell(fill: rgb("#e6f4f1"))[50.52], table.cell(fill: rgb("#e6f4f1"))[67.77], table.cell(fill: rgb("#e6f4f1"))[#text(fill: rgb("#047857"), weight: "bold")[+17.25]], table.cell(fill: rgb("#e6f4f1"))[[+15.1, +19.4]], table.cell(fill: rgb("#e6f4f1"))[8/8],
    table.hline(),
  ),
  caption: [Paired letter accuracy on 400 public-code questions averaged over three answer orders. The last row weights the four depths equally. Intervals resample eight repositories, keeping all orders and depths together. Green improves, red worsens.],
) <tab:order-eval>
