#figure(
  kind: table,
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Depth*], [*Base (%)*], [*Halo LoRA (%)*], [*Δ (pp)*], [*95% interval*], [*Repos up*],
    table.hline(stroke: 0.5pt),
    [k=1], [30.58], [50.58], [+20.00], [[+15.0, +25.6]], [8/8],
    [k=2], [46.08], [68.58], [+22.50], [[+18.3, +27.0]], [8/8],
    [k=3], [81.92], [80.33], [-1.58], [[-3.2, +0.1]], [2/8],
    [k=4], [43.50], [71.58], [+28.08], [[+25.9, +30.3]], [8/8],
    [Mean], [50.52], [67.77], [+17.25], [[+15.1, +19.4]], [8/8],
    table.hline(),
  ),
  caption: [Paired letter accuracy on 400 public-code questions averaged over three answer orders. The last row weights the four depths equally. Intervals resample eight repositories, keeping all orders and depths together.],
) <tab:order-eval>
