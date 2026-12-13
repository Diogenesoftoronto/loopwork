// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 8,
    align: (left, right, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Depth*], [*Base*], [*Trained*], [*Corrected*], [*New errors*], [*Δ (pp)*], [*95% interval*], [*Repos up*],
    table.hline(stroke: 0.5pt),
    [k=1], [114], [312], [218], [20], [#text(fill: rgb("#047857"), weight: "bold")[+49.50]], [[+44.9, +53.5]], [8/8],
    [k=2], [191], [357], [177], [11], [#text(fill: rgb("#047857"), weight: "bold")[+41.50]], [[+34.5, +47.2]], [8/8],
    [k=3], [341], [364], [38], [15], [#text(fill: rgb("#047857"), weight: "bold")[+5.75]], [[+1.8, +9.5]], [6/8],
    [k=4], [163], [359], [208], [12], [#text(fill: rgb("#047857"), weight: "bold")[+49.00]], [[+46.6, +51.2]], [8/8],
    table.hline(),
  ),
  caption: [E9 original order, 400 public-code questions. Base and trained give correct counts for bare Inkling and decision LoRA with head. Corrected and new errors count changes relative to base. Intervals resample repositories. Green improves, red worsens.],
) <tab:e9-paired>
