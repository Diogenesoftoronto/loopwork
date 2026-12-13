// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Depth*], [*Fixed*], [*Elastic*], [*Δ vs fixed*], [*EP4*], [*Δ vs fixed*],
    table.hline(stroke: 0.5pt),
    [k=1], [1.469], [*0.986*], [#text(fill: rgb("#047857"), weight: "bold")[-0.482]], [0.999], [#text(fill: rgb("#047857"), weight: "bold")[-0.469]],
    [k=2], [1.227], [0.915], [#text(fill: rgb("#047857"), weight: "bold")[-0.312]], [*0.914*], [#text(fill: rgb("#047857"), weight: "bold")[-0.313]],
    [k=3 (native)], [*0.829*], [0.898], [#text(fill: rgb("#b91c1c"), weight: "bold")[+0.070]], [0.892], [#text(fill: rgb("#b91c1c"), weight: "bold")[+0.064]],
    [k=4], [1.145], [*0.922*], [#text(fill: rgb("#047857"), weight: "bold")[-0.223]], [0.925], [#text(fill: rgb("#047857"), weight: "bold")[-0.220]],
    table.hline(),
  ),
  caption: [Held-out UltraChat loss in nats per token (lower is better). All three adapters trained on 4,800 sequences. The fixed and elastic runs each used one H200. EP4 used four H100s. Differences use unrounded loss. Bold: best in each row; green improves, red worsens.],
) <tab:e2-depth>
