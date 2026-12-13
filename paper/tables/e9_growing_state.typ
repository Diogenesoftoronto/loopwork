// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Observations*], [*n*], [*posterior*], [*bare*], [*frozen+head*], [*LoRA+head*], [*unfrozen+head*],
    table.hline(stroke: 0.5pt),
    [1-2], [24], [38 / 0.72], [25 / 0.92], [21 / 0.88], [33 / 0.81], [*50* / 0.71],
    [4-8], [23], [70 / 0.40], [26 / 0.88], [26 / 0.82], [*61* / 0.56], [52 / 0.56],
    [12-32], [15], [87 / 0.16], [0 / 1.03], [20 / 0.90], [*80* / 0.42], [73 / 0.39],
    table.hline(),
  ),
  caption: [Sequential Bayesian diagnosis questions on held-out synthetic sources, asked after 1-32 observations, at k=3. Cells give accuracy (%) / Brier score. The Bayesian posterior is optimal in expectation. One seed per arm. Bold: best in each row.],
) <tab:e9-growing-state>
