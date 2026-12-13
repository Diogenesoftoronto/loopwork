#figure(
  kind: table,
  table(
    columns: 5,
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Sampler*], [*budget 1*], [*budget 2*], [*budget 3*], [*budget 4*],
    table.hline(stroke: 0.5pt),
    [uniform\_mh], [14: 0.892], [31: 0.830], [75: 0.692], [179: 0.453],
    [surprise\_poe\_mh], [13: 0.380], [28: 0.136], [64: 0.038], [151: 0.027],
    [entropy\_gated\_smc], [4: 0.090], [4: 0.062], [4: 0.047], [4: 0.040],
    table.hline(),
  ),
  caption: [E3 cells give sequential layer calls and total variation (lower is better). Columns use 2, 6, 16 and 40 MH proposals or 4, 8, 16 and 32 SMC particles. Parallel particles add work at equal sequential depth.],
) <tab:e3-pareto>
