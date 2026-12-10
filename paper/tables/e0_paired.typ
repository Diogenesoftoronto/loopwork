#figure(
  kind: table,
  table(
    columns: 4,
    align: (left, right, right, right),
    stroke: none,
    table.hline(),
    [*Task*], [*Δacc k4-k1 (pp)*], [*seeds CI above 0*], [*seeds CI below 0*],
    table.hline(stroke: 0.5pt),
    [all], [1.0 ± 0.8], [1/3], [0/3],
    [assoc], [0.9 ± 0.5], [0/3], [0/3],
    [khop2], [1.3 ± 2.3], [1/3], [0/3],
    [modadd], [-0.3 ± 0.6], [0/3], [0/3],
    [parity], [-0.3 ± 1.1], [0/3], [0/3],
    [pattern], [3.3 ± 2.9], [2/3], [0/3],
    table.hline(),
  ),
  caption: [Paired per-item bootstrap differences between k=4 and k=1 for the elastic-uniform model.],
) <tab:e0-paired>
