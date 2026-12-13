// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 5,
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Size*], [*looped k=1*], [*looped k=4*], [*shallow (param-matched)*], [*deep (compute-matched)*],
    table.hline(stroke: 0.5pt),
    [xs], [41.7 ± 2.1], [41.3 ± 2.3], [*48.4* ± 10.2], [45.7 ± 1.7],
    [sm], [52.6 ± 4.5], [53.4 ± 5.8], [*73.3* ± 4.2], [65.9 ± 9.4],
    [md], [70.5 ± 7.2], [*71.9* ± 6.3], [63.6 ± 12.3], [50.6 ± 10.5],
    [lg], [55.7 ± 13.0], [*57.1* ± 12.9], [—], [—],
    table.hline(),
  ),
  caption: [Mean accuracy (%) across sizes in E0. The shallow baseline matches parameters. The deep model matches k=4 layer calls with unshared weights. Bold: best in each row.],
) <tab:e0-scale>
