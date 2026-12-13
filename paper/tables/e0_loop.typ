#figure(
  kind: table,
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Training regime*], [*seeds*], [*k=1*], [*k=2*], [*k=3*], [*k=4*], [*k=8*],
    table.hline(stroke: 0.5pt),
    [fixed k=1 (param-matched)], [3], [69.3 ± 7.8], [51.4 ± 5.8], [45.4 ± 6.1], [43.5 ± 6.5], [41.4 ± 6.0],
    [fixed k=3], [3], [34.5 ± 1.0], [62.0 ± 14.8], [74.2 ± 13.8], [67.3 ± 15.2], [50.6 ± 4.7],
    [elastic uniform k∈[1,4]], [3], [70.7 ± 6.5], [71.6 ± 6.0], [72.0 ± 5.8], [71.7 ± 5.8], [69.9 ± 6.4],
    [elastic weighted k∈[1,4]], [3], [75.9 ± 6.0], [77.7 ± 6.4], [78.4 ± 6.6], [78.8 ± 6.8], [77.7 ± 7.2],
    [elastic + deep supervision], [3], [84.9 ± 2.3], [85.3 ± 1.9], [85.2 ± 2.0], [85.2 ± 2.0], [83.3 ± 3.8],
    table.hline(),
  ),
  caption: [Mean accuracy of the small looped transformer (E0) (%) over five synthetic tasks at test-time pass count k (mean ± s.d. over seeds). k=8 is beyond the training range.],
) <tab:e0-loop>
