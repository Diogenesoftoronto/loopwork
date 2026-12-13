// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Training regime*], [*seeds*], [*k=1*], [*k=2*], [*k=3*], [*k=4*], [*k=8*],
    table.hline(stroke: 0.5pt),
    [fixed k=1 (param-matched)], [3], table.cell(fill: rgb("#abe0d5"))[69.3 ± 7.8], table.cell(fill: rgb("#d1eee8"))[51.4 ± 5.8], table.cell(fill: rgb("#def3ef"))[45.4 ± 6.1], table.cell(fill: rgb("#e2f4f1"))[43.5 ± 6.5], table.cell(fill: rgb("#e7f6f3"))[41.4 ± 6.0],
    [fixed k=3], [3], table.cell(fill: rgb("#f5fbfa"))[34.5 ± 1.0], table.cell(fill: rgb("#bbe5dd"))[62.0 ± 14.8], table.cell(fill: rgb("#a1dcd0"))[74.2 ± 13.8], table.cell(fill: rgb("#afe1d7"))[67.3 ± 15.2], table.cell(fill: rgb("#d3efe9"))[50.6 ± 4.7],
    [elastic uniform k∈[1,4]], [3], table.cell(fill: rgb("#a8ded4"))[70.7 ± 6.5], table.cell(fill: rgb("#a6ded3"))[71.6 ± 6.0], table.cell(fill: rgb("#a5ddd2"))[72.0 ± 5.8], table.cell(fill: rgb("#a6ded3"))[71.7 ± 5.8], table.cell(fill: rgb("#aadfd4"))[69.9 ± 6.4],
    [elastic weighted k∈[1,4]], [3], table.cell(fill: rgb("#9ddace"))[75.9 ± 6.0], table.cell(fill: rgb("#99d9cc"))[77.7 ± 6.4], table.cell(fill: rgb("#98d8cb"))[78.4 ± 6.6], table.cell(fill: rgb("#97d8cb"))[78.8 ± 6.8], table.cell(fill: rgb("#99d9cc"))[77.7 ± 7.2],
    table.cell(fill: rgb("#e6f4f1"))[*elastic + deep supervision*], table.cell(fill: rgb("#e6f4f1"))[3], table.cell(fill: rgb("#8ad3c4"))[*84.9* ± 2.3], table.cell(fill: rgb("#89d3c4"))[*85.3* ± 1.9], table.cell(fill: rgb("#89d3c4"))[*85.2* ± 2.0], table.cell(fill: rgb("#89d3c4"))[*85.2* ± 2.0], table.cell(fill: rgb("#8dd4c6"))[*83.3* ± 3.8],
    table.hline(),
  ),
  caption: [Mean accuracy of the small looped transformer (E0) (%) over five synthetic tasks at test-time pass count k (mean ± s.d. over seeds). k=8 is beyond the training range. Bold: best in each column; darker shading means higher accuracy.],
) <tab:e0-loop>
