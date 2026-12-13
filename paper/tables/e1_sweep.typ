// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Task*], [*k=1*], [*k=2*], [*k=3*], [*k=4*], [*k=6*], [*k=8*],
    table.hline(stroke: 0.5pt),
    [add\_2d], table.cell(fill: rgb("#fbfdfd"))[3.5], table.cell(fill: rgb("#eaf7f4"))[16.5], table.cell(fill: rgb("#7fcfbf"))[*100.0*], table.cell(fill: rgb("#80cfc0"))[99.0], table.cell(fill: rgb("#7fcfbf"))[*100.0*], table.cell(fill: rgb("#80cfbf"))[99.5],
    [add\_3d], table.cell(fill: rgb("#ffffff"))[0.0], table.cell(fill: rgb("#fbfefd"))[3.0], table.cell(fill: rgb("#7fcfbf"))[*100.0*], table.cell(fill: rgb("#88d2c3"))[93.0], table.cell(fill: rgb("#7fcfbf"))[*100.0*], table.cell(fill: rgb("#83d0c1"))[97.0],
    [arc\_challenge], table.cell(fill: rgb("#cdece6"))[39.0], table.cell(fill: rgb("#bbe5dd"))[53.5], table.cell(fill: rgb("#b0e1d7"))[*62.0*], table.cell(fill: rgb("#bfe7df"))[50.0], table.cell(fill: rgb("#b0e1d8"))[61.5], table.cell(fill: rgb("#bbe5dd"))[53.5],
    [arc\_easy], table.cell(fill: rgb("#a5ddd2"))[70.5], table.cell(fill: rgb("#9cdace"))[77.0], table.cell(fill: rgb("#96d8cb"))[*82.0*], table.cell(fill: rgb("#99d9cc"))[80.0], table.cell(fill: rgb("#97d8cb"))[81.5], table.cell(fill: rgb("#96d8cb"))[*82.0*],
    [hellaswag], table.cell(fill: rgb("#c7eae3"))[43.5], table.cell(fill: rgb("#bbe6dd"))[53.0], table.cell(fill: rgb("#ace0d5"))[*65.0*], table.cell(fill: rgb("#bde6de"))[51.5], table.cell(fill: rgb("#ace0d6"))[64.5], table.cell(fill: rgb("#bbe6dd"))[53.0],
    [lambada], table.cell(fill: rgb("#d3eee9"))[34.5], table.cell(fill: rgb("#c4e9e2"))[46.0], table.cell(fill: rgb("#afe1d7"))[*62.5*], table.cell(fill: rgb("#d0ede7"))[37.0], table.cell(fill: rgb("#b3e3d9"))[59.0], table.cell(fill: rgb("#bfe7df"))[50.0],
    [mmlu], table.cell(fill: rgb("#cfede7"))[37.5], table.cell(fill: rgb("#b0e1d8"))[61.5], table.cell(fill: rgb("#9fdbcf"))[*75.0*], table.cell(fill: rgb("#a3dcd1"))[72.0], table.cell(fill: rgb("#a7ded3"))[69.0], table.cell(fill: rgb("#afe1d7"))[62.5],
    [mul\_2dx1d], table.cell(fill: rgb("#8bd4c5"))[90.5], table.cell(fill: rgb("#88d2c3"))[93.0], table.cell(fill: rgb("#7fcfbf"))[*100.0*], table.cell(fill: rgb("#7fcfbf"))[*100.0*], table.cell(fill: rgb("#7fcfbf"))[*100.0*], table.cell(fill: rgb("#7fcfbf"))[*100.0*],
    table.hline(),
  ),
  caption: [E1 Inkling-2-Mini (frozen, native k=3) accuracy / exact-match (%) vs. test-time pass count. One H200, no training. Bold: best in each row; darker shading means higher accuracy.],
) <tab:e1-sweep>
