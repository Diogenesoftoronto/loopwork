// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Arm*], [*seeds*], [*k=1*], [*k=3*], [*k=4*], [*k=8*],
    table.hline(stroke: 0.5pt),
    [pretrain fixed k=3], [3], table.cell(fill: rgb("#eff9f7"))[37.6 ± 4.9], table.cell(fill: rgb("#9ddace"))[75.8 ± 3.0], table.cell(fill: rgb("#aadfd4"))[69.9 ± 7.1], table.cell(fill: rgb("#c6eae3"))[56.6 ± 5.7],
    [pretrain + GRPO fixed k=3], [3], table.cell(fill: rgb("#eff9f7"))[37.6 ± 3.8], table.cell(fill: rgb("#94d7ca"))[80.0 ± 6.1], table.cell(fill: rgb("#a4ddd2"))[72.6 ± 6.2], table.cell(fill: rgb("#c6eae3"))[56.6 ± 5.7],
    [GRPO cold-start looped], [3], table.cell(fill: rgb("#9bd9cd"))[*77.1* ± 5.9], table.cell(fill: rgb("#95d7ca"))[79.7 ± 5.4], table.cell(fill: rgb("#97d8cb"))[78.8 ± 5.1], table.cell(fill: rgb("#c0e7df"))[59.7 ± 7.8],
    [elastic distill only], [3], table.cell(fill: rgb("#a0dbd0"))[74.4 ± 3.8], table.cell(fill: rgb("#98d8cb"))[78.4 ± 3.6], table.cell(fill: rgb("#97d8cb"))[78.6 ± 3.8], table.cell(fill: rgb("#99d9cc"))[*77.7* ± 3.4],
    [elastic → GRPO (concert)], [3], table.cell(fill: rgb("#9bd9cd"))[76.9 ± 4.1], table.cell(fill: rgb("#93d6c9"))[*80.8* ± 3.8], table.cell(fill: rgb("#93d7c9"))[*80.5* ± 3.8], table.cell(fill: rgb("#9ad9cc"))[77.4 ± 1.3],
    [random-reward GRPO (control)], [1], table.cell(fill: rgb("#b3e3d9"))[65.4], table.cell(fill: rgb("#abe0d5"))[69.2], table.cell(fill: rgb("#abe0d5"))[69.2], table.cell(fill: rgb("#b0e1d7"))[67.2],
    table.hline(),
  ),
  caption: [Post-training accuracy (%) on the small model at each test depth in E5 (mean ± s.d.). Bold: best in each column; darker shading means higher accuracy.],
) <tab:e5-rl>
