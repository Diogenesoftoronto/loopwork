#figure(
  kind: table,
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Arm*], [*seeds*], [*k=1*], [*k=3*], [*k=4*], [*k=8*],
    table.hline(stroke: 0.5pt),
    [pretrain fixed k=3], [3], [37.6 ± 4.9], [75.8 ± 3.0], [69.9 ± 7.1], [56.6 ± 5.7],
    [+ GRPO fixed k=3], [3], [37.6 ± 3.8], [80.0 ± 6.1], [72.6 ± 6.2], [56.6 ± 5.7],
    [GRPO cold-start looped], [3], [77.1 ± 5.9], [79.7 ± 5.4], [78.8 ± 5.1], [59.7 ± 7.8],
    [elastic distill only], [3], [74.4 ± 3.8], [78.4 ± 3.6], [78.6 ± 3.8], [77.7 ± 3.4],
    [elastic → GRPO (concert)], [3], [76.9 ± 4.1], [80.8 ± 3.8], [80.5 ± 3.8], [77.4 ± 1.3],
    [random-reward GRPO (control)], [1], [65.4], [69.2], [69.2], [67.2],
    table.hline(),
  ),
  caption: [E5 post-training arms on the toy looped model: mean accuracy (%) at test-time k (mean ± s.d.).],
) <tab:e5-rl>
