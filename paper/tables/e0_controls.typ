#figure(
  kind: table,
  table(
    columns: 5,
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Control*], [*task*], [*seeds*], [*k=1*], [*k=4*],
    table.hline(stroke: 0.5pt),
    [shuffled labels], [all], [1], [15.7], [15.2],
    [memorization], [all], [1], [21.9], [21.8],
    [frozen core], [all], [1], [63.6], [63.4],
    [planted k-hop (positive)], [khop2], [1], [100.0], [100.0],
    [planted, shuffled], [khop2], [1], [13.9], [10.0],
    [prelude-message restart], [khop2], [1], [48.4], [97.2],
    table.hline(),
  ),
  caption: [Control accuracy (%) in E0. The planted positive control reaches ceiling at both tested depths. Only the last row here shows a large gain from extra passes.],
) <tab:e0-controls>
