#figure(
  kind: table,
  table(
    columns: 5,
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Sampler*], [*ms / query*], [*seq. forwards*], [*seq. layer calls*], [*mean base log p*],
    table.hline(stroke: 0.5pt),
    [vanilla\_mh\_n4], [14099], [213], [2133], [-219.9],
    [smc\_k8\_full\_k3], [2275], [32], [320], [-220.7],
    [smc\_k8\_spec\_k1\_to\_k3], [1496], [36], [232], [-220.7],
    table.hline(),
  ),
  caption: [E3 on a tiny, randomly initialized model (H100, 32 tokens, three trials of the same prompt). Times are means after warm-up.],
) <tab:e3-gpu>
