#figure(
  kind: table,
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Backbone*], [*lr*], [*val. log loss*], [*best step*], [*halvings*], [*synth. k=3*],
    table.hline(stroke: 0.5pt),
    [decision LoRA], [0.0001], [0.808], [180 / 240], [1], [70.2 / 0.381],
    [decision LoRA], [0.0003], [0.759], [240 / 240], [0], [73.4 / 0.338],
    [decision LoRA], [0.001], [0.793], [240 / 240], [0], [70.3 / 0.357],
    [unfrozen core attn], [1e-05], [0.765], [180 / 240], [1], [72.1 / 0.338],
    [unfrozen core attn], [3e-05], [0.746], [240 / 240], [0], [75.3 / 0.319],
    [unfrozen core attn], [0.0001], [0.835], [220 / 240], [1], [67.3 / 0.392],
    table.hline(),
  ),
  caption: [E9 learning-rate sweep for the trained backbones (3 epochs, k sampled from 1 to 4 per micro-batch, head trained jointly). Validation log loss is the mean of k=1 and k=4 on 160 validation questions. The run with the lowest is used in the other E9 tables. The last column is accuracy (%) / Brier of the head on held-out synthetic sources.],
) <tab:e9-lr-sweep>
