// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 5,
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Backbone*], [*k=1*], [*k=2*], [*k=3 (native)*], [*k=4*],
    table.hline(stroke: 0.5pt),
    [frozen], [2.848], [2.530], [*1.956*], [2.393],
    [E2 chat LoRA], [*2.247*], [*2.094*], [1.994], [*2.037*],
    [decision LoRA], [2.802], [2.496], [1.978], [2.212],
    [decision LoRA (before training)], [2.848], [2.530], [*1.956*], [2.393],
    [unfrozen core attn], [2.771], [2.492], [2.006], [2.172],
    [unfrozen core attn (before training)], [2.848], [2.530], [*1.956*], [2.393],
    table.hline(),
  ),
  caption: [WikiText-103 test negative log-likelihood (nats/token, 24 x 1,024 tokens) of each backbone at loop depth k. Lower is better. Bold: best in each column.],
) <tab:e9-wikitext>
