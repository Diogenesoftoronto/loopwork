#figure(
  kind: table,
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Depth*], [*fixed-k3 control*], [*elastic (1 GPU)*], [*elastic - control*], [*all-pass + expert LoRA (4 GPU)*], [*4 GPU - control*],
    table.hline(stroke: 0.5pt),
    [k=1], [1.469], [0.986], [-0.482], [0.999], [-0.469],
    [k=2], [1.227], [0.915], [-0.312], [0.914], [-0.313],
    [k=3 (native)], [0.829], [0.898], [+0.070], [0.892], [+0.064],
    [k=4], [1.145], [0.922], [-0.223], [0.925], [-0.220],
    table.hline(),
  ),
  caption: [E2 held-out SFT loss (nats/token, UltraChat held-out split, ~200 conversations) of Inkling-2-Mini LoRA adapters evaluated at every loop depth; lower is better. All arms see the same 4,800 training sequences (1 GPU: 300 steps x 16; 4 GPU: 75 steps x 64). The 1-GPU arms adapt attention only; the 4-GPU arm (EP4) also adapts the routed experts and router and supervises all four depths on every micro-batch. One seed per arm.],
) <tab:e2-depth>
