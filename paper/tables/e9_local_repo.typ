// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Repository*], [*n*], [*bare*], [*frozen+head*], [*E2+head*], [*LoRA+head*], [*unfrozen+head*],
    table.hline(stroke: 0.5pt),
    [axon], [48], [62], [67], [62], [*85*], [83],
    [interleave-app], [70], [77], [79], [84], [94], [*96*],
    [keating], [70], [50], [57], [60], [*83*], [*83*],
    [loopwork], [67], [78], [75], [79], [94], [*96*],
    [twyne], [67], [82], [76], [85], [94], [*97*],
    table.hline(),
  ),
  caption: [Accuracy (%) at three passes by repository on the supplementary sample. Bold: best in each row.],
) <tab:e9-local-repo>
