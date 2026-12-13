// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Task*], [*n*], [*bare*], [*frozen+head*], [*E2+head*], [*LoRA+head*], [*unfrozen+head*],
    table.hline(stroke: 0.5pt),
    [real.alpha], [42], [40], [62], [69], [*100*], [*100*],
    [real.calls], [45], [89], [73], [93], [96], [*98*],
    [real.clone], [51], [49], [53], [57], [*59*], [57],
    [real.docstring], [38], [*100*], [*100*], [*100*], [*100*], [*100*],
    [real.find], [33], [79], [73], [82], [94], [*97*],
    [real.locate], [7], [43], [57], [57], [71], [*86*],
    [real.masked], [106], [73], [72], [68], [96], [*97*],
    table.hline(),
  ),
  caption: [Accuracy (%) at three passes by task on the supplementary sample. Bold: best in each row.],
) <tab:e9-local-task>
