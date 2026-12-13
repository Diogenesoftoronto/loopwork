// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Task*], [*n*], [*Base*], [*Chat*], [*Decision*], [*Decision + head*], [*Core + head*],
    table.hline(stroke: 0.5pt),
    [alpha], [31], [27], [26], [30], [30], [*31*],
    [calls], [39], [38], [38], [*39*], [*39*], [*39*],
    [clone], [40], [23], [16], [27], [27], [*29*],
    [docstring], [88], [87], [86], [*88*], [*88*], [*88*],
    [find], [58], [54], [57], [*58*], [*58*], [56],
    [locate], [73], [53], [52], [*54*], [53], [47],
    [masked], [71], [59], [56], [69], [69], [*70*],
    table.hline(),
  ),
  caption: [Correct answers by public-code task at k=3, original order. Base, chat LoRA and decision LoRA use the same letter scorer. Bold: best in each row.],
) <tab:e9-tasks>
