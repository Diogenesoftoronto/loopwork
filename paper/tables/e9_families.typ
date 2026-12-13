// styled: bold = best, shading = accuracy, green/red = better/worse
#figure(
  kind: table,
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Family*], [*n*], [*bare*], [*frozen+head*], [*E2+head*], [*LoRA+head*], [*unfrozen+head*],
    table.hline(stroke: 0.5pt),
    [code], [186], [62 / 0.50], [66 / 0.43], [66 / 0.43], [76 / 0.29], [*80* / 0.27],
    [forecast], [76], [41 / 0.73], [37 / 0.69], [*49* / 0.62], [41 / 0.59], [46 / 0.58],
    [hay], [120], [68 / 0.38], [85 / 0.22], [92 / 0.17], [*99* / 0.02], [*99* / 0.02],
    [logic], [97], [59 / 0.47], [63 / 0.42], [67 / 0.40], [*71* / 0.37], [70 / 0.36],
    [math], [97], [48 / 0.65], [64 / 0.49], [59 / 0.55], [65 / 0.48], [*73* / 0.38],
    [ptree], [87], [31 / 0.81], [33 / 0.75], [41 / 0.72], [*64* / 0.52], [61 / 0.50],
    [struct], [86], [62 / 0.43], [66 / 0.42], [67 / 0.42], [*81* / 0.26], [*81* / 0.26],
    [tabular], [102], [46 / 0.61], [53 / 0.58], [40 / 0.59], [63 / 0.48], [*69* / 0.46],
    [text], [76], [79 / 0.32], [74 / 0.36], [70 / 0.36], [*88* / 0.18], [84 / 0.20],
    table.hline(),
  ),
  caption: [Accuracy (%) / Brier score by family on held-out synthetic questions at k=3. Tabular, forecast and diagnosis (ptree) questions have noisy answers by construction, so their accuracy ceiling is well below 100% and Brier is the meaningful column. Bold: best in each row.],
) <tab:e9-families>
