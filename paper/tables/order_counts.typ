#figure(
  kind: table,
  table(
    columns: 5,
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    [*Order seed*], [*Base, all*], [*Adapter, all*], [*Base, native*], [*Adapter, native*],
    table.hline(stroke: 0.5pt),
    [42], [789], [1059], [327], [315],
    [43], [814], [1094], [321], [325],
    [44], [822], [1100], [335], [324],
    table.hline(),
  ),
  caption: [Correct decisions in the paired H200 run. Each all-depth column is out of 1,600 and each native-depth column is out of 400. Native decisions are included in the all-depth counts.],
) <tab:order-counts>
