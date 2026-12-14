#import "report.typ": *
#let results = json("controls.json")
#let graphs = results.graphs
#let arms = (([Base],"base"),([Dialogue · Halo],"elastic"),([Decision],"decision"))
#let f(x) = str(calc.round(x,digits:1))
#let row(name, key, depth) = {
  let g = graphs.at(key).scores.at(str(depth))
  let e = results.timing.at(key).games.at(str(depth))
  ([#if depth==1 [*#name*]], [#depth], [#f(e.median)], [#e.correct_on_time], [#f(g.median)], [#f(g.p95)], [#g.right], [*#g.both*])
}
#figure(kind: table,
  table(
    columns: (1.7fr, .6fr, 1fr, 1.2fr, 1fr, .85fr, .8fr, 1.2fr),
    align: (left,right,right,right,right,right,right,right),
    inset: (x: 5pt, y: 3.8pt), stroke: none,
    table.hline(),
    table.header([],[],table.cell(colspan: 2, align: center, fill: c-surface)[*Ordinary inference*],table.cell(colspan: 4, align: center, fill: c-teal-bg)[*CUDA Graphs*],
      [*Model*],[*Passes*],[*P50*],[*In time ✓*],[*P50*],[*P95*],[*Right*],[*In time ✓*]),
    ..arms.map(((name,key)) => (
      table.hline(stroke: 0.6pt + c-rule),
      ..range(1,5).map(k => row(name,key,k)).flatten()
    )).flatten(),
    table.hline(),
  ),
  caption: [*The 12 Hz deadline revisited.* Each row uses the same 16 E7 prompts five times, for 80 requests per implementation. “In time ✓” counts only correct decisions returned within 83⅓ ms. P50 and P95 are milliseconds per request. The repeated calls measure timing variability on 16 distinct prompts.],
) <tab:clock>
