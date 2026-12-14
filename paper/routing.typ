#import "report.typ": *
#let timing = json("controls.json").timing
#let route-table(t, policies, label) = {
  let f(x) = str(calc.round(x, digits: 1))
  let row(label, m) = {
    let net = m.at("vs_three", default: none)
    let breaks = m.at("exits", default: none)
    let x = if breaks == none { c-muted } else { c-teal }
    let duration = box(width: 118pt)[
      #box(width: 79pt)[#box(height: 5pt, width: (m.mean / 400)*100%, fill: x)]
      #h(1fr)#f(m.mean)
    ]
    ([#label], [#m.correct], [#if breaks != none {breaks} else [–]], duration, [#f(m.p95)],
      [#if net == none [–] else [#net.gains / #net.losses]])
  }
  table(
    columns: (1.8fr, 0.8fr, 1.05fr, auto, 0.9fr, 1.5fr),
    align: (left,right,right,right,right,right),
    inset: (x: 5pt, y: 4pt), stroke: none,
    table.hline(),
    table.header([*#label*], [*Right*], [*Exits*], [*Mean time (ms)*], [*P95*], [*Fixed / lost*]),
    table.hline(stroke: 0.5pt),
    ..policies.map(((name,key)) => row(name, t.at(key))).flatten(),
    table.hline(),
  )
}

#let fixed = (([One pass],"1"),([Two passes],"2"),([Three passes],"3"),([Four passes],"4"))
#let policies = fixed + (([*One or three*],"1-3"),([*Two or three*],"2-3"))
#figure(kind: table,
  stack(dir: ttb, spacing: 9pt,
    route-table(timing.base.code, fixed, [Base Inkling]),
    route-table(timing.elastic.code, policies, [Dialogue · Halo]),
    route-table(timing.decision.code, policies, [Decision]),
  ),
  caption: [*A clock on each decision.* Correct out of 400 public-code questions in one shuffled order. Times in milliseconds include tokenization and the stopping decision. P95 is the 95th percentile. Exits counts requests that stopped at the first read. Fixed / lost counts errors corrected and new errors relative to always taking three passes with the same weights. Bars share a common scale.],
) <tab:time>
