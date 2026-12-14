#import "report.typ": c-teal, c-teal-bg
#let calls = json("deadlines.json").calls
#let providers = (
  ("baseten-joey-2b", "Joey-2B"),
  ("baseten-elephant-9b", "Elephant-9B"),
  ("baseten-mammoth-27b", "Mammoth-27B"),
  ("baseten-bison-31b", "Bison-31B"),
  ("baseten-groundhog-26b", "Groundhog-26B"),
  ("baseten-cot-120b", "GPT-OSS-120B"),
  ("subq-snap", "SubQ Snap"),
)
#let scores = providers.map(((id, name)) => {
  let right = calls.at(id).filter(r => r.correct)
  (right.len(),) + (12, 10, 8).map(hz => right.filter(r => r.latency_ms * hz <= 1000).len())
})
#let best = range(4).map(i => calc.max(..scores.map(row => row.at(i))))
#let fastest = calc.min(..calls.at("subq-snap").map(r => r.latency_ms))

*Which moves arrive in time?* We rescored the recorded calls against the arena’s 12 Hz clock. SubQ Snap got all 16 moves right, but even its fastest reply took #fastest ms. Elephant-9B got 12 right and returned nine of those within a tick. At 8 Hz all 16 of Snap’s answers count.

#figure(
  kind: table,
  table(
    columns: (1.45fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    stroke: none,
    table.hline(),
    table.header([*Hosted endpoint*], [*No deadline*], [*12 Hz*], [*10 Hz*], [*8 Hz*]),
    table.hline(stroke: 0.5pt),
    ..scores.enumerate().map(((i, row)) => (
      [#providers.at(i).at(1)],
    ) + row.enumerate().map(((j, n)) => if n == best.at(j) {
      table.cell(fill: c-teal-bg)[#text(fill: c-teal, weight: "bold")[#n]]
    } else { [#n] })).flatten(),
    table.hline(),
  ),
  caption: [Correct replies out of 16 fixed game scenarios (E7). At 12, 10 and 8 Hz the respective deadlines are 83⅓, 100 and 125 ms. We logged one HTTP round trip per endpoint and scenario, including network time. This retrospective test measures neither live play nor Inkling latency.],
) <tab:deadlines>
