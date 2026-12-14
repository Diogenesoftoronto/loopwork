#import "report.typ": *
#let data = json("serving.json")
#let ms(x) = [#str(calc.round(x, digits:1))]
#let timing(game, label, arm) = {
  let r = arm.elastic.at("2")
  ([#game],[#label], ms(r.server.median), ms(r.overhead.median), strong(ms(r.ready.median)), ms(r.ready.p95), ms(r.input_ms.median), [#(r.queries - r.late) / #r.queries], [#r.expired])
}
#figure(kind:table, table(
  columns:(1.3fr,1.05fr,.94fr,.84fr,.88fr,.82fr,.87fr,1.46fr,1.01fr),
  align:(left,left,right,right,right,right,right,right,right),
  stroke:none, inset:(x:3pt, y:4pt),
  table.hline(),
  table.header([*Game*],[*Link*],[*Model*],[*Extra*],[*Ready*],[*P95*],[*Input*],[*In budget*],[*Expired*]),
  table.hline(stroke:.5pt+c-rule),
  ..timing([DOOM],[Local],data.doom.colocated),
  ..timing([],[Remote],data.doom.remote),
  table.hline(stroke:.5pt+c-rule),
  ..timing([Quake III],[Local],data.quake.colocated),
  ..timing([],[Remote],data.quake.remote),
  table.hline(),
), caption:[*From a decision to a keypress.* Two-pass Halo, milliseconds. Model, extra call overhead and time until the choice was ready are medians. P95 is the 95th percentile of ready time. Input runs from the preceding observation timestamp to the first scheduled DOOM tick or Quake console acknowledgement, median over accepted commands only. Expired calls still count toward the response budget.]) <tab:input>
