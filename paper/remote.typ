#import "report.typ": *
#let d = json("serving.json")
#let f(x) = str(calc.round(x, digits: 1))
#let labels = (base: [Base], elastic: [Halo], decision: [Decision])
#let requests(source, keys, label, game: false) = {
  let row(arm,k) = {
    let p = source.at(arm).at(k)
    let name = if k=="2-3" [2 or 3] else [#k]
    ([#labels.at(arm)], name, [#f(p.server.median)], [#f(p.ping.median)], [#f(p.overhead.median)], [*#f(p.at("return").median)*],[#f(p.at("return").p95)], [#p.right], [#if game [*#p.both*] else [#f(p.at("return").mean)]])
  }
  table(
    columns: (1.21fr,.89fr,.92fr,.82fr,.96fr,.94fr,.85fr,.75fr,1.07fr),
    align:(left,right,right,right,right,right,right,right,right),
    inset: (x: 3.6pt, y: 3.8pt), stroke: none,
    table.hline(),
    table.header([*#label*], [*Passes*],[*Server*],[*Ping*],[*Extra*],[*Caller*],[*P95*],[*Right*],if game [*In time ✓*] else [*Mean*]),
    ..keys.map(((arm,depths))=>(
      table.hline(stroke: 0.55pt+c-rule),
      ..depths.map(k=>row(arm,k)).flatten()
    )).flatten(),
    table.hline(),
  )
}
#let k = ("1","2","3","4")
#let code = ("2","3","2-3")
#figure(kind: table,
  stack(dir: ttb, spacing: 10pt,
    requests(d.code,(("elastic",code),("decision",code)),[Code]),
    requests(d.bench,(("base",k),("elastic",k),("decision",k)),[Game],game:true),
  ),
  caption:[*Timing a remote decision.* Top, 400 code calls per policy. Bottom, 48 calls per policy on 16 game prompts. All times in ms. Server, ping, extra and caller are medians. Extra is the median paired difference between caller and server. Medians need not add. P95 and mean refer to the caller. “In time ✓” counts correct replies that reached the caller within 83⅓ ms.],
) <tab:remote>
