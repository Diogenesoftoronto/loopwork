#import "report.typ": *
#let data = json("serving.json")
#let rows(title,g) = {
  let row(name, a) = (
    [#name],
    ..range(1,5).map(i=>{
      let k = a.at(str(i))
      ([#str(calc.round(k.ready.median,digits:1))],[*#k.successes*])
    }).flatten(),
  )
  (
    table.hline(stroke: .55pt+c-rule),
    ..row([#title · fixed],g.dialogue.fixed),
    ..(if "sampled" in g.dialogue {row([#title · sampled],g.dialogue.sampled)} else {()}),
    ..row([#title · Halo],g.colocated.elastic),
  )
}
#let pair(label) = table.cell(colspan:2,align:center)[*#label*]
#figure(kind:table, table(
  columns:(2.2fr,1fr,.75fr,1fr,.75fr,1fr,.75fr,1fr,.75fr),
  align:(left,right,right,right,right,right,right,right,right),
  stroke:none,inset:(x:4pt,y:4pt),
  table.hline(),
  table.header([],pair([1 pass]), pair([2 passes]), pair([3 passes]), pair([4 passes]),
    [*Dialogue training*], ..(([*ms*],[*Hits*])*4)),
  ..rows([DOOM],data.doom), ..rows([Quake III],data.quake),
  table.hline(),
), caption:[*Do other dialogue adapters also get there?* Each pair gives median response time in milliseconds and successful trips out of nine. Same host, training seed 42. The Halo row repeats the trials in @tab:play. We added controls after seeing the first DOOM runs. The sampled-only Quake run was interrupted.]) <tab:game-ctrl>
