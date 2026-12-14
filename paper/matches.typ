#import "report.typ": *
#let scores = json("levels.json").deathmatch
#let row(k,label) = {
  let a = scores.q3dm1.at("loopwork-" + k)
  let b = scores.q3dm17.at("loopwork-" + k)
  let ms(x) = [#calc.round(x.median_ms, digits: 1) ms]
  (label,[*#a.score*], [#a.calls], ms(a), [*#b.score*], [#b.calls], ms(b))
}
#figure(kind:table,table(
  columns:(1.6fr,1fr,0.95fr,1.4fr,1fr,0.95fr,1.4fr),
  align:(left,right,right,right,right,right,right),
  inset:(x:5pt,y:3.6pt),stroke:none,
  fill:(x,y)=>if y>1 and x in (1,4){c-teal-bg} else {none},
  table.hline(),
  table.header([],table.cell(colspan:3,align:center,fill:c-ink)[#ui([Arena Gate],color:white)],table.cell(colspan:3,align:center,fill:c-teal)[#ui([The Longest Yard],color:white)],
  [*Depth*],[*Score*],[*Calls*],[*Median*],[*Score*],[*Calls*],[*Median*]),
  table.hline(stroke:0.5pt+c-rule),
  ..row("auto",[Auto]),..row("k1",[One]),..row("k3",[Three]),..row("k4",[Four]),
  table.hline(),
),caption:[*Server scores and time per decision.* One match per map. Players shared a local GPU. The medians measure the model call, excluding game input and rendering. Auto can try successive depths, which costs more than a single four-pass call. On The Longest Yard it used four passes on 449 of 457 calls.]) <tab:match>
