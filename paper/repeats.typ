#import "report.typ": *
#let summary = json("controls.json")
#let d = summary.matched.dialogue
#let dec(x, digits: 2) = {
  let base = int(calc.pow(10,digits))
  let v = int(calc.round(base*x))
  str(calc.quo(v,base)) + "." + str(base+calc.rem(v,base)).slice(1)
}
#let arms = (([Fixed at three],"fixed"),([Sampled],"sampled"),([Sampled + teacher],"elastic"))
#let rows = arms.map(((name,key)) => {
  let metrics=d.at(key)
  (name, ..metrics.runs.map(r => [#dec(r.mean)]), [*#dec(metrics.mean)*])
}).flatten()
#figure(kind: table, table(
  columns: (2fr, 1fr, 1fr, 1fr, 1fr), align: (left,right,right,right,right),
  stroke: none, inset: (x: 6pt,y: 4pt),
  table.hline(),
  table.header([*Dialogue training*],[*Seed 42*],[*Seed 43*],[*Seed 44*],[*Mean*]),
  table.hline(stroke: 0.5pt),
  ..rows,
  table.hline(),
),caption:[*Training variation.* Each adapter answered the same 400 questions in order 42 at one, two and three passes. Each cell before the mean gives percent correct across those 1,200 decisions. The Halo checkpoint is at bottom left.]) <tab:repeats>
#figure(kind:table,table(
  columns:(2fr, 1fr, 1fr, 1fr, 1fr, 1fr),align:(left,right,right,right,right,right),stroke:none,inset:(x:5pt,y:4pt),
  table.hline(),
  table.header([*Dialogue training*],[*1 pass*],[*2 passes*],[*3 passes*],[*NLL*],[*Minutes*]),
  table.hline(stroke:0.5pt),
  ..arms.map(((name,key))=>{
    let train=summary.training.dialogue.at(key)
    (name,..d.at(key).pct.map(v=>[#dec(v)]),[#dec(train.validation_nats.at(2),digits:3)],[#dec(train.minutes,digits:1)])
  }).flatten(),
  table.hline(),
),caption:[*What changed at each depth?* The first three columns report code accuracy (%) across three training seeds. The last two give held-out dialogue loss at three passes (nats per response token) and trainer time including evaluation on one H200.]) <tab:per-depth>
