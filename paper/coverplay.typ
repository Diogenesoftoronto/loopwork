#import "report.typ": *
#let live = json("serving.json")
#let cell(m) = [#str(calc.round(m.ready.median,digits:1)) ms]
#let count(m) = strong([#m.successes / #m.n])
#let run(arm,k) = {
  let d = live.doom.colocated.at(arm).at(str(k))
  let q = live.quake.colocated.at(arm).at(str(k))
  (if arm=="base" [Base Inkling] else [Dialogue · Halo], [#k], cell(d), count(d), cell(q),count(q))
}
#block(breakable:false)[
  #ui([Can the player reach the target in eight seconds?],size:14pt, weight:700)
  #v(2pt)
  The player keeps moving while the model decides. We give it the distance and direction to a target and four movement keys. We time each decision and count successful trips.
  #table(
    columns:(1.5fr,.7fr,1fr,1fr,1.1fr,1fr), inset:(x:5pt,y:4pt),align:(left,center,right,right,right,right),
    stroke:1pt + white,fill:(x,y)=>if y==0 {c-ink} else if y==3 {c-teal-bg} else {c-surface},
    table.header(..([Model],[Passes],[DOOM],[Trips],[Quake III],[Trips]).map(h=>text(fill:white,weight:700,h))),
    ..run("base",3),..run("base",2),..run("elastic",2),..run("elastic",3)
  )
  #set par(leading:0.32em)
  #ui([Median time to choose a move with game and model on the same H200 host. Each map has one starting pose, three nearby targets and three sequences of shuffled menus. A trip succeeds when the player enters the target circle.],size:9.4pt,color:c-muted,weight:400)
]
