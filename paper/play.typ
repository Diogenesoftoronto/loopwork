#import "report.typ": *
#let data = json("serving.json")
#let models = (([Base],"base"),([Halo],"elastic"),([Decision],"decision"))
#let d = data.doom
#let q = data.quake
#let f(x) = str(calc.round(x, digits: 1))
#let cells(m) = ([#f(m.ready.median)], [#m.successes])
#let row(arm,k) = {
  (..cells(d.colocated.at(arm).at(k)),..cells(d.remote.at(arm).at(k)),..(if arm in q.colocated {cells(q.colocated.at(arm).at(k))} else {([—],[—])}),..cells(q.remote.at(arm).at(k)))
}
#let sub = ([*ms*],[*Hits*])
#let group(name,n) = table.cell(colspan:n,align:center,fill:c-teal-bg)[*#name*]
#figure(kind: table,
  table(
    columns: (1.52fr,.83fr,1fr,.74fr,1fr,.74fr,1fr,.74fr,1fr,.74fr),
    align:(left,right,right,right,right,right,right,right,right,right),
    inset: (x: 4pt,y: 4.2pt),stroke:none,
    table.hline(),
    table.header([],[],group([DOOM · E1M1],4),group([Quake III · Q3DM1],4),
       [],[],..((group([Same host],2),group([Remote],2))*2),
       [*Model*],[*Passes*],..(sub*4)),
    ..models.map(((name,arm))=>(
      table.hline(stroke: 0.6pt+c-rule),
      ..range(1,5).map(k=>(if k==1 [*#name*] else [],[#k],..row(arm,str(k)))).flatten()
    )).flatten(),
    table.hline(),
  ),
  caption:[*Live navigation.* Each “Hits” column counts successful trips in nine trials, three per direction. Times are median milliseconds to choose a move from the observation, including the call and return, pooled over each cell’s requests. The clock stops before sending input to the game. Dashes mark an interrupted run.],
) <tab:play>
