#import "report.typ": *
#let results = json("levels.json").local
#let run(key,label) = {
  let record=results.at(key)
  (label,..range(18).map(i=>{
    let action=record.picks.at(i,default:none)
    let door=(4,14,16,18).contains(i+1)
    let fill=if action==none {c-surface} else if action=="stop" {c-ink} else if (action=="use")!=door {c-verm-bg} else if door {c-teal-bg} else {white}
    table.cell(fill:fill,align:center+horizon)[#ui(if action==none [ ] else if action=="use" [U] else if action=="stop" [S] else [·],size:9.5pt,color:if action=="stop"{white}else if fill==c-verm-bg {c-verm} else {c-teal})]
  }),[ #str(calc.round(record.total_s, digits:1)) s ])
}
#figure(kind:table,table(
  columns:(5.1fr,..((1fr,)*18),3fr),
  align:(left,..((center,)*18),right),stroke:none,inset:(x:1pt,y:3pt),
  table.hline(),
  table.header([*Prompt*],..range(1,19).map(i=>table.cell(fill:if (4,14,16,18).contains(i){c-ink}else{c-surface})[#ui([#i],size:8pt,color:if (4,14,16,18).contains(i){white}else{c-muted})]),[*CPU*]),
  ..run("action-42",[Action · 42]),..run("action-43",[Action · 43]),..run("action-44",[Action · 44]),
  table.hline(stroke:0.5pt+c-rule),
  ..run("label-42",[Label · 42]),..run("label-43",[Label · 43]),..run("label-44",[Label · 44]),
  table.hline(),
),caption:[*Every landmark choice.* Dark headers mark doors 4, 14 and 16 and switch 18. U means use, a dot means continue, S means stop, and blanks were never reached. Orange marks an extra interaction. Each row shuffles the choices with a different seed. CPU is the sum of model call times, excluding load.]) <tab:landmarks>
