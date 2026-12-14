
const $=id=>document.getElementById(id)
const icon=n=>`<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[n]}</svg>`
const inlineIcon=n=>`<i data-i="${n}">${icon(n)}</i>`
const esc=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const num=x=>Math.round(x*100)
const colors=['#a5a2ff','#ff9d75','#5ce0be']
const marker=j=>`<span class="dot" style="--hue:${colors[j]}"></span>`
const field=$('message'),cue=$('cue'), label=$('label'), modal=$('modal')
document.querySelectorAll('[data-i]').forEach(el=>el.innerHTML=icon(el.dataset.i))
$('logo').innerHTML=Array.from({length:10},(_,i)=>`<ellipse cx="0" cy="0" rx="9" ry="20" stroke="currentColor" stroke-width="1.85" transform="rotate(${18*i})"/>`).join('')
const encoder=makeEncoder(vocabulary,Int8Array.from(atob(vectorData),c=>c.charCodeAt(0)),96)
const storeKey='notorganic.system-zero.cues.v1'
let persistent=true,db={keating:[],stich:[]}
try{
 const data=JSON.parse(localStorage.getItem(storeKey)||'{}')
 for(const id of Object.keys(db))if(Array.isArray(data?.[id]))db[id]=data[id].filter(r=>typeof r?.text==='string'&&r.text.length<=120&&[0,1,2].includes(r.label)&&encoder.tokenize(r.text).length).slice(-64)
 localStorage.setItem(storeKey,JSON.stringify(db))
}catch{persistent=false}
let id='keating', sc, model, frames=[], view=[], index=0
let timer=0, playback=null, lastChange=null, comparing=false, custom=false, focusIndex=-1, toastTimeout
const sample=()=>sc.cases[index]
const key=s=>encoder.tokenize(s).map(t=>t.w).join(' ')
const saved=()=>db[id].find(r=>key(r.text)===key(cue.value))
function toast(s){
 clearTimeout(toastTimeout)
 $('toast').textContent=s
 $('toast').hidden=false
 toastTimeout=setTimeout(()=>$('toast').hidden=true,2600)
}
function sync(){
 model.fit(db[id])
 $('count').textContent=db[id].length
 $('memory').setAttribute('aria-label',`Memory, ${db[id].length} saved cues for ${sc.product}`)
 if(persistent){
  try{localStorage.setItem(storeKey,JSON.stringify(db))}
  catch{persistent=false;toast('Storage unavailable. Cues will last for this session.')}
 }
 $('storage').textContent=persistent?'Cues saved locally':'Session memory only'
 $('undo').hidden=!lastChange
}
function setApp(next){
 stop()
 id=next
 sc=scenarios[id]
 model=buildModel(encoder,sc.seeds)
 lastChange=null
 for(const n of ['title','source','receiver','blurb'])$(n).textContent=sc[n]
 document.querySelectorAll('[data-app]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.app===id))
 $('sourceIcon').innerHTML=icon(id==='keating'?'messages-square':'mail')
 field.placeholder=sc.placeholder
 label.innerHTML=sc.tags.map((tag,i)=>`<option value="${i}">${tag}</option>`).join('')
 $('meters').innerHTML=sc.tags.map((tag,i)=>`<div class="meter" style="--hue:${colors[i]}"><span>${marker(i)}${tag}</span><b id="n${i}">0</b></div>`).join('')
 $('why').setAttribute('aria-expanded','false')
 $('details').hidden=true
 sync()
 load(0)
}
function load(n){
 stop()
 index=(n+sc.cases.length)%sc.cases.length
 comparing=false
 custom=false
 const s=sample()
 field.value=s.line
 field.scrollTop=0
 cue.value=s.cue
 label.value=String(saved()?.label??s.label)
 update()
}
function validate(){
 const n=encoder.tokenize(cue.value).length
 const example=saved()
 const same=example?.label===Number(label.value)
 const error=n>16?'Use a shorter cue of up to 16 words.':!example&&db[id].length>=64?'Memory is full. Remove a cue to make room.':''
 $('labeldot').style.setProperty('--hue',colors[Number(label.value)])
 $('teach').disabled=!n||!!timer||same||!!error
 $('teach').innerHTML=same?'Saved '+inlineIcon('check'):(example?'Update':(!custom?'Teach & test':'Teach cue'))+' '+inlineIcon('arrow-right')
 $('formError').textContent=error
 $('formError').hidden=!error
 $('hint').textContent=custom?'Select words in the message or enter a short phrase. Choose the signal it should strengthen.':sample().note
}
function mirror(){
 const s=field.value
 const p=cue.value.trim()
 const start=s.toLowerCase().indexOf(p.toLowerCase())
 let a=start,b=start+p.length
 if(comparing){
  const match=latest(view).local
  if(match){a=match.start;b=match.end}
 }
 $('mirror').innerHTML=a>=0&&p?esc(s.slice(0,a))+'<mark>'+esc(s.slice(a,b))+'</mark>'+esc(s.slice(b)):esc(s)
 $('mirror').scrollTop=field.scrollTop
}
function update(){
 frames=model.run(field.value)
 view=frames
 focusIndex=-1
 $('position').textContent=`${index+1} / ${sc.cases.length}`
 $('teachForm').hidden=comparing
 $('learnResult').hidden=!comparing
 $('clear').disabled=!field.value
 $('replay').disabled=!frames.length
 validate()
 render()
}
function render(){
 if(comparing)compare()
 $('baseline').hidden=!comparing
 const frame=latest(view)
 const [title,body]=sc.policy[frame.move]
 for(let j=0;j<3;j++)$('n'+j).textContent=num(frame.scores[j])
 if($('move').textContent!==title)$('move').textContent=title
 $('advice').textContent=body
 $('moveIcon').innerHTML=icon((id==='keating'?['ear','lightbulb','messages-square','activity']:['layers','zap','mail','activity'])[frame.move])
 const ev=frame.evidence
 const evidence=frame.scores[frame.top]>.1&&ev?
  `The strongest signal is <b>${sc.tags[frame.top]} (${num(frame.scores[frame.top])}/100)</b>. The span <b>“${esc(ev.text)}”</b> matched ${ev.local?'your cue':'the example'} “${esc(ev.anchor)}”. `:'There’s little evidence for a specific signal. '
 $('details').innerHTML=evidence+'The demo suggests a move when a signal reaches 32/100 and leads the next by more than 7 points. Scores measure activation, not probability.'
 mirror()
 plot()
}
// Monotone piecewise cubic interpolation through the actual per-word readings.
function curve(points){
 let p=`M${points[0][0]},${points[0][1]}`
 const step=points[1][0]-points[0][0]
 const slopes=points.map((a,i)=>i?(a[1]-points[i-1][1]):0)
 const tangent=points.map((a,i)=>{
   if(!i)return slopes[1]
   if(i===points.length-1)return slopes[i]
   const b=slopes[i],c=slopes[i+1]
   return b*c>0?2*b*c/(b+c):0
 })
 for(let i=1;i<points.length;i++){
   const [x,y]=points[i], [u,v]=points[i-1]
   p+=` C${u+step/3},${v+tangent[i-1]/3} ${x-step/3},${y-tangent[i]/3} ${x},${y}`
 }
 return p
}
function plot(){
 const el=$('plot'),svg=$('graph'),w=el.clientWidth,h=el.clientHeight
 if(!w||!h)return
 const left=32, right=w-8, bottom=h-10,top=10
 const count=Math.max(1,frames.length)
 const x=i=>left+(right-left)*i/count
 const y=n=>bottom-n*(bottom-top)
 let html='<defs>'+colors.map((col,i)=>`<linearGradient id="fill${i}" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0" stop-color="${col}" stop-opacity=".21"/><stop offset="1" stop-color="${col}" stop-opacity=".008"/></linearGradient>`).join('')+'</defs>'
 for(let j=0;j<=4;j++){
   const v=y(j/4)
   html+=`<path d="M${left},${v} H${right}" stroke="#fff" stroke-opacity=".14" stroke-dasharray="${j?'3 4':'none'}"/><text x="0" y="${v+4}" font-size="11.5" fill="#a4a7c3">${j*25}</text>`
 }
 for(let j=0;j<=8;j++){
   const u=left+(right-left)*j/8
   html+=`<path d="M${u},${top} V${bottom}" stroke="#fff" stroke-opacity=".047"/>`
 }
 const tip=$('hover')
 tip.hidden=true
 if(view.length){
  const active=focusIndex>=0?Math.min(focusIndex,view.length-1):view.length-1
  const X=x(active+1)
  if(comparing){
    const {before,row}=lastChange
    const prior=[[left,bottom],...before.slice(0,view.length).map((f,j)=>[x(j+1),y(f.scores[row.label])])]
    html+=`<path d="${curve(prior)}" fill="none" stroke="${colors[row.label]}" stroke-width="1.75" opacity=".78" stroke-dasharray="4 5"/>`
  }
  for(let i=2;i>=0;i--){
    const points=[[left,bottom],...view.map((f,j)=>[x(j+1),y(f.scores[i])])]
    const path=curve(points)
    html+=`<path d="${path} L${x(view.length)},${bottom} H${left} Z" fill="url(#fill${i})"/><path d="${path}" fill="none" stroke="${colors[i]}" stroke-width="2.65" stroke-linecap="round"/>`
  }
  html+=`<path d="M${X},${top-3} V${bottom+4}" stroke="#dddfff" stroke-opacity=".36" stroke-dasharray="3 4"/>`
  view[active].scores.forEach((n,i)=>{
    html+=`<circle cx="${X}" cy="${y(n)}" r="8" fill="${colors[i]}" opacity=".19"/><circle cx="${X}" cy="${y(n)}" r="4.4" stroke="#191b30" stroke-width="1.4" fill="${colors[i]}"/>`
  })
  if(focusIndex>=0){
    tip.hidden=false
    const word=field.value.slice(view[active-1]?.end||0,view[active].end).trim()
    tip.innerHTML=`${esc(word.slice(-22))}<div>${view[active].scores.map((s,i)=>`<span style="color:${colors[i]}">${num(s)}</span>`).join('')}</div>`
    tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,X>w*.54?X-12-tip.offsetWidth:X+12))+'px'
  }
 }else{
   html+=`<text x="${(left+right)/2}" y="${h*.43}" fill="#c2c6df" text-anchor="middle" font-size="13">Waiting for words…</text>`
 }
 svg.innerHTML=html
}
$('plot').onpointermove=event=>{
 if(timer||!view.length)return
 const rect=$('plot').getBoundingClientRect()
 const n=clamp(Math.round((event.clientX-rect.left-32)/(rect.width-40)*frames.length)-1,0,view.length-1)
 if(n!==focusIndex){focusIndex=n;plot()}
}
$('plot').onpointerleave=()=>{focusIndex=-1;plot()}
new ResizeObserver(plot).observe($('plot'))


function stop(restore=true){
 clearTimeout(timer)
 timer=0
 if(playback&&restore)field.value=playback.text
 playback=null
 $('replay').innerHTML=inlineIcon('play')+'Replay typing'
 $('tracking').textContent='On device'
 $('tracking').closest('.scope').classList.remove('playing')
 cue.disabled=label.disabled=false
}
function replay(){
 if(!frames.length)return
 if(timer){
  clearTimeout(timer)
  timer=0
  $('replay').innerHTML=inlineIcon('play')+'Resume'
  $('tracking').textContent='Paused'
  $('tracking').closest('.scope').classList.remove('playing')
  return
 }
 if(!playback)playback={text:field.value,i:0}
 focusIndex=-1
 $('replay').innerHTML=inlineIcon('pause')+'Pause'
 $('tracking').textContent='Replaying'
 $('tracking').closest('.scope').classList.add('playing')
 $('teach').disabled=cue.disabled=label.disabled=true
 function tick(){
  if(playback.i===frames.length){
   stop()
   update()
   return
  }
  playback.i++
  view=frames.slice(0,playback.i)
  const end=frames[playback.i-1].end
  const gap=playback.text.slice(end).match(/^[^\p{N}\p{L}]*/u)[0]
  field.value=playback.text.slice(0,end+gap.length)
  field.scrollTop=field.scrollHeight
  const delay=clamp(4800/frames.length,95,420)
  timer=setTimeout(tick,delay*(/[.!?,…]\s*$/.test(field.value)?1.5:1))
  render()
 }
 tick()
}
function chooseCue(){
 const t=encoder.tokenize(field.value)
 const selected=field.value.slice(field.selectionStart,field.selectionEnd).trim()
 const recent=field.value.slice(t.at(-8)?.start||0).split(/[.,;!?…\n]/).filter(p=>p.trim()).at(-1)?.trim()||''
 cue.value=(selected||recent).slice(0,120)
}
function typed(){
 stop(false)
 comparing=false
 custom=field.value!==sample().line
 if(custom)chooseCue()
 else{
  cue.value=sample().cue
  label.value=String(saved()?.label??sample().label)
 }
 update()
}
function toggleCustom(){
 custom=true
 comparing=false
 $('teachForm').hidden=false
 $('learnResult').hidden=true
 validate()
 mirror()
}
function teach(){
 if($('teach').disabled||playback)return
 const row={text:cue.value.trim(),label:Number(label.value)}
 const prompt=!custom&&key(row.text)===key(sample().cue)
 const contains=(' '+key(field.value)+' ').includes(' '+key(row.text)+' ')
 const test=prompt?sample().probe:(contains?field.value:row.text)
 const prior=db[id]
 const before=model.run(test)
 lastChange={prior,before,test,row,prompt,source:field.value,custom,index}
 db[id]=[...prior.filter(e=>key(e.text)!==key(row.text)),row]
 sync()
 field.value=test
 field.scrollTop=0
 comparing=true
 update()
}
function compare(){
 const {row,prompt}=lastChange
 const before=latest(lastChange.before.slice(0,view.length))
 const after=latest(view)
 $('baseline').textContent=sc.tags[row.label]+' before'
 $('baseline').style.setProperty('--hue',colors[row.label])
 $('learned').innerHTML=`Saved <b>“${esc(row.text)}”</b> as <b>${sc.tags[row.label]}</b>. ${prompt?'Both readings use the new test message above.':'Compare the same text before and after teaching.'}`
 for(const [name,f] of [['before',before],['after',after]]){
  $(name).innerHTML=`<div><small>${name==='before'?'Before':'After'} teaching</small><b>${sc.policy[f.move][0]}</b></div><strong>${sc.tags[row.label]} ${num(f.scores[row.label])}</strong>`
 }
}
function undo(){
 if(!lastChange)return
 stop()
 const old=lastChange
 db[id]=old.prior
 if(comparing){
  index=old.index
  custom=old.custom
  cue.value=old.row.text
  label.value=String(old.row.label)
  field.value=old.source
 }
 comparing=false
 lastChange=null
 sync()
 update()
 toast('Last lesson undone.')
}
function showDialog(title,content){
 stop()
 update()
 $('modalTitle').textContent=title
 $('modalBody').innerHTML=content
 if(!modal.open)modal.showModal()
 modal.scrollTop=0
}
function showMemory(){
 const tests=sc.cases.flatMap((c,i)=>{
  const row=db[id].find(r=>key(r.text)===key(c.cue))
  if(!row)return []
  const frame=latest(model.run(c.probe))
  return [{i,c,row,pass:frame.move===row.label,frame}]
 })
 const summary=tests.length?`<div class="retention">
    <h3>Recall on new messages · ${tests.filter(t=>t.pass).length} of ${tests.length}</h3>
    <p>Each preset is retested with all saved cues active. A match means the new message still triggers the move you taught.</p>
    ${tests.map(({i,c,row,pass,frame})=>`<button data-probe="${i}"><span>“${esc(c.probe)}”<small>${pass?'Match':'Review'} · ${sc.policy[frame.move][0]}${pass?'':' (expected '+sc.policy[row.label][0]+')'}</small></span>${inlineIcon('arrow-up-right')}</button>`).join('')}
  </div>`:''
 showDialog(`${sc.product} memory`,`
  <p>${persistent?'Saved in this browser.':'Temporary storage in this tab.'} Only cues you teach are stored. ${id==='keating'?'Stich':'Keating'} has separate memory.</p>
  ${summary}
  ${db[id].length?'<h3>Learned cues · '+db[id].length+'/64</h3>':'<h3>No learned cues yet</h3><p>Use the learning panel to teach your first phrase. You can review or remove it here.</p>'}
  ${db[id].map((r,i)=>`<div class="row">${marker(r.label)}<div><b>${esc(r.text)}</b><p>${sc.tags[r.label]}</p></div><button type="button" class="ghost" data-edit="${i}">Edit</button><button class="ghost" title="Forget cue" aria-label="Forget cue ${i+1}" data-forget="${i}">${inlineIcon('trash-2')}</button></div>`).reverse().join('')}`)
 $('modalBody').querySelectorAll('[data-probe]').forEach(b=>b.onclick=()=>{
  modal.close()
  load(Number(b.dataset.probe))
  field.value=sample().probe
  custom=true
  cue.value=latest(model.run(field.value)).local?.text||sample().cue
  update()
 })
 $('modalBody').querySelectorAll('[data-forget]').forEach(b=>b.onclick=()=>{
  const i=Number(b.dataset.forget)
  const removed=db[id][i]
  lastChange={prior:db[id]}
  db[id]=db[id].filter((_,j)=>i!==j)
  comparing=false
  sync()
  update()
  modal.close()
  toast('Removed “'+removed.text.slice(0,38)+'”. Undo is available.')
 })
 $('modalBody').querySelectorAll('[data-edit]').forEach(b=>b.onclick=()=>{
  const item=db[id][Number(b.dataset.edit)]
  modal.close()
  field.value=item.text
  cue.value=item.text
  label.value=String(item.label)
  comparing=false
  custom=true
  update()
  label.focus()
 })
}
function help(){
 showDialog('How it works',`
  <h3>1. See what changes</h3>
  <p>Replay typing or edit the message. Each point on the graph uses only the words seen so far. Hover over it to inspect one word at a time.</p>
  <h3>2. Watch the response</h3>
  <p>Three signals rise and fade independently. A simple rule turns them into a suggested ${id==='keating'?'tutor move':'inbox action'}. Nothing is sent or changed outside this demo.</p>
  <h3>3. Teach a cue</h3>
  <p>Use the highlighted phrase and its suggested meaning, or select your own words and choose a signal. Teaching updates a local example-based learner.</p>
  <h3>4. Test what carried over</h3>
  <p>Each preset has a different test message. Compare the same test before and after your lesson. Try another wording in the editor, then undo the lesson to see its effect.</p>
  <button class="primary" id="startDemo">Replay typing ${inlineIcon('play')}</button>`)
 $('startDemo').onclick=()=>{modal.close();if(!frames.length)load(index);replay()}
}
function details(){
 showDialog('Model details',`
 <h3>Text in, three signals out</h3>
 <p>The model uses 27,558 English token vectors derived offline from BGE-small-en-v1.5. Each token was encoded in isolation, projected to 96 dimensions and quantized to 8 bits. The browser combines these static vectors with word and word-pair overlap.</p>
 <h3>Local learning</h3>
 <p>As words arrive, short spans compete against ${sc.seeds.flat().length} example phrases. Recent evidence has more weight. Teaching adds a labeled vector to a local kernel regressor. Close matches strengthen that signal and reduce competing signals. The encoder stays frozen.</p>
 <h3>What the scores mean</h3>
 <p>0–100 is signal strength. Values are independent, uncalibrated and can misread negation, slang or sarcasm. A demo rule requires a leading score of at least 32 with a margin above 7. No LLM or live account is connected.</p>
 <h3>Data stays here</h3>
 <p>These are synthetic examples. No API calls, tracking or model downloads. ${persistent?'Only the cues and labels you choose are saved in browser storage. Remove them in Memory.':'Browser storage is unavailable, so corrections last only for this session.'}</p>
 <details><summary>Credits and licenses</summary><pre>${esc($('licenses').textContent)}</pre></details>`)
}
document.querySelectorAll('[data-app]').forEach(b=>b.onclick=()=>{if(b.dataset.app!==id)setApp(b.dataset.app)})
field.addEventListener('input',typed)
field.addEventListener('scroll',()=>$('mirror').scrollTop=field.scrollTop)
field.addEventListener('select',()=>{
 if(playback||field.selectionStart===field.selectionEnd||document.activeElement!==field)return
 chooseCue()
 toggleCustom()
})
$('prev').onclick=()=>load(index-1)
$('next').onclick=()=>load(index+1)
$('replay').onclick=replay
$('clear').onclick=()=>{field.value='';typed();field.focus()}
$('teach').onclick=teach
$('undo').onclick=undo
$('another').onclick=()=>{if(lastChange?.prompt)load(index+1);else{$('clear').click()}}
cue.addEventListener('input',toggleCustom)
cue.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.isComposing)teach()})
label.onchange=validate
$('guide').onclick=help
$('memory').onclick=showMemory
$('about').onclick=details
$('close').onclick=()=>modal.close()
modal.onclick=e=>{if(e.target===modal){const r=modal.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)modal.close()}}
$('why').onclick=()=>{
 $('details').hidden=!$('details').hidden
 $('why').setAttribute('aria-expanded',String(!$('details').hidden))
}
setApp('keating')
