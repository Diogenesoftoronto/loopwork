
const $=id=>document.getElementById(id)
const E=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const each=(s,fn)=>document.querySelectorAll(s).forEach(fn)
const active=(sel,k,val)=>each(sel,b=>{const on=b.dataset[k]===String(val);b.classList.toggle('active',on);b.setAttribute('aria-pressed',on)})
const ts=n=>`${Math.floor(n/60)}:${String(Math.floor(n)%60).padStart(2,'0')}`
const ms=x=>x>=1?x.toFixed(2)+' s':+(x*1000).toFixed(x<.001?2:x<.01?1:0)+' ms'
$('mark').innerHTML=Array.from({length:12},(_,i)=>`<ellipse rx="9" ry="20" stroke="currentColor" stroke-width="1.65" transform="rotate(${i*15})"/>`).join('')
$('info').onclick=()=>$('dialog').showModal()
$('close').onclick=()=>$('dialog').close()
let page='find',track='mix',anim=0,tutorEnd=0
const movie=$('movie'),other=[$('voice'),$('back')],S=D.speech.rows,F=D.fusion
function muteOthers(){for(const a of other)a.pause()}
function pause(){movie.pause();muteOthers();tutorEnd=0;$('playTurn').textContent='▶ Hear this turn'}
function showPage(p){
 pause();stopPhysics()
 page=p
 each('main>section',s=>s.hidden=s.id!==p)
 active('nav button','page',p)
 if(p==='motion')draw()
 if(p==='find'){setTrack(track);jump(currentTop)}
}
each('[data-page]',b=>b.onclick=()=>{
 const view=b.dataset.page
 showPage(view)
 if(location.protocol!=='file:')history.replaceState(null,'','#view-'+view)
})
function synced(){
 if(page!=='find'||track==='mix')return
 const a=$(track)
 if(Math.abs(a.currentTime-movie.currentTime)>.12)a.currentTime=movie.currentTime
 a.playbackRate=movie.playbackRate
 if(!movie.paused&&a.paused)a.play().catch(()=>{})
}
function setTrack(name){
 muteOthers();track=name
 movie.muted=name!=='mix'
 active('[data-track]','track',name)
 synced()
}
each('[data-track]',b=>b.onclick=()=>setTrack(b.dataset.track))
movie.onpause=()=>{muteOthers();if(page==='tutor')$('playTurn').textContent='▶ Hear this turn'}
let previewStart=null
movie.onplay=()=>{
 if(page==='find'&&previewStart!==null&&Math.abs(movie.currentTime-previewStart-1.5)<.15){
  movie.currentTime=previewStart+.025
 }
 previewStart=null
 synced()
}
movie.onseeked=synced
movie.onwaiting=muteOthers
movie.onplaying=synced
let currentTop=7,selected=-1
function jump(i,play=false){
 currentTop=i
 previewStart=(!play&&movie.paused)?S[i].start:null
 movie.currentTime=S[i].start+(previewStart===null ? .025 : 1.5)
 windowLabel(i)
 if(play)movie.play().catch(()=>{})
}
function windowLabel(i){
 if(i===selected)return
 selected=i
 const r=S[i]
 $('timelabel').textContent=ts(r.start)+' – '+ts(r.end)+' · Whisper'
 $('voiced').textContent=Math.round(r.speech*100)+'% speech activity'
 $('words').textContent=r.text
 each('#bars button',(b,j)=>b.classList.toggle('on',i===j))
}
function listenTime(){
 if(page==='tutor'){
  if(tutorEnd&&movie.currentTime>=tutorEnd)pause()
  return
 }
 if(page!=='find')return
 windowLabel(Math.min(S.length-1,Math.floor(movie.currentTime/3)))
 synced()
}
movie.ontimeupdate=listenTime
movie.addEventListener('play',()=>{function guard(){if(movie.paused)return;if(page==='tutor')listenTime();requestAnimationFrame(guard)}guard()})
const queries=F.queries
$('q').innerHTML=queries.map((q,i)=>`<option value="${i}">${E(q.name)}</option>`).join('')
const best=v=>v.indexOf(Math.max(...v))
let mode=2
function query(){
 const n=+$('q').value,q=queries[n],v=+$('weight').value/100
 $('headline').textContent=n===0?'Find the moment they got stuck.':q.name
 $('hint').textContent=n<2?'The phrase comes up more than once. Play the three matches to hear the difference.':'Compare what they said with what was on screen. Play each result or change the signal mix.'
 const shortlist=D.route.candidates[n],picked=D.route.chosen[n]
 $('shortcut').textContent=shortlist.length===1?'One window won on words alone. The video encoder stayed off.':'Words tied at '+shortlist.map(k=>ts(S[k].start)).join(', ')+'. Clipstral only had to compare these windows.'
 $('quickPlay').textContent='▶ Play '+ts(S[picked].start)
 $('quickPlay').onclick=()=>jump(picked,true)
 $('hear').textContent='“'+q.hear+'”'
 $('see').textContent=q.see
 $('mixPct').textContent=(100-Math.round(v*100))+' / '+Math.round(v*100)
 const a=F.scores.speech[n],b=F.scores.video[n]
 const all=[a,b,a.map((s,i)=>s*(1-v)+v*b[i])]
 const names=['Speech','Video','Combined']
 const scores=all[mode],i=best(scores),min=Math.min(...scores)
 $('answers').innerHTML=names.map((name,k)=>`<button data-mode="${k}" aria-pressed="${k===mode}" class="${k===mode?'active':''}"><b>${name}<span>↗</span></b><strong>${ts(S[best(all[k])].start)}</strong></button>`).join('')
 each('[data-mode]',button=>button.onclick=()=>{mode=+button.dataset.mode;query();jump(best(all[mode]),true)})
 $('bars').innerHTML=scores.map((v,k)=>`<button aria-label="Play from ${ts(S[k].start)}" title="${ts(S[k].start)} · ${E(S[k].text).replaceAll('"','&quot;')}" class="${k===i?'top':''}" data-jump="${k}" style="height:${8+92*(v-min)/(scores[i]-min||1)}%"></button>`).join('')
 each('[data-jump]',r=>r.onclick=()=>jump(+r.dataset.jump,true))
 const mid=S[i].start+1.5,ok=mid>=q.target[0]&&mid<q.target[1]
 $('match').innerHTML=`<b>${ok?'Matched':'Missed'} the reference.</b> ${names[mode]} ranked ${ts(S[i].start)} first. The marked interval is ${ts(q.target[0])}–${ts(q.target[1])}.`
 selected=-1;jump(i)
}
$('q').onchange=()=>{mode=2;query()}
$('weight').oninput=()=>{mode=2;query()}
if(movie.readyState===0)movie.addEventListener('loadedmetadata',()=>{if(page==='find')jump(currentTop)},{once:true})
query();setTrack('mix')
const turns=D.handoff.rows
$('turn').innerHTML=['The first cue','Unseen wording','Asking for time'].map((n,i)=>`<option value="${i}">${n}</option>`).join('')
const colors=['#a5a2ff','#ff9d75','#5ce0be']
function sig(name,num,i){
 return `<div class="sig"><div class="row">${name}<b>${Math.round(num*100)}</b></div><div class="track"><div style="width:${num*100}%;background:${colors[i]}"></div></div></div>`
}
function tutor(){
 const i=+$('turn').value,use=$('use').checked,read=turns[i][use?'memory':'base'],response=D.judge.results[i*2+Number(use)]
 const end=D.speech.words.filter(w=>w.s>=turns[i].a&&w.e<=turns[i].b).at(-1).e
 let tick=Math.ceil(end/.032)
 while(tick<D.speech.vad.length&&D.speech.vad.slice(tick,tick+6).some(v=>v>=.5))tick++
 const gap=(tick+6)*.032-end
 $('gate').textContent='For this line, waiting for 192 ms of steady silence would add about '+ms(gap)+' after the last transcribed word. Adding the median compute time gives roughly '+(gap+D.chain.latency.all.p50).toFixed(2)+' s before a decision. This is a replay estimate.'
 $('quote').textContent='“'+read.text+'”'
 $('note').textContent=read.note||'Only the transcript goes to the decision model.'
 $('signals').innerHTML=['Working','Stuck','Insight'].map((s,j)=>sig(s,read.scores[j],j)).join('')
 $('decision').textContent=response.score>.5?'Offer a hint':'Wait'
 $('reason').textContent=`${(100*response.score).toFixed(1)}% Help · ${(100*(1-response.score)).toFixed(1)}% Wait. The model reads the same words${use?' with a cue from memory.':' without a learned cue.'}`
}
$('turn').onchange=()=>{pause();tutor()}
$('use').onchange=tutor
$('playTurn').onclick=()=>{
 if(!movie.paused){pause();return}
 const {a,b}=turns[+$('turn').value]
 tutorEnd=b;movie.muted=false;movie.currentTime=a
 movie.play().then(()=>$('playTurn').textContent='Pause').catch(pause)
}
tutor()
const chain=D.chain.latency
$('totallat').textContent=ms(chain.all.p50)+' median'
$('stages').innerHTML=['vad','asr','memory','decision'].map((k,i)=>`<div><small>${['Voice activity','Whisper','Cue lookup','Qwen'][i]}</small><b>${ms(chain[k].p50)}</b></div>`).join('')
const P=D.physics,C=$('sim').getContext('2d')
const imageCache={}
let layer='scene',generation=0
const layerText={scene:'The orange ball is moving in a simulated vertical plane. The turquoise oval is the target.',mask:'A color mask isolates the orange ball. The thin trail connects measured centers.',depth:'Depth Anything V2 Small sees relative depth. Bright green is near. Dark purple is far.'}
function stopPhysics(){cancelAnimationFrame(anim);anim=0;$('run').textContent='Play flight'}
function draw(){
 const g=++generation,i=+$('scrub').value,goal=+$('target').value,frame=P.frames[i]
 const photo=imageCache[layer+i]??=new Image()
 if(!photo.src)photo.src=frame[layer]
 const pred=P.pred,passed=Math.abs(pred.hit-goal)<=P.half,seen=i/P.fps>=P.truth.t
 const hit=Math.abs(P.truth.hit-goal)<=P.half
 $('framenum').textContent=`Frame ${i+1} / ${P.frames.length} · ${(i/P.fps).toFixed(2)} s`
 $('layerdesc').textContent=layerText[layer]
 $('targetPos').textContent=goal.toFixed(2)+' m'
 $('prediction').innerHTML=[['Prediction',i<P.n-1?'Tracking…':passed?'Inside':'Outside'],['Actual',seen?(hit?'Inside':'Outside'):'Play to see'],['First contact',seen?P.truth.hit.toFixed(3)+' m':i<P.n-1?'—':'≈ '+pred.hit.toFixed(3)+' m']].map(([a,b])=>`<div><small>${a}</small><b>${b}</b></div>`).join('')
 active('[data-layer]','layer',layer)
 const paint=()=>{
  if(g!==generation)return
  C.setTransform(2,0,0,2,0,0);C.drawImage(photo,0,0,640,360)
  if(layer==='depth')return
  const [bx,by]=P.centers[i]
  C.setLineDash([]);C.lineWidth=2.5
  C.save();C.beginPath();C.rect(0,0,640,360);C.moveTo(bx+P.r*P.scale,by);C.arc(bx,by,P.r*P.scale,0,Math.PI*2)
  C.clip('evenodd')
  C.beginPath();C.ellipse(320+P.scale*goal,P.base,P.scale*P.half,P.scale*P.half*.36,0,0,Math.PI*2)
  C.fillStyle='#2ecaa470';C.fill();C.strokeStyle=layer==='scene'?'#137b78':'#56fbd0';C.stroke()
  C.restore()
  C.strokeStyle=layer==='scene'?'#5848da':'#c4c1ff'
  C.beginPath();P.centers.slice(0,i+1).forEach(([x,y],j)=>j?C.lineTo(x,y):C.moveTo(x,y));C.stroke()
  if(i>=P.n-1){
   C.beginPath();C.setLineDash([5,5]);C.strokeStyle=layer==='scene'?'#2f2a71':'#ffca99'
   for(let n=0;n<=80;n++){
    const t=(P.n-1)/P.fps+(pred.t-(P.n-1)/P.fps)*n/80
    const x=320+(pred.x0+pred.vx*t)*P.scale,y=P.base-(pred.y0+pred.vy*t-P.gravity*t*t/2)*P.scale*P.cs
    n?C.lineTo(x,y):C.moveTo(x,y)
   }
   C.stroke()
   C.setLineDash([]);C.fillStyle='#151832';C.beginPath();C.arc(320+P.scale*pred.hit,P.base,4.4,0,Math.PI*2);C.fill()
  }
 }
 if(photo.complete)paint();else photo.onload=paint
}
each('[data-layer]',b=>b.onclick=()=>{layer=b.dataset.layer;draw()})
$('scrub').oninput=()=>{stopPhysics();draw()}
$('target').oninput=draw
$('reset').onclick=()=>{stopPhysics();$('scrub').value=P.n-1;$('target').value=P.goal;layer='scene';draw()}
$('run').onclick=()=>{
 if(anim){stopPhysics();return}
 let i=+$('scrub').value
 if(i>=40)i=0
 const start=performance.now()
 function step(now){
  const n=Math.min(40,i+Math.floor((now-start)*.012))
  $('scrub').value=n;draw()
  if(n>=40)stopPhysics();else anim=requestAnimationFrame(step)
 }
 $('run').textContent='Pause'
 anim=requestAnimationFrame(step)
}


const v=D.vision,s=D.speech.stats,sep=D.separation
const wall=a=>a.reduce((n,z)=>n+z.wall,0)
const audio=[s.decode_audio,s.vad,s.asr]
const full=[...audio,v.decode_video,v.video,v.text]
const duration=D.speech.length
const r=D.route.stats
const routed=[...audio,r.match,r.decode_video,r.video,r.query]
const fullQueries=[...full,v.queries]
$('routed').textContent='Words alone resolved '+D.route.candidates.filter(c=>c.length===1).length+' searches. Clipstral encoded '+D.route.encoded.length+' of '+S.length+' windows to break the ties. Both pipelines found '+D.route.hits.filter(Boolean).length+' of 8 moments. Adding warm stage times, including query encoding, took '+wall(routed).toFixed(1)+' s with ties only and '+wall(fullQueries).toFixed(1)+' s with the full index.'
const times=[['Words only',audio,'words'],['Speech',[...audio,v.text],'speech'],['Keyframes',[v.decode_video,v.frame],'frame'],['Video',[v.decode_video,v.video],'video'],['Speech + stills',[...audio,v.text,v.decode_video,v.frame],'cheap'],['Speech + video',full,'both']]
$('times').innerHTML=times.map(([n,a,k])=>`<div class="row"><span>${n}</span><div class="track"><div style="background:var(--vio);width:${100*wall(a)/wall(full)}%"></div></div><b>${wall(a).toFixed(1)}s · ${F.ranks[k].filter(r=>r===1).length}/8</b></div>`).join('')
const row=(a,b,c,em=false)=>`<div class="${em?'em':''}"><div>${a}<span>${b}</span></div><b>${c}</b></div>`
$('latencies').innerHTML=[
 ['Silero VAD v6','Voice activity per learner turn',chain.vad],
 ['Whisper base.en · INT8','Isolated 3 s chunks, 28 runs',s.asr_latency],
 ['BGE-derived cue matcher','Three turns, including local IPC',chain.memory],
 ['Qwen2.5-0.5B-Instruct','Two next-token choices per turn',chain.decision],
 ['Audio to decision','15 passes · pre-cut turns, memory on',chain.all,true],
 ['Clipstral · still image','One frame per window',v.frame.latency],
 ['Clipstral · video','Three frames at 1 fps per window',v.video.latency],
 ['UVR MDX-Net · Voc_FT',`5.92 s blocks, 50% overlap · ${sep.separate.wall.toFixed(1)} s for the film`,sep.latency],
 ['Color mask','One 640 × 360 frame',P.stats.mask.latency],
 ['Depth Anything V2 Small','One 336 × 196 frame',P.stats.depth.latency],
 ['Trajectory fit','11 centers · known gravity',P.stats.project]
].map(([a,b,lat,em])=>row(a,b,ms(lat.p50)+' / '+ms(lat.p95),em)).join('')
function costs(){
 const [h,w,r]=['hours','watts','rate'].map(id=>Math.min(+$(id).max,Math.max(+$(id).min,+$(id).value)))
 const cost=n=>'$'+(n*h).toLocaleString('en-US',{minimumFractionDigits:n*h<.01?5:3,maximumFractionDigits:n*h<.01?5:3})
 const calls=+$('calls').value
 $('freq').textContent=calls+' / min'
 const seconds=D.judge.stats.decisions.wall/D.judge.stats.latency.n*calls*60
 $('work').textContent='At this rate, Qwen would spend about '+(seconds/60).toFixed(1)+' minutes scoring '+(calls*60).toLocaleString('en-US')+' turns per media hour. This uses the mean of 30 short calls. Speech and video processing are extra.'
 const local=a=>wall(a)/duration*w/1000*r
 const hosting=full.reduce((n,a)=>n+(a.cpu*.000463+a.rss*a.wall*.000231)/60,0)*3600/duration
 $('costrows').innerHTML=[
 ['Local · transcript','Whisper and voice activity, electricity',local(audio)],
 ['Local · video on ties','Eight searches on this film, scaled by duration',local(routed),true],
 ['Local · full search','Full index plus the same eight searches',local(fullQueries)],
 ['Local · combined index','Speech + Clipstral video, electricity',local(full)],
 ['Local · separation add-on','Extra work only when the mix needs it',local([sep.decode,sep.separate])],
 ['Local · System One add-on','Qwen electricity at '+calls+' decisions/min',seconds/3600*w/1000*r],
 ['Railway · combined index','Active CPU + RAM price proxy',hosting],
 ['Gemini 3.1 Flash-Lite','Low resolution A/V input only',(.25*66+.5*32)*3600/1e6],
 ['OpenAI Live Transcribe','Streaming transcript only',.017*60],
 ['Gemini Embedding 2','1 frame/s and audio sent separately',(.00079+.00016)*3600]
 ].map(([name,note,n,em])=>row(name,note,cost(n),em)).join('')
}
$('rates').innerHTML=`<p>Clipstral 1.24B ran in FP32 with four CPU threads. The vision worker peaked at ${v.peak_gb.toFixed(1)} GB RSS. Local index estimate uses ${wall(full).toFixed(2)} seconds of work per ${duration.toFixed(2)} seconds of media × active kW × electricity price. It includes audio and video decoding, VAD, transcription, text and video encoding. Excludes loading, user queries, separation, decision calls and depth. Offline indexing can use later context.</p>
<p><a target="_blank" rel="noopener" href="https://docs.railway.com/pricing/plans">Railway container</a> at $0.000463/vCPU-minute plus $0.000231/GB-minute applied to local CPU-seconds and per-stage RSS × wall time. This is not a deployment measurement.</p>
<p><a href="https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite" target="_blank" rel="noopener">Flash-Lite</a> uses $0.25/M visual and $0.50/M audio tokens. <a href="https://aistudio.google.com/docs/video-understanding" target="_blank" rel="noopener">Static 1 fps low</a> assumes 66 visual and 32 audio tokens/s. Metadata, prompts and output are extra.</p>
<p><a href="https://developers.openai.com/api/docs/pricing" target="_blank" rel="noopener">GPT Live Transcribe</a> is $0.017/min. <a href="https://aistudio.google.com/docs/pricing#gemini-embedding-2" target="_blank" rel="noopener">Gemini Embedding 2</a> estimates $0.00079/frame on short clips and $0.00016/audio second separately. Video files alone exclude audio. Hosted services were not timed. Prices checked December 13, 2026.</p>`
each('.inputs input,#calls',e=>e.oninput=costs)
costs()
function openLinkedView(){
 const clip=location.hash.match(/^#clip-(0|21|36)$/)
 if(clip){
  showPage('find')
  const index=S.findIndex(row=>row.start===Number(clip[1]))
  if(index>=0)jump(index)
  return
 }
 const view=location.hash.match(/^#view-(tutor|motion|cost)$/)
 showPage(view?view[1]:'find')
}
window.addEventListener('hashchange',openLinkedView)
openLinkedView()
