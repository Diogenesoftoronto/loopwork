// Read the actual ASR output, not the script. This demo manually selects the learner turns.
import fs from 'node:fs'
import {fileURLToPath} from 'node:url'
const dir=fileURLToPath(new URL('../',import.meta.url))
const read=f=>fs.readFileSync(dir+f,'utf8')
const {makeEncoder,buildModel,latest,scenarios}=new Function(read('src/data.js')+'\n'+read('src/engine.js')+'\nreturn {makeEncoder,buildModel,latest,scenarios}')()
const enc=makeEncoder(JSON.parse(read('assets/words.json')),new Int8Array(fs.readFileSync(dir+'assets/vectors.bin')),96)
const model=buildModel(enc,scenarios.keating.seeds)
const cues=scenarios.keating.cases.slice(0,2).map(c=>({text:c.cue,label:c.label}))
const run=(text,withMemory)=>{
 model.fit(withMemory?cues:[])
 const f=latest(model.run(text))
 const cue=f.local
 const note=cue?'This learner uses "'+cue.anchor+'" to ask for '+(cue.label===1?'help.':'time to think alone.'):''
 return {text,note,scores:f.scores,decision:scenarios.keating.policy[f.move][0],cue}
}
if(process.argv.includes('--pipe')){
 const readline=await import('node:readline')
 for await (const text of readline.createInterface({input:process.stdin})){
  console.log(JSON.stringify(run(text,!process.argv.includes('--forget'))))
 }
 process.exit(0)
}
const {words,vad}=JSON.parse(read('lab/out/speech.json'))
const rows=[]
for(const [a,b] of [[20.95,22.7],[35.15,38.54],[50.61,52.1]]){
 const chosen=words.filter(w=>w.s>=a&&w.e<=b)
 const line=chosen.map(w=>w.w).join(' ')
 const end=chosen.at(-1).e
 let i=Math.ceil(end/.032)
 while(i<vad.length&&vad[i]>=.5)i++
 rows.push({a,b,quietAt:i*.032,base:run(line,false),memory:run(line,true)})
}
model.fit(cues)
const lat=[]
for(let i=0;i<1100;i++){
 const t=performance.now()
 latest(model.run(rows[i%3].base.text))
 if(i>=100)lat.push((performance.now()-t)/1000)
}
lat.sort((a,b)=>a-b)
fs.writeFileSync(dir+'lab/out/handoff.json',JSON.stringify({rows,latency:{p50:lat[500],p95:lat[950],n:lat.length}},null,2))
