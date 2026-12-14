import fs from 'node:fs'
import assert from 'node:assert/strict'
const read=f=>fs.readFileSync(f,'utf8')
const app=new Function(read('src/data.js')+'\n'+read('src/engine.js')+'\nreturn {makeEncoder, buildModel, scenarios,latest}')
const {makeEncoder,buildModel,scenarios,latest}=app()
const enc=makeEncoder(JSON.parse(read('assets/words.json')),new Int8Array(fs.readFileSync('assets/vectors.bin')),96)
for(const sc of Object.values(scenarios)){
  const model=buildModel(enc,sc.seeds)
  const probe=c=>latest(model.run(c.probe))
  const all=sc.cases.map(c=>({text:c.cue,label:c.label}))
  const prior=sc.cases.map(probe)
  for(const [i,c] of sc.cases.entries()){
    model.fit([])
    const f=model.run(c.line)
    for(const [j,frame] of f.entries()){
      assert.deepEqual(model.run(c.line.slice(0,frame.end)),f.slice(0,j+1),'future text changed an earlier signal')
      assert.ok(frame.scores.every(s=>s>=0&&s<=1))
    }
    assert.ok(!sc.seeds.flat().includes(c.probe))
    assert.notEqual(prior[i].move,c.label)
    model.fit([all[i]])
    assert.equal(probe(c).move,c.label)
    assert.equal(latest(model.run(c.line)).move,c.label)
    assert.ok(probe(c).scores[c.label]>prior[i].scores[c.label])
    model.fit(all.slice(0,i+1))
    for(const previous of sc.cases.slice(0,i+1))assert.equal(probe(previous).move,previous.label,'previous lesson lost')
    console.log(sc.product,c.cue,sc.policy[prior[i].move][0],'→',sc.policy[probe(c).move][0])
  }
  assert.equal(latest(model.run('')).move,3)
  model.fit([])
  assert.deepEqual(sc.cases.map(probe),prior)
  for(const label of [0,1,2]){
    model.fit([{text:'magenta waffle',label}])
    assert.equal(latest(model.run('Here comes my magenta waffle')).move,label)
  }
}
const tutor=buildModel(enc,scenarios.keating.seeds)
for(const [s,k] of [['please help',1],['I do not understand this',1],['I’m not stuck',2],['I figured it out',2],['I want to try on my own',0],['hello',3]]){
 assert.equal(latest(tutor.run(s)).move,k,s)
}
console.log('Passed model, causality, retention and undo checks.')
