// Realtime perception. Frozen features plus an online, example-based kernel
// regressor. No scenario text, scenario IDs or demonstration labels in the model.
const unit = a => {
  let n=0
  for(const x of a) n+=x*x
  n=Math.sqrt(n)||1
  for(let j=0;j<a.length;j++) a[j]/=n
  return a
}
const clamp=(x,lo=0,hi=1)=>Math.max(lo,Math.min(hi,x))
function makeEncoder(vocab, raw, dim) {
  const ids=new Map(vocab.map((w,i)=>[w,i]))
  const cache=new Map()
  const light=new Set('i im ive ill id a an is am are was were the it its to on this at of for in by me you your my and but or if then from there that we us our just very so with do can have also again yet still now actually really too up oh'.split(' '))
  function token(w){
    if(cache.has(w)) return cache.get(w)
    const v=new Float32Array(dim)
    let start=0
    while(start<w.length && start<32){
      let end=Math.min(start+20,w.length),id
      for(;end>start;end--){
        id=ids.get((start?'##':'')+w.slice(start,end))
        if(id!==undefined) break
      }
      if(id===undefined) break
      const row=id*dim
      let norm=0
      for(let i=0;i<dim;i++) norm+=raw[row+i]**2
      const factor=(start?.45:1)/(Math.sqrt(norm)||1)
      for(let i=0;i<dim;i++) v[i]+=raw[row+i]*factor
      start=end
    }
    const t={v:unit(v),w,weight:light.has(w)?.24:1}
    if(cache.size>3000)cache.clear()
    cache.set(w,t)
    return t
  }
  function tokenize(s) {
    return Array.from(s.matchAll(/[\p{L}\p{N}]+(?:[’'][\p{L}\p{N}]+)*/gu),m=>{
      const w=m[0].toLowerCase().normalize('NFD').replace(/[’'\u0300-\u036f]/g,'')
      return {...token(w),start:m.index,end:m.index+m[0].length}
    })
  }
  function vector(ts) {
    const v=new Float32Array(dim)
    const terms=new Map()
    let norm=0
    for(let j=0;j<ts.length;j++) {
      const {weight,w,v:row}=ts[j]
      for(let i=0;i<dim;i++) v[i]+=row[i]*weight
      if(!terms.has(w)) {terms.set(w,weight); norm+=weight*weight}
      if(j) {
        const pair=ts[j-1].w+' '+w
        if(!terms.has(pair)){terms.set(pair,.52);norm+=.52*.52}
      }
    }
    return {v:unit(v),terms,norm:Math.sqrt(norm)||1,length:ts.length}
  }
  function sim(a,b) {
    let dot=0,overlap=0
    for(let j=0;j<dim;j++)dot+=a.v[j]*b.v[j]
    for(const [w,weight] of a.terms)overlap+=weight*(b.terms.get(w)||0)
    return clamp(.72*dot+.28*overlap/(a.norm*b.norm))
  }
  return {tokenize,vector,sim}
}

function buildModel(encoder,seeds){
  const {tokenize,vector,sim}=encoder
  const example=(text,label)=>({text,label,...vector(tokenize(text))})
  const anchors=seeds.flatMap((group,i)=>group.map(s=>example(s,i)))
  let memory=[]
  function fit(rows){
    memory=rows.map(r=>example(r.text,r.label))
  }
  // Look for the best-matching local span. A trailing phrase can overturn
  // earlier evidence. Each plotted sample is causal, using only its prefix.
  function run(text){
    const tokens=tokenize(text)
    const frames=[]
    let scores=[0,0,0], evidence=[null,null,null], effect=0, learned=null
    const lengths=new Set(memory.flatMap(e=>[e.length,e.length-1,e.length+1]))
    for(let i=0;i<tokens.length;i++) {
      const tail=tokens[i]
      const best=[0,0,0], match=[null,null,null]
      const votes=[0,0,0]
      let closest=null,peak=0
      const spans=new Map()
      function span(n){
        if(!spans.has(n)) spans.set(n,vector(tokens.slice(i+1-n,i+1)))
        return spans.get(n)
      }
      function record(e,n,strength){
        const start=tokens[i+1-n].start
        return {start,end:tail.end,text:text.slice(start,tail.end),anchor:e.text,label:e.label,strength}
      }
      for(let n=1;n<=Math.min(7,i+1);n++){
        if(n===1 && tail.weight<.5)continue
        const x=span(n)
        for(const e of anchors){
          if(Math.abs(n-e.length)>2)continue
          const value=sim(x,e)*(1-.06*Math.abs(e.length-n))
          if(value>best[e.label]){
            best[e.label]=value
            match[e.label]=record(e,n,value)
          }
        }
      }
      for(const e of memory) {
        let strength=0,size=0
        for(const n of lengths) {
          if(n<=0 || n>i+1 || Math.abs(e.length-n)>1 || (n===1 && e.length>1 && tail.weight<.5))continue
          const s=sim(span(n),e)*(n===e.length?1:.93)
          if(s>strength){strength=s;size=n}
        }
        // Local kernel regression. Compact support keeps unrelated examples
        // from adding a constant bias to every new message.
        const weight=clamp((strength-.49)/.44)**2
        votes[e.label]+=weight*weight
        if(weight>peak){peak=weight;closest=record(e,size,strength)}
      }
      const sum=votes.reduce((a,b)=>a+b,0)
      const high=Math.max(...best)
      const next=best.map((x,j)=>{
        const value=clamp((x-.34)/.66)**1.35
        let instant=value*(.96-.65*(high-x))
        if(peak>0)instant=instant*(1-peak)+(.035+.945*votes[j]/sum)*peak
        const keep=scores[j]*(1-(.045+.26*clamp((high-.45)/.55))*(1-effect))
        if(instant>=keep){
          evidence[j]=peak>.25 && closest.label===j?{...closest,local:true}:match[j]
          return instant
        }
        return keep
      })
      if(peak>effect){
        effect=peak
        learned=closest
      }
      if(effect>.08 && learned){
        for(let k=0;k<3;k++){
          if(k!==learned.label)next[k]*=1-.86*effect
        }
      }
      scores=next.map((n,k)=>clamp(n*.72+scores[k]*.28))
      const sorted=[0,1,2].sort((a,b)=>scores[b]-scores[a])
      const top=sorted[0]
      const move=scores[top]>=.32 && scores[top]-scores[sorted[1]]>.07?top:3
      frames.push({scores,move,top,evidence:evidence[top],local:effect>.25?learned:null,end:tail.end})
      effect*=.88
    }
    return frames
  }
  return {run,fit}
}
function latest(frames){
  return frames.at(-1)||{scores:[0,0,0],move:3,top:0,end:0}
}
