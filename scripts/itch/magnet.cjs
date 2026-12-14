// Offline host for the original, byte-verified Magnet Blocks and crisp-game-lib.
// This adapter provides canvas, a repeatable host RNG, animation time and DOM
// input events. It does not write the game's cells, score or solved flag.
"use strict";
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const {createInterface}=require("node:readline");
const {createHash}=require("node:crypto");
const {createCanvas}=require("@napi-rs/canvas");
const fps=60;
let time=0,frame=0,canvas,animate,seed=Number(process.argv[2]||42);
const listeners={},images=new Map();
const addEventListener=(name,fn)=>(listeners[name]??=[]).push(fn);
function createElement(type) {
    const el=createCanvas(6,6);
    el.style={};
    if(type==="img"){
      // Engine glyphs come only from the engine's own canvas data URLs.
      Object.defineProperty(el,"src",{set(uri){
        const item=images.get(uri); if(!item)throw Error("External image");
        el.width=item.width;el.height=item.height;
        el.getContext("2d").putImageData(item,0,0);
      }});
    }else if(type==="canvas"){
      const encode=el.toDataURL.bind(el);
      el.toDataURL=()=>{const uri=encode();images.set(uri,el.getContext('2d').getImageData(0,0,el.width,el.height));return uri};
    }else throw Error(type);
    return el;
}
const env={
    document:{createElement,addEventListener,body:{style:{},appendChild(el){
        canvas=el;el.offsetTop=el.offsetLeft=50;el.clientWidth=el.clientHeight=100;
    }}},
    performance:{now:()=>time},innerWidth:100,innerHeight:100,
    requestAnimationFrame:fn=>animate=fn,addEventListener,
    sss:{startAudio(){},init(){},play(){},playBgm(){},update(){},stopBgm(){}},
    Math:Object.create(Math,{random:{value:()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296)}}),
};
env.window=env;
const cx=vm.createContext(env);
function load(file,expected){
    const bytes=fs.readFileSync(path.join(process.argv[3],file));
    if(createHash('sha256').update(bytes).digest('hex')!==expected)throw Error("Source hash mismatch "+file);
    vm.runInContext(bytes.toString(),cx,{filename:file});
}
load("bundle.js","3cb200a6e7d8f191562c8c5e91e9395fbe9098b4f335f2ee6233f03f0b4a25b1");
load("magnetblocks.txt","fb6b43ce9f5810fa8243bdcf9c54aa458b7dc70462ed8b8072759526b854a21a");
env.onLoad();
const state=new vm.Script('({grid,gridSize,gridPos,blockGrid,ticks,time,stageCount,solvedTicks,blockBeginPos,blockEndPos,isValidBeginPos,isValidEndPos})');
function step(event,where){
    if(event)for (let cb of listeners[event])cb({pageX:where[0],pageY:where[1]});
    time=++frame*1000/fps;
    animate();
}
function send(payload){
    process.stdout.write(JSON.stringify(payload)+'\n');
}
function snapshot(image=true){
    const result=state.runInContext(cx);
    if(image)result.png=canvas.toBuffer("image/png").toString("base64");
    return {frame,...result};
}
for(let i=0;i<45;i++)step();
send(snapshot());
createInterface({input:process.stdin}).on('line',line=>{
    const cmd=JSON.parse(line);
    for(let i=0;i<(cmd.count??1);i++)step(i===0?cmd.event:null,cmd.where);
    send(snapshot(cmd.image??true));
});
