// Headless, deterministic single-tick bridge to the arena's unchanged E1M1 WASM.
// No writes to game memory. All navigation and interaction use keyboard events.
"use strict";
const fs = require("node:fs");
const {createHash} = require("node:crypto");
const {createInterface} = require("node:readline");
const path = require("node:path");
const bytes = fs.readFileSync(path.resolve(__dirname, "../space/vendor/doom.wasm"));
const sha = createHash("sha256").update(bytes).digest("hex");
if (sha !== "568bb18489f9071957f133d7d12ed6d753dfd27a62733442fd80261a217df3f1")
  throw new Error("Expected the arena's vendored doom.wasm");

const TPS = 35, output=process.argv[2] ? Number(process.argv[2]) : null;
const memory = new WebAssembly.Memory({initial:108});
let clockMs=100, frames=0, polls=0, framebuffer=0, recording=false;
function emitFrame(){
 if(output===null)return;
 const buf=Buffer.from(memory.buffer,framebuffer,640*400*4);
 let off=0;
 while(off<buf.length)off+=fs.writeSync(output,buf,off,buf.length-off);
}
const js={
 js_console_log(){},js_stdout(){},js_stderr(){},
 js_draw_screen(ptr){framebuffer=ptr;frames++;if(recording)emitFrame()},
 js_milliseconds_since_start(){
  // Screen wipes poll synchronously. Advance the clock through them.
  if(++polls>64)clockMs++;
  return clockMs;
 }
};
const engine=new WebAssembly.Instance(new WebAssembly.Module(bytes),{js,env:{memory}}).exports;
engine.main();
function tick(){
 polls=0;
 clockMs=100+Math.ceil((engine.I_GetTime()+1)*1000/TPS);
 engine.doom_loop_step();
}
// Identical default menu and starting state to live_doom.cjs.
for(let i=0;i<75;i++){
 if(i>=20&&i<40&&i%5===0)engine.add_browser_event(0,13);
 if(i>=20&&i<40&&i%5===2)engine.add_browser_event(1,13);
 tick();
}
const initialFrame=frames, initialTic=engine.I_GetTime();
let ram=new Int32Array(memory.buffer);
const positions=[];
for(let i=0;i<ram.length-5;i++)
 if(ram[i]===1056*65536&&ram[i+1]===-3616*65536&&ram[i+5]===2**30)positions.push(i);
if(positions.length!==1)throw Error("E1M1 start missing");
const p=positions[0];
const keys={forward:0xad,left:0xac,right:0xae,back:0xaf,use:32};
let held=[],transition=false;
function advance(buttons){
 for(const button of held)if(!buttons.includes(button))engine.add_browser_event(1,keys[button]);
 for(const button of buttons){
  if(!Object.hasOwn(keys,button))throw Error("Unknown key");
  if(!held.includes(button))engine.add_browser_event(0,keys[button]);
 }
 held=buttons;
 let before=frames;
 tick();
 if(frames-before>1)transition=true;
 return frames-before;
}
function obs(){
 if(memory.buffer!==ram.buffer)ram=new Int32Array(memory.buffer);
 return {frame:frames-initialFrame,tic:engine.I_GetTime()-initialTic,x:ram[p]/65536,y:ram[p+1]/65536,z:ram[p+2]/65536,yaw:(ram[p+5]>>>0)*360/2**32,transition};
}
function respond(info){process.stdout.write(JSON.stringify(info)+"\n")}
recording=true;emitFrame();
respond({...obs(),sha});
const reader=createInterface({input:process.stdin});
reader.on('line',line=>{
 let {buttons,shot}=JSON.parse(line);
 if(shot)fs.writeFileSync(shot,Buffer.from(memory.buffer,framebuffer,640*400*4));
 if(buttons)advance(buttons);
 respond(obs());
});
