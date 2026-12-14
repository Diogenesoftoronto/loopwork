// Local host for the project's installed UNDERRUN. All simulation code comes
// directly from space/vendor/underrun/source. One unmodified game_tick per tick.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const readline = require("node:readline");
const crypto = require("node:crypto");
const game = path.resolve(__dirname, "../../space/vendor/underrun");
const manifest = {};
function load(name) {
  const body = fs.readFileSync(path.join(game, name));
  manifest[name] = crypto.createHash("sha256").update(body).digest("hex");
  return body;
}
const fps = 60;
const keys = {north: 38, south: 40, west: 37, east: 39};
const noop = () => {};
let host, tick = 0, notices = [], sounds = [], seed;
const gl = {uniform3f:noop, uniform1fv:noop, clear:noop, clearColor:noop, bufferData:noop, drawArrays:noop};
function init(q) {
  if (host) throw Error("already initialized");
  seed = q.seed >>> 0;
  // Deterministic host Math.random stream. The game's own level RNG still
  // initializes itself from the original seed in load_level.
  const math = Object.create(Math);
  math.random = () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296);
  const pixels = Buffer.from(q.rgba, "base64");
  if (pixels.length !== 64 * 64 * 4) throw Error("level dimensions");
  load("m/l1.png"); load("m/q2.png");
  const ctx = { drawImage: noop, getImageData: () => ({data: pixels}) };
  host = vm.createContext({
    Math: math, performance: {now: () => 1000 * tick / fps},
    document: {createElement() { return {getContext: () => ctx}; }},
    Image: class {set onload(fn) { if(this.src !== "m/l1.png") throw Error(this.src); fn.call(this); }},
    c: {width: 320, height: 180, getContext: () => gl},
    requestAnimationFrame: noop, setTimeout: noop,
    audio_play: s => sounds.push({tick,s}), terminal_show_notice: text => notices.push({tick,text}),
    terminal_run_outro: noop,
    ...Object.fromEntries(["beep","pickup","hurt","hit","explode","shoot"].map(s => ["audio_sfx_"+s,s]))
  });
  const html = load("index.html").toString();
  for (const [, file] of html.matchAll(/src="(source\/[a-z-]+\.js)"/g)) {
    if (!file.match(/^source\/(?:game|random|renderer|entity[-a-z]*)\.js$/)) continue;
    vm.runInContext(load(file).toString(), host, {filename: file});
  }
  vm.runInContext(`next_level();
    this.systems = entities.filter(e => e instanceof entity_cpu_t);
    this.describe = () => ({
      x:entity_player.x, z:entity_player.z, vx:entity_player.vx, vz:entity_player.vz, hp:entity_player.h,
      level:current_level, online:cpus_rebooted, total:cpus_total,
      systems:systems.map(e=>[e.x/8, e.z/8, e.h===5 ? 0 : 1])
    });`,host);
  return {...state(),manifest};
}
function state() {return {tick,...host.describe(),notices,sounds};}
function move(q) {
  if (!host || !Number.isInteger(q.frames) || q.frames < 1 || q.frames > 600) throw Error("frames");
  if (q.dir !== "hold" && !Object.hasOwn(keys,q.dir)) throw Error("only arrow keys accepted");
  const code = keys[q.dir], paths = [];
  const event = {keyCode: code, preventDefault: noop};
  if (code) host.document.onkeydown(event);
  for (let i=0;i<q.frames;i++) {
    tick++;
    host.game_tick();
    const p = host.entity_player;
    paths.push([tick, p.x, p.z, p.h, host.cpus_rebooted]);
    if (p._dead || host.cpus_rebooted) break;
  }
  if (code) host.document.onkeyup(event);
  return {...state(),paths};
}
function request(q) {
  if(q.op === "init") return init(q);
  if(q.op === "move") return move(q);
  throw Error("unknown command");
}
const stream = readline.createInterface({input:process.stdin,crlfDelay:Infinity});
stream.on("line", line => {
  try { process.stdout.write(JSON.stringify(request(JSON.parse(line))) + "\n"); }
  catch(e) {console.error(e.stack); process.exit(1);}
});
