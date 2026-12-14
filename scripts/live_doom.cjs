// Run the supplied E1M1 engine headlessly. All inputs go through add_browser_event.
// This process owns the real-time clock so inference in Python cannot pause play.
"use strict";
const {readFileSync} = require("node:fs");
const {createHash} = require("node:crypto");
const {createInterface} = require("node:readline");
const {setTimeout: wait} = require("node:timers/promises");
const config = JSON.parse(process.argv[2]);
if (config.capture && (config.realtime || config.hz)) throw new Error("Capture requires single-tick replay");
const bytes = readFileSync(config.wasm);
const sha = createHash("sha256").update(bytes).digest("hex");
if (sha !== "568bb18489f9071957f133d7d12ed6d753dfd27a62733442fd80261a217df3f1")
  throw new Error("Expected the arena's vendored doom.wasm");

const TPS = 35;
const memory = new WebAssembly.Memory({initial: 108});
let clockMs = 100, frames = 0, boot = true, polls = 0;
let framebuffer = 0;
const js = {
  js_console_log() {}, js_stdout() {}, js_stderr() {},
  js_draw_screen(ptr) { framebuffer = ptr; frames++; },
  js_milliseconds_since_start() {
    // Only the menu-to-level transition polls synchronously for its screen wipe.
    // Skip waiting for it before the experiment starts.
    if (boot && ++polls > 64) clockMs++;
    return clockMs;
  },
};
const engine = new WebAssembly.Instance(new WebAssembly.Module(bytes), {js, env: {memory}}).exports;
engine.main();
function tick() {
  polls = 0;
  clockMs = 100 + Math.ceil((engine.I_GetTime() + 1) * 1000 / TPS);
  engine.doom_loop_step();
}

// The four menu selections are the same ones as the demo in space/arena.js.
for (let i = 0; i < 75; i++) {
  if (i >= 20 && i < 40 && i % 5 === 0) engine.add_browser_event(0, 13);
  if (i >= 20 && i < 40 && i % 5 === 2) engine.add_browser_event(1, 13);
  tick();
}
boot = false;
const initialTic = engine.I_GetTime(), initialFrame = frames;

// E1M1 player start is (1056, -3616), facing north. Locate the unique mobj
// with those 16.16 coordinates and a quarter-turn angle five words after x.
const ram = new Int32Array(memory.buffer);
const matches = [];
for (let i = 0; i < ram.length - 5; i++) {
  if (ram[i] === 1056 * 65536 && ram[i+1] === -3616 * 65536 && ram[i+5] === 2 ** 30)
    matches.push(i);
}
if (matches.length !== 1) throw new Error("E1M1 player start not found unambiguously");
const p = matches[0];
const [goalX, goalY] = config.goal;
const keys = [0xad, 0xac, 0xae, 0xaf]; // Forward, turn left, turn right, backward.
let down = null, started = null, lastTime = 0, steps = 0;
let reached = false, tics = 0;
const limit = Math.floor(config.seconds * TPS);
const distance = () => Math.hypot(goalX - ram[p] / 65536, goalY - ram[p+1] / 65536);
const done = () => reached || tics >= limit;
const elapsed = () => config.realtime ? (performance.now() - started) / 1000 : tics / TPS;
function advance(to) {
  while (!done() && tics < to) {
    tick();
    tics++;
    if (engine.I_GetTime() - initialTic !== tics || frames - initialFrame !== tics ||
        memory.buffer !== ram.buffer) throw new Error("Unexpected engine clock or memory change");
    reached = distance() <= config.radius;
  }
}
function sync() {
  if (started !== null && config.realtime) advance(Math.floor(elapsed() * TPS));
}
if (config.realtime) setInterval(sync, 8).unref();

async function step(action) {
  // Finish any pending ticks under the previous key. Late replies cannot
  // continue the episode, or earn credit for reaching a goal while in flight.
  sync();
  if (done()) return null;
  if (!Number.isInteger(action) || !(action in keys)) throw new Error("Unknown movement key");
  const key = keys[action];
  if (key !== down) {
    if (down !== null) engine.add_browser_event(1, down);
    engine.add_browser_event(0, key);
    down = key;
  }
  const applied = tics + 1;
  const next = Math.min(limit / TPS, Math.max(applied / TPS, config.hz ? lastTime + 1 / config.hz : 0));
  if (config.realtime) {
    while (!done() && (tics < applied || elapsed() < next)) {
      await wait(Math.max(1, Math.ceil((next - elapsed()) * 1000)));
      sync();
    }
  } else {
    steps++;
    advance(config.hz ? Math.floor(steps * TPS / config.hz) : applied);
  }
  return applied;
}

async function run() {
  for await (const line of createInterface({input: process.stdin})) {
    const {action, frame} = JSON.parse(line);
    if (started === null) started = performance.now();
    // During replay a null request advances one tick with the previous key held.
    if (config.capture && action === null && frame === tics + 1) advance(frame);
    const applied = action === null ? null : await step(action);
    sync();
    const now = elapsed();
    const state = {
      x: ram[p] / 65536, y: ram[p+1] / 65536, yaw: (ram[p+5] >>> 0) * 360 / 2 ** 32,
      distance: distance(), success: reached, done: done(), frame: frames - initialFrame,
      game_s: tics / TPS, elapsed_s: now, dt_s: now - lastTime,
      action: applied === null ? null : action, applied_frame: applied, expired: action !== null && applied === null,
    };
    lastTime = now;
    if (config.capture) {
      // Stream the original framebuffer to FFmpeg. Do not reuse it before the pipe drains.
      if (!framebuffer || state.frame !== frame) throw new Error("Replay frame mismatch");
      process.stderr.write(JSON.stringify(state) + "\n");
      const pixels = Buffer.from(memory.buffer, framebuffer, 640 * 400 * 4);
      if (!process.stdout.write(pixels)) await require("node:events").once(process.stdout, "drain");
    } else {
      process.stdout.write(JSON.stringify(state) + "\n");
    }
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
