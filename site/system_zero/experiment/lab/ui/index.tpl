<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>System Zero · Perception lab</title>
<style>/*BASE*/
/*STYLE*/</style></head>
<body>
<div class="page">
<header><div class="brand"><svg id="mark" viewBox="-22 -22 44 44" fill="none"></svg><strong>System Zero</strong><span>Perception lab</span></div><button id="info" class="btn">How it works</button></header>
<nav id="tabs" aria-label="Lab views">
<button data-page="find">Find a moment</button>
<button data-page="tutor">Tutor decisions</button>
<button data-page="motion">Motion &amp; depth</button>
<button data-page="cost">Cost &amp; latency</button>
</nav>
<main>
<section id="find">
 <div class="intro"><h1 id="headline">Find the moment they got stuck.</h1>
 <p id="hint">The phrase comes up more than once. Play the three matches to hear the difference.</p></div>
 <div class="twocol">
  <div class="player">
   <div class="screen">
     <video id="movie" playsinline preload="auto" controls poster="__POSTER__" aria-label="System Zero lesson">
       <source src="__VIDEO__" type='video/webm; codecs="vp9, vorbis"'>
       __FALLBACK__
       <track src="__CAPTIONS__" kind="captions" srclang="en" label="English">
     </video>
     <audio preload="auto" id="voice" src="__VOICE__"></audio>
     <audio preload="auto" id="back" src="__BACK__"></audio>
   </div>
   <div class="sound row"><b>Listen</b><div class="seg" id="listen"><button data-track="mix">Mix</button><button data-track="voice">Voice</button><button data-track="back">Background</button></div></div>
   <div class="trans"><div class="row"><small id="timelabel"></small><small id="voiced"></small></div><div id="words"></div></div>
  </div>
  <div class="card query">
    <label class="cap" for="q">Search this film</label>
    <select id="q"></select>
    <div class="cue"><b>Listen for</b><div id="hear"></div></div>
    <div class="cue"><b>Look for</b><div id="see"></div></div>
    <div class="row balance"><label for="weight">Signal mix</label><span id="mixPct"></span></div>
    <input aria-label="Video share of the combined score" type="range" id="weight" min="0" max="100" step="5" value="50">
    <div class="row mix-labels"><span>Speech</span><span>Video</span></div>
  </div>
 </div>
 <div class="answers" id="answers"></div>
 <div class="card timeline">
  <div class="row"><h2>Match across the film</h2><small>28 windows · 3 s each</small></div>
  <div id="bars"></div><div class="row ticks"><span>0:00</span><span>0:21</span><span>0:42</span><span>1:03</span><span>1:24</span></div>
  <div id="match"></div>
  <div class="divider"></div>
  <div class="row shortcut"><div><b>Try words first</b><p id="shortcut"></p></div><button id="quickPlay" class="btn"></button></div>
 </div>
 <details><summary>Where the signals come from</summary>
 <p>Whisper transcribed the exported film. Silero measured speech activity. Clipstral encoded three frames together for each window and embedded the text. Speech ranks mix word overlap and text similarity. Video ranks compare the visual prompt with each clip. The slider mixes both after normalizing scores across this recording.</p>
 <p>Voice and Background are estimates from UVR MDX-Net, including any leakage. The search uses the original mix. On this synthetic mix, separation raised voice SI-SDR from 14.1 to 24.0 dB against the original narration. The final window includes the last fraction of a second. Bar heights are relative relevance, not probabilities.</p>
 </details>
</section>
<section id="tutor" hidden>
 <div class="intro"><h1>Should the tutor step in?</h1><p>Switch the learner’s memory on and off. The words stay the same.</p></div>
 <div class="twocol decision">
  <div class="card">
   <label class="cap" for="turn">Recorded learner turn</label><select id="turn"></select>
   <blockquote id="quote"></blockquote>
   <button class="btn" id="playTurn">▶ Hear this turn</button>
   <div class="row divider"><b>Use learned cues</b><input id="use" type="checkbox" role="switch" checked aria-label="Use learned cues"></div>
   <p id="note"></p>
  </div>
  <div class="panel">
   <span class="cap">System Zero · Perception</span><div id="signals"></div>
   <div class="divider"></div><span class="cap">System One · Qwen 0.5B</span>
   <h2 id="decision"></h2><div id="reason"></div>
  </div>
 </div>
 <div class="card latency"><div class="row"><h2>After the learner finishes</h2><b id="totallat"></b></div><div id="stages"></div>
 <p>15 warm passes on three pre-cut utterances. Timing starts with the audio in memory. In a live call, also budget for the pause and any network delay.</p><p id="gate"></p>
 </div>
 <div class="callout"><b>One failure worth keeping</b><p>On “Could you give me a hint?”, Qwen scored Help at 48.6% of the two choices and chose Wait. A real tutor should respect an explicit request and defer on a close call.</p></div>
 <details><summary>How does the handoff work?</summary><p>Silero marks speech. Whisper transcribes a selected learner turn. The earlier BGE-based cue matcher retrieves a relevant example and a short description of what it means for this learner. Qwen2.5-0.5B-Instruct scores the next-token choices Help and Wait using the transcript and that note. The score is a relative preference between two tokens. It does not measure the learner’s state.</p><p>These are recorded model runs, including both memory settings. No live account, speaker recognition or automated action is involved. The displayed pipeline timings use memory on. The comparison uses transcripts from the film, which agreed with the isolated turns.</p></details>
</section>
<section id="motion" hidden>
 <div class="intro"><h1>Where will the ball land?</h1><p>Track the first 11 frames. Predict first contact, then let the simulation run.</p></div>
 <div class="card">
  <div class="row motionhead"><div class="seg" id="layers"><button data-layer="scene">Scene</button><button data-layer="mask">Object mask</button><button data-layer="depth">Depth</button></div><small id="framenum"></small></div>
  <canvas id="sim" width="1280" height="720" aria-label="A synthetic orange ball passing over a marked landing zone"></canvas>
  <div class="row playrow"><button id="run" class="primary">Play flight</button><input type="range" min="0" max="40" value="10" id="scrub" aria-label="Frame"><button id="reset" class="btn">Reset</button></div>
  <p id="layerdesc"></p>
 </div>
 <div class="card experiment">
   <div class="row"><h2>Move the target</h2><span id="targetPos"></span></div>
   <input aria-label="Target position in metres" type="range" id="target" min="-0.4" max="2.55" step=".05" value="1.4">
   <div class="gridstats" id="prediction"></div>
   <p>The dashed path uses detected centers, a calibrated camera, known radius and gravity. Relative depth is a separate view. Moving the target changes the test, not the recorded flight.</p>
 </div>
 <details><summary>Which parts are learned?</summary>
 <p>Depth Anything V2 Small infers relative depth on each rendered frame. Bright means nearer. A color threshold separates the orange ball in this controlled scene. A quadratic flight model fits the tracked centers and predicts contact with a level floor. The simulation uses 9.81 m/s² and 0.56 bounce restitution. There’s no depth sensor and no real-world accuracy claim.</p></details>
</section>
<section id="cost" hidden>
 <div class="intro"><h1>What should run all the time?</h1><p>Measurements from one Ryzen 7 5700X CPU. The hosted comparisons are price estimates.</p></div>
 <div class="card"><div class="row"><h2>Time to index 84 seconds</h2><small>Warm · batch</small></div><div id="times"></div><p>Bars add measured stage times for the same film. Hits count first-place matches on eight hand-written searches. These prompts were written for this film.</p></div>
 <div class="callout"><b>Use video to break ties</b><p id="routed"></p><p>This test reuses the same three clips across two searches. It can miss a paraphrase when a misleading word match wins outright. A full video index supports later searches without reprocessing the film.</p></div>
 <div class="card"><div class="row"><h2>Latency by operation</h2><small>Median / p95</small></div><div id="latencies"></div><p>Compute latency excludes input collection. A three-second clip needs three seconds of content before inference begins. Stage percentiles do not add up to a pipeline percentile.</p></div>
 <div class="card"><div class="row"><h2>How often should System One run?</h2><b id="freq"></b></div><input id="calls" aria-label="Tutor decisions per minute" type="range" min="1" max="60" step="1" value="6">
  <p id="work"></p>
 </div>
 <div class="card budget"><div class="row"><h2>Cost for your workload</h2><b>USD</b></div>
 <div class="inputs">
 <label>Media hours<input id="hours" type="number" value="1" min=".01" max="1000000" step="1"></label>
 <label>Active watts<input id="watts" type="number" value="100" min="1" max="3000"></label>
 <label>USD / kWh<input id="rate" type="number" value=".15" min="0" step=".01" max="10"></label>
 </div><div id="costrows"></div>
 <p>Electricity uses your assumptions. Local figures exclude equipment, idle time, storage and maintenance. Hosting figures exclude minimums, networking and idle capacity.</p>
 <details><summary>Prices, formulas and scope</summary><div id="rates"></div></details></div>
 <div class="callout"><b>Keep the fast path small</b><p>Listen for speech first. Run the tutor decision at the end of a turn. Use the video encoder when the screen matters, and separate stems in the background.</p></div>
</section>
</main>
<footer><span>Not Organic · Local prototype</span><span>Recorded inference · Interactive playback</span></footer>
<dialog id="dialog"><h2>One interface, different senses</h2><p>Find a moment replays the System Zero film. Pick a search and compare what speech, video and the combined model retrieved. Try the separated audio tracks.</p><p>Tutor decisions shows what a small decision model does with a learned cue. Motion &amp; depth switches to an independent synthetic tabletop with known geometry.</p><p>All inference ran locally ahead of time. Rankings, the mix, playback and the target test are interactive. No microphone, camera or account is needed.</p><button class="primary" id="close">Got it</button></dialog>
</div>
<script>const D=__DATA__;
/*LOGIC*/</script>
</body></html>
