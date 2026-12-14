# System Zero perception lab

Open the [online lab](https://research.notorganic.info/system-zero/lab/) or watch the [94-second walkthrough](https://research.notorganic.info/system-zero/) with English captions. The [experiment kit](https://research.notorganic.info/system-zero/system-zero.zip) also includes portable copies of both demos. All inference in the page was performed ahead of time. Reranking, playback, target checks and price calculations run as you interact. The local runner below can process a new video or learner message.

## A short tour

1. Start with **The missed cue**. Speech picks 0:36. The picture alone picks 0:15. Both cues together find the student saying “my brain is buffering” with the green curve at 0:21. Switch between the mix, voice and background at the same timestamp.
2. In **Tutor decisions**, disable the learned cues. Qwen chooses to wait. Turn them back on and try **Unseen wording**. For hands-on continual learning, teach a new cue in the separate [text playground](https://research.notorganic.info/system-zero/playground/). That page saves examples in browser storage. The multimodal replay and Python runner use two fixed examples and do not sync that storage.
3. In **Motion & depth**, scrub back before frame 11, then play the flight. Compare the mask and relative depth. Move the target to change whether the predicted contact is inside it.
4. In **Cost & latency**, enter your own power assumptions, media hours and decisions per minute. Click **Prices, formulas and scope** for the source rates.

## What I would run

| Question | First signal | Extra work when needed |
|---|---|---|
| When did a learner get stuck? | Word matches from speech | Compare tied clips with a description of the screen. Pre-index everything for open-ended visual search. |
| Should the tutor offer a hint? | Speech activity, transcript and the closest learned cue | Honor a direct request first. Ask a small decision model about the ambiguous turns. |
| Can we recover narration from a noisy lesson? | Listen to the mix | Separate the voice and residual in a background job. |
| Will a ball land inside a target? | Track a visible center in a calibrated scene | Fit a trajectory. Request relative depth for near versus far questions. |

The reusable idea is to keep track of **what was observed, when, by which model and with what delay**. A decision model can read a transcript and one relevant memory. It does not need every frame or a long generated description. The routes in this prototype are separate experiments. A single general model was never trained.

## Measurements

These are CPU runs on one Ryzen 7 5700X with four model threads. Downloads, imports, startup and model loading are excluded from warm totals. Clipstral used FP32 and its process peaked at 8.24 GB resident memory. Full-film totals sum the relevant stages run serially. They measure batch throughput. They cannot establish live response time.

**Retrieval.** The source is the [original 84-second lesson](../System-Zero.mp4). The 28 windows are three seconds each, with the last extending to 84.207 s. These eight hand-authored searches are a demonstration on one synthesized film. Target intervals are checked only after ranking. The shortcut was designed after seeing the first results.

| Processing | Warm stage total | First result in the reference interval |
|---|---:|---:|
| Whisper words and Silero only | 2.92 s | 7/8 |
| Words plus semantic transcript similarity | 6.65 s | 6/8 |
| One still per window | 17.77 s | 6/8 |
| Three frames per window | 44.74 s | 6/8 |
| Speech plus stills | 24.4 s | 7/8 |
| Speech plus video | 51.39 s | 8/8 |

These rows exclude user query encoding. Including all eight query pairs, the full path took **52.7 s**. A second run used exact word overlap to select candidates and asked the video model to resolve ties. It took **10.3 s** including query encoding and achieved 8/8. Six prompts had one winner. The remaining two shared three tied windows, encoded once for the batch. The decoder still read the film at 1 fps. A unique but misleading word match can hide a good visual candidate. If nothing matches, every window ties.

[Silero VAD](https://github.com/snakers4/silero-vad) and [Whisper base.en](https://github.com/openai/whisper) INT8 run on the original mix. [Mistral Multimodal Embed 1B, also called Clipstral](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) embeds text, still images and video. Its 1,024-dimensional outputs are normalized. We fed its temporal encoder three frames at 224 px per window. The model card uses 16. The speech score combines standardized keyword recall and transcript cosine similarity equally, then standardizes again. Empty transcripts and windows below 5% speech activity have neutral speech scores. The full search blends this with standardized visual similarity. These scores use context from across the recording. A live system would need causal normalization using prior data.

**System One.** The timing test replayed three manually cut learner turns five times each, after warm-up. A persistent Node worker retrieved a cue from the [BGE-derived example memory](../README.md). [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) scored the next token as Help or Wait. We used a short cue description, without updating any neural weights.

| Warm operation | Median | p95 |
|---|---:|---:|
| Voice activity on the turn | 3 ms | 6 ms |
| Transcription of the turn | 472 ms | 525 ms |
| Cue lookup with local communication | 1.1 ms | 2.7 ms |
| Qwen decision | 329 ms | 351 ms |
| Entire measured turn after audio is available | **800 ms** | **876 ms** |

Each statistic uses its own sample distribution. Waiting for six consecutive quiet 32 ms frames would have added an estimated 332–512 ms after the final transcribed word. This replay excludes network, audio capture, speaker identification and response generation. Both the turn boundaries and the short silence rule need validation on real conversations.

The learned cue moved Help from 10.8% to 72.0% on the first turn and from 6.1% to 62.1% on a paraphrase. “Let me cook” stayed Wait. The scores give the relative weight of two tokens. They are uncalibrated. We selected the prompt using this development set after a Yes/No version missed requests. Qwen still chose Wait on “Could you give me a hint?” with Help at 48.6%. The page deliberately shows that failure. Explicit-request handling and abstaining near a tie are recommendations for a production tutor.

**Other senses.** [UVR MDX-Net Voc_FT](https://huggingface.co/aaatmy/uvr-mdx-net-onnx) by Anjok07 and aufr33 took 77.26 s to separate the lesson. Relative to the original synthesized voice, the scale-invariant signal-to-distortion ratio improved from 14.1 to 24.0 dB. This measures this mix only. It does not establish better transcription. The audio previews are compressed estimates, and voice can leak into the residual.

[Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) took 101 ms per frame at 336 × 196. Brighter depth colors denote nearer surfaces. In a separate 41-frame simulation, a color mask took 0.93 ms per 640 × 360 frame. Fitting a trajectory from 11 centers took 0.08 ms. The fit predicted first contact at 1.135 m. Simulated truth was 1.134 m. The tracker knows the camera calibration, ball radius, plane of motion, level floor and gravity. It uses no depth values. The scene has no camera noise or occlusion, so this small error says little about real-world accuracy.

## What a media hour costs

No paid APIs ran in this experiment. At an assumed 100 active watts and USD 0.15/kWh, the shortcut uses about **$0.00184** of electricity per media hour for the same search density. Full search including the queries uses **$0.00939**. The full index alone uses $0.00915. The formula is measured stage time divided by recording duration, multiplied by active kilowatts and price per kWh. This excludes idle power, equipment and maintenance. Power was not metered.

The following are reference prices checked December 13, 2026. These products deliver different outputs. None was timed or scored against our sample.

| Alternative | USD per media hour | Scope and assumptions |
|---|---:|---|
| [Railway CPU and RAM](https://docs.railway.com/pricing/plans) | ~$0.123 | Local CPU-seconds and stage RSS × wall time at $0.000463/vCPU-minute and $0.000231/GB-minute. Excludes plan minimums, egress, idle capacity and deployment overhead. |
| [Gemini 3.1 Flash-Lite](https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite) | $0.117 | [Low-resolution, 1 fps](https://aistudio.google.com/docs/video-understanding) at 66 visual and 32 audio tokens/s, $0.25/M and $0.50/M. Excludes metadata, prompts and output. |
| [OpenAI Live Transcribe](https://developers.openai.com/api/docs/pricing) | $1.02 | Streaming transcription at $0.017/min. |
| [Gemini Embedding 2](https://aistudio.google.com/docs/pricing#gemini-embedding-2) | $3.42 | $0.00079/frame at 1 fps in short clips plus $0.00016/audio second. [Separate audio input](https://aistudio.google.com/docs/embeddings) preserves speech. Long clips are frame-capped. |

## Run your own example

Work from the directory containing `bundle.py`. Complete the setup below before trying new inference. These commands perform new inference locally.

```bash
.venv/bin/python lab/zero.py tutor 'Actually, my brain is buffering.'
.venv/bin/python lab/zero.py tutor --forget 'Actually, my brain is buffering.'
.venv/bin/python lab/zero.py route --hear 'my brain is buffering' \
  --see 'A white screen with a dark line chart on the right displaying three curved lines in green, purple and orange.'
.venv/bin/python lab/zero.py find --hear 'my brain is buffering' \
  --see 'a dark chart with three colored curves' --weight 0.5
```

Add `--media clip.mp4` to **route** to search a short video with English speech. For **find**, also provide an empty directory with `--index ./my-clip`. On later searches, pass only `--index ./my-clip` and your new prompts. Use short videos with aligned audio and video tracks. The decoder holds sampled frames in memory. Transcripts can be wrong or incomplete. For custom clips up to 30 s, the runner retries with a wider beam if likely speech windows lack words and keeps the better coverage. The saved index contains plaintext transcripts. The CLI is a batch tool.

### Reproduce the run

Use Linux, Python 3.12, Node.js 22+ and the matching PyTorch CPU wheels. To check only the saved run, install NumPy, imageio-ffmpeg and psutil, then run `python lab/check.py`. The first setup downloads several GB of public weights. [models.py](models.py) pins the revisions and verifies the Clipstral and ONNX files. The Mistral loader executes the downloaded model code locally. Check model terms before redistribution.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
.venv/bin/python -m pip install -r lab/requirements.txt
.venv/bin/python lab/models.py
```

The recorded run is included under [out](out/). Run `.venv/bin/python lab/check.py` to verify its results or `.venv/bin/python bundle.py` to rebuild the HTML. Neither command needs the model cache. For browser checks install the Playwright Core dependency from the project root and run `CHROME_EXECUTABLE=/path/to/chromium node lab/test.mjs`.

To replace the measurements with a new local run, use the following order. The separation score uses the original clean narration from the film project. Timing will vary. The companion video presents the original measurements.

```bash
source .venv/bin/activate
python lab/speech.py
python lab/vision.py
python lab/fuse.py
python lab/route.py
node lab/handoff.mjs
python lab/judge.py
python lab/latency.py
python lab/separate.py
python lab/physics.py
python lab/prepare-media.py
python bundle.py
python lab/check.py
```
