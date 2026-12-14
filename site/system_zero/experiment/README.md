# System Zero playground

[Read the experiment and watch the walkthrough](https://research.notorganic.info/system-zero/) · [Perception lab](https://research.notorganic.info/system-zero/lab/) · [Text playground](https://research.notorganic.info/system-zero/playground/)

[Methods, timing data and local commands](lab/README.md) cover search, the tutor, audio separation and the simulated flight. The [downloadable experiment](https://research.notorganic.info/system-zero/system-zero.zip) contains both demos ready to open offline. From a source checkout, run `python3 bundle.py` in this directory to build them. The demos require no inference endpoints or model downloads.

## Teach the text model

Open the generated `index.html` in a browser. The file contains the app, model, icons and font. It works offline, including from disk.

## Try a lesson

1. In Keating, press **Replay typing**. Notice when the suggested tutor move changes. **Why?** shows the relevant span and a matching example.
2. Press **Teach & test** with the default cue, “my brain is buffering,” labeled **Stuck**. The editor changes to a second, differently worded message. The dashed trace shows the chosen signal before the lesson on that same test message.
3. Use **Teach another** to add a second cue. **Memory** runs the preset tests with all active cues for that app. Open a test to replay it. You can also edit a label, forget a cue or undo the most recent change in this session.
4. Try an original message. Select part of it or edit the phrase field, choose a signal, and press **Teach cue**. Type another message to see whether the lesson transfers. For custom cues the immediate comparison uses the current message if it contains the cue, otherwise the cue alone.
5. Switch to Stich to try email triage. Its cues are separate. Nothing is sent to a tutor, an inbox or a server.

## How it works

- **Representation.** A frozen 96-dimensional table of 27,558 English WordPieces was distilled from the cached unsloth/bge-small-en-v1.5 checkpoint (revision 7382f1122c10708a1faa0bbe548674a14b1ffe7e). The build script for the table runs each token in isolation, centers the CLS vectors, reduces them with PCA and quantizes each row to int8. The browser uses weighted averages and word and bigram overlap. It does not run a contextual transformer.
- **Signals.** The model scans short windows ending at each word. It matches them against seed utterances and combines them with decaying evidence from earlier words. No later word enters a prefix calculation. Editing a message recomputes its trace.
- **Continual learning.** Each correction adds or replaces one labeled example in a bounded, nonparametric kernel regressor. Similar spans vote for their labels. A weak or unrelated match has little or no effect. The encoder weights stay fixed. Each app can hold up to 64 cues. Browser storage holds just the cue text and labels, unencrypted. If storage is unavailable, memory lasts for this tab only. Use synthetic data.
- **Policy.** A fixed demo rule chooses a suggestion when activation reaches 0.32 and beats the runner-up by more than 0.07. The values are uncalibrated. There is no LLM, live account connection or external action.
- **Scope.** This is a small English text prototype. The tests demonstrate behavior on eight hand-authored examples. Repeated vocabulary, negation, low overlap and conflicting cues can cause misses. The retest panel covers only saved preset cues and is not an estimate of general accuracy.

## Development

The source lives in `src/`. Run `python3 bundle.py` to rebuild both HTML files from the included assets. No build dependencies are needed for this step. Run `npm test` for model and prefix tests. For browser tests, install the Playwright Core development dependency and set `CHROME_EXECUTABLE` to a compatible Chromium binary, then run `npm run test:ui`.

To regenerate the included table, use Python with torch, numpy and safetensors and run `python distill.py /path/to/checkpoint` followed by `python3 bundle.py`. The checkpoint directory must contain vocab.txt and model.safetensors. Asset licenses are in `assets/` and the app's **Model details**.

The lesson and its clean voice reference use synthetic Kokoro voices. All learner messages and inbox examples are fictional. The project license covers the experiment code. Third-party asset licenses are included under `assets/`. The large model checkpoints are separate downloads.
