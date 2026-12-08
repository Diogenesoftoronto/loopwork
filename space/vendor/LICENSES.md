# Third-Party Classic Game Engines & Assets in `space/vendor/`

1. **`doom.wasm` (1993 DOOM Engine + Shareware Episode 1 `doom1.wad`)**
   - **Engine Source:** id Software `linuxdoom-1.10` (released under **GNU GPL v2.0**), compiled to standalone WebAssembly (`wasm32`) with musl libc by Cornelius Diekmann ([`diekmann/wasm-fizzbuzz`](https://github.com/diekmann/wasm-fizzbuzz/tree/main/doom)).
   - **Game Data (`doom1.wad` v1.9 Shareware):** Unmodified shareware Episode 1 (*Knee-Deep in the Dead*), redistributed verbatim free of charge for non-commercial academic/research demonstration under id Software's original Doom Shareware distribution terms.

2. **`chess.min.js` (`chess.js` v0.10.3)**
   - **Author:** Jeff Hlywa ([`jhlywa/chess.js`](https://github.com/jhlywa/chess.js))
   - **License:** **BSD-2-Clause** License.

3. **`underrun/` (*UNDERRUN* 3D WebGL Twin-Stick Cyber-Dungeon Shooter — `itch.io` / `js13kGames`)**
   - **Author:** Dominic Szablewski ([`phoboslab/underrun`](https://github.com/phoboslab/underrun)), music by Andreas Lösch.
   - **License:** **MIT License** (see `space/vendor/underrun/LICENSE.md`; unmodified debug source + 4 level/sprite PNGs, 50.0 KB total).

4. **`quake3/ioquake3.js` (Quake III Arena Engine — `ioquake3` Emscripten WebGL Port)**
   - **Engine Source:** id Software Quake III Arena `ioquake3` engine (released under **GNU GPL v2.0**), compiled to JavaScript/WebGL via Emscripten by Anthony Pesch ([`inolen/quakejs`](https://github.com/inolen/quakejs), MIT wrapper + GPLv2 `ioq3` engine).
   - **Game Data (`pak0.pk3` / `pak8.pk3`):** Not committed to git (exceeds 10 MB per-file repo hygiene cap); dynamically streamed from local `build/q3ademo/` + `build/q3patch/` via `/assets/manifest.json` when running `uv run loopwork space`.
