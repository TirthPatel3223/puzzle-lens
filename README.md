<div align="center">

# Puzzle Lens

**Photograph a scrambled twisty puzzle. Check it in 3D. Follow the solution move by move.**

[![TypeScript](https://img.shields.io/badge/TypeScript-three.js-3178C6?logo=typescript&logoColor=white)](https://threejs.org/)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![No server](https://img.shields.io/badge/runs-in%20the%20browser-0b7a75)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<br>

<img src="docs/images/tangram-demo.gif" alt="Six photos of a scrambled Tangram Cube Extreme are read, checked on the 3D model, and solved move by move" width="880">

<sub>Six rendered photos of a scrambled Tangram Cube Extreme: read in about a second, checked on the 3D model, then solved move by move.</sub>

</div>

Take six photos of a scrambled puzzle, one per face, in any order and any way up. Puzzle Lens reads every sticker with neural networks trained only on synthetic renders. It works out which photo shows which face and snaps the readings to the most likely *legal* state. You can check the result on an exact 3D model of the puzzle, and a hierarchical subgroup solver then plays a verified solution back in 3D.

Everything runs in the browser, on the visitor's own device: the app (TypeScript + three.js) reads the photos (the networks on ONNX Runtime Web, the decoders in TypeScript) and solves the puzzle (the ladder solvers' exact tables and Q-networks, exported from Cube_Solving_Pipeline). The built app is static files: no server.

This branch, `production`, is the website. The local version, with a Python server, and the tools that make and publish this site's networks and solver files, are on branch [`slim-app`](../../tree/slim-app). See [Branches](#branches-keep-all-four) for what every branch is for.

## Branches: keep all four

This repository has four branches. Each holds something the others do not, so **do not delete any of them**.

| Branch | What it holds | Used for | If it were deleted |
|---|---|---|---|
| [`production`](../../tree/production) | The website: the browser app only (`web/`), no Python. Vercel deploys it to [puzzle-lens.vercel.app](https://puzzle-lens.vercel.app). | The live site | Vercel would have nothing to build, and the site could not be updated. |
| [`slim-app`](../../tree/slim-app) | The same app with a local Python server (FastAPI, PyTorch). It also holds the tools that make and publish the website's networks and solver files (`tools/export_onnx.py`, `quantize_onnx.py`, `export_solver.py`, `release_assets.py`) and the web tests' fixtures. | Running the app locally; new networks for the site after retraining | New networks could no longer be made or published for the site. |
| [`full-version`](../../tree/full-version) | The research pipeline: the synthetic photo studio, dataset rendering, and the training, evaluation and ladder import scripts. | Retraining | Its commits would survive in the other branches' history, but nothing would point to the training code any more. |
| [`main`](../../tree/main) | The unified app that `slim-app` and `production` both grew from. It is GitHub's default branch. | The repository's front page | GitHub would need a different default branch. |

The history runs `full-version` → `main` → `slim-app` and `production`.

### How the networks and solver files reach the website

They are about 300 MB, so no branch keeps them in git. They are made and published from `slim-app`:

1. **Train.** Train the scanner networks with `full-version`, then copy the checkpoints into `data/checkpoints/` on `slim-app`. The solvers' Q-networks come from the separate Cube_Solving_Pipeline project (its `data/qrung/`).
2. **Export** (on `slim-app`). `export_onnx.py`, `quantize_onnx.py` and `export_solver.py` write the files straight into a `production` checkout's `web/public/models/` and `web/public/solver/`.
3. **Publish** (on `slim-app`). Run `python tools/release_assets.py --web <production checkout>/web --upload`. It uploads the files to two places:
   - the Hugging Face repository [`TirthPatel3223/puzzle-lens-assets`](https://huggingface.co/TirthPatel3223/puzzle-lens-assets), which visitors' browsers download from;
   - a GitHub release `assets-<date>` of this repository, the backup that `npm run assets` on `production` downloads for local builds and the Docker test.

   Then it downloads every file back from Hugging Face and checks it. Last, it writes `web/assets.json`, with every file's size and SHA-256 and `"cdn"`, the Hugging Face commit it made.
4. **Deploy** (on `production`). Commit `web/assets.json` and push. Vercel builds the site. A visitor's browser downloads a puzzle's files from that Hugging Face commit when they press *Download the networks*.

Keep the Hugging Face repository and the GitHub releases too. The deployed site reads its files from the Hugging Face commit named in `web/assets.json`, and older `assets.json` files name older releases.

## Supported puzzles

| Puzzle | States | Vision | Solver |
|---|---|---|---|
| **Maltese Gear Cube** (Meffert's) | ≈ 4.5 × 10⁵⁸ | Trained: **99.5%** of synthetic scans exactly right | Ladder solver: about 470 quarter turns in about 10–15 s |
| **Tangram Cube Extreme** (DaYan) | 4.75 × 10²⁸ | Trained (v1, experimental): about 67% of synthetic scans exactly right; mistakes can be fixed by hand in the app | Ladder solver: about 90 moves in about 1–2 s |
| **Curvy Copter Plus** (Meffert's) | jumbles: over 10¹⁰ shapes | Trained (v1, experimental): about 74% of synthetic scans exactly right (81% cube-shaped, 72% jumbled) | Shape walk + ladder: about 150–230 moves in a few seconds |
| **Megaminx** | ≈ 1.0 × 10⁶⁸ | Trained (v1, synthetic only): about 92% of synthetic twelve-photo scans exactly right, in any colour scheme | Ladder solver (an exact table, then three Q-network rungs): about 90–105 face turns in about 3 s |

The Tangram Cube Extreme changes shape as you turn it, and the Curvy Copter Plus jumbles. The scanner reads both in any shape.

## Contents

- [Branches: keep all four](#branches-keep-all-four)
- [How it works](#how-it-works)
- [Highlights](#highlights)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Under the hood: Maltese Gear Cube](#under-the-hood-maltese-gear-cube)
- [Under the hood: Tangram Cube Extreme](#under-the-hood-tangram-cube-extreme)
- [Under the hood: Curvy Copter Plus](#under-the-hood-curvy-copter-plus)
- [Under the hood: Megaminx](#under-the-hood-megaminx)
- [Results](#results)
- [The local version](#the-local-version)
- [Training](#training)
- [Development](#development)
- [Repository layout](#repository-layout)
- [Adding a puzzle](#adding-a-puzzle)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

---

## How it works

![The pipeline: six photos, find the face, flatten and cut, read stickers, fit the photos together, decode to the most likely legal state, check in 3D, solve, follow along](docs/images/pipeline.svg)

**The 3D engines are the ground truth.** The 3D simulator's engines rendered the training photos (so every label is exact) and produced the sticker layouts the scanner reads and the 3D meshes the app shows (`shared/`). The browser replays every solution on the same engines before you see it.

## Highlights

- **Photos in any order, any way up.** Every corner piece shows on three photos, and only one arrangement of the photos makes all of them real pieces. The scanner searches every arrangement and keeps the one that decodes best.
- **Only legal states come out.** The decoder assigns pieces to slots (Hungarian algorithm), then repairs the puzzle's invariants at the lowest cost. For the Tangram, an exact reachability test on the move group (Schreier–Sims) decides legality. Where the decoder overrules the camera, the app marks the sticker.
- **Trained on synthetic photos only.** The datasets were rendered in Chrome by the real 3D model, with random lighting, camera poses, sticker shades, backgrounds and hands; augmentations added what real cameras do (white balance, blur, noise, JPEG artefacts). See [Training](#training).
- **Webcam auto-capture.** The networks check the live picture about four times a second. When a new face is held steady and read confidently, the photo is taken automatically.
- **Unusual sticker colours are detected on every scan.** Some cubes put their colours in other places than the model does (a DaYan Tangram has red and orange swapped, and green and blue). The scanner works out each cube's colour layout from its photos, while the solver keeps working in the model's colours.
- **Every solution is verified.** It is replayed on the solver's own tables, then on the scanner's model of the puzzle (the Curvy Copter Plus: on the solver's legality oracle), and again on the 3D engine in the browser.

---

## Quick start

**Prerequisites:** Node.js 20.19+.

```bash
git clone https://github.com/TirthPatel3223/puzzle-lens.git
cd puzzle-lens/web
npm install
```

**Get the networks and solvers.** They are about 300 MB, so they are not in git: the vision networks go in `web/public/models/<puzzle>/` (`locator.onnx`, `reader.onnx`, `reader.int8.onnx`) and the solvers in `web/public/solver/<puzzle id>/`. They are published as a GitHub release, and `web/assets.json` names it (its tag, and every file's size and SHA-256):

```bash
npm run assets               # download what is missing or different, and check every file
npm run assets -- --check    # only check
```

The deployed site does not serve these files itself. Visitors download them from the Hugging Face repository [`TirthPatel3223/puzzle-lens-assets`](https://huggingface.co/TirthPatel3223/puzzle-lens-assets), at the commit that `"cdn"` in `web/assets.json` names (see *What runs where* below). So Vercel only runs `npm run build`. The Docker `site` image still runs `npm run assets`, so that `?cdn=0` can test the site's own copies.

**Make new ones** (after retraining): they are made from the trained checkpoints and ladders on branch [`slim-app`](../../tree/slim-app), with its tools writing straight into this checkout, and then published (see [How the networks and solver files reach the website](#how-the-networks-and-solver-files-reach-the-website)):

```bash
# in a checkout of branch slim-app, with its data/ (see its README)
pip install -e ".[export]"
python tools/export_onnx.py --out <this checkout>/web/public/models
python tools/quantize_onnx.py --out <this checkout>/web/public/models     # 8-bit readers for computers without WebGPU
python tools/export_solver.py --pipeline ../Cube_Solving_Pipeline --out <this checkout>/web/public/solver
gh auth login; hf auth login                                                # once
python tools/release_assets.py --web <this checkout>/web --upload          # Hugging Face + a GitHub release, checked; writes web/assets.json
```

Then commit the new `web/assets.json` here and push: Vercel deploys it. A release's files never change, so going back is checking out an older `web/assets.json`.

`export_solver.py` packs each ladder (each rung's moves and exact tables) with Cube_Solving_Pipeline's browser networks (`data/qrung/.../onnx`: one Q-and-V network per learned rung; the Curvy Copter Plus's shape network and legality oracle). It checks every rung against the pipeline's own (the networks were trained on them), walks every exact table from sample states, and checks the Curvy oracle against the solver's facts.

**Run it:**

```bash
npm run dev                        # http://localhost:5173, with hot reload
npm run build && npm run preview   # the built site (web/dist)
```

**Try it as deployed, in Docker** (Docker Desktop, or Docker in WSL):

```bash
docker compose up --build site                      # http://localhost:8080: built like Vercel builds it, served like a static host
docker compose run --rm --build browser             # headless Chromium visits it and times every puzzle (docker/out/report-*.json)
SCANS_DIR=../data/real docker compose run --rm browser             # also reads real scans' photos (mounted read-only)
BROWSER_CPUS=2 BROWSER_MEMORY=3g docker compose run --rm browser   # as a slower computer (it reports 2 cores too)
```

The `site` container runs `npm ci`, `npm run assets` and `npm run build` on this working tree (your `web/public/models` and `web/public/solver` are used when they match `web/assets.json`) and serves `web/dist` with nginx, set up like `web/vercel.json`: the isolation headers on every file, hashed assets cached for good, text compressed, and a missing file a plain 404. The `browser` container is Playwright's Chromium. It opens the site through a relay on `localhost`, so the page is a secure context like the deployed https site: Cache Storage, `crypto.subtle` and the isolation headers all work, which plain `http://site` would not allow. For each puzzle it presses *Download the networks*, then types a scrambled state, checks and solves it, first with an empty cache and then again (`REPEAT`), and reports the load, check and solve times, the megabytes downloaded and any console errors. It has no GPU, so it runs as a computer without WebGPU does (WebAssembly only). Without Docker, the same visitor runs in your own Chrome: `cd web/e2e && npm install && SITE_URL=http://localhost:4173 BROWSER_CHANNEL=chrome node smoke.mjs` against `npm run preview`. Measured times, with and without the isolation headers, are in [docs/performance.md](docs/performance.md).

**Deploy:** `web/dist` is static files: put it on any static host (the networks and solver files come from Hugging Face). Serve it with the headers `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, or WebAssembly runs on one thread (several times slower). On Vercel, `web/vercel.json` sets them (make `web` the project's root directory). GitHub Pages cannot send headers, so there the solvers and the networks on WebAssembly run on one thread.

**What runs where.** Everything runs in the browser, on the visitor's own device, in a Web Worker: photos, the live webcam check, the scan, the legality check, the 3D model, and solving. The vision networks run on ONNX Runtime Web (on the GPU with WebGPU where the browser has it, otherwise on WebAssembly with up to 4 threads and the 8-bit readers). The solvers run on WebAssembly: each ladder rung is an exact table (a byte per state, by the state's rank) or a Q* search guided by its 8-bit Q-network (`?qnet=fp32` for the float ones). Every solution is replayed on the solver's own tables, on the scanner's model of the puzzle (the Curvy Copter Plus: move by move on its legality oracle) and on the 3D engine before you see it.

**Each puzzle's files are downloaded only when the visitor asks.** A puzzle's page has a *Download the networks* button and a progress bar. It downloads the scanner's networks for that device (the full reader with WebGPU, the 8-bit one without) and that puzzle's solver: with WebGPU 85 MB for the Maltese Gear Cube, 53 MB for the Tangram Cube Extreme, 60 MB for the Curvy Copter Plus and 56 MB for the Megaminx (without it: 68, 41, 49 and 45 MB). Photos, the webcam and typed states unlock once the networks have started. The files download all at once, the large ones in 4 MB pieces, six requests at a time. Each one is checked against its SHA-256 in `web/assets.json` and kept in the browser's Cache Storage, so a returning visitor downloads nothing and sees no button. Other puzzles' files are never fetched. The code is in `web/src/local/files.ts`.

The files come from `"cdn"` in `web/assets.json`: a commit of the Hugging Face repository `TirthPatel3223/puzzle-lens-assets`, laid out like `web/public`. A pinned commit never changes, and each file is checked against its SHA-256 anyway. Any host works if it sends `Access-Control-Allow-Origin`; without it, the isolated page cannot read the files. Without `"cdn"`, or with `?cdn=0`, the files come from the site itself. Vercel serves files this large slowly (about 0.2–0.3 MB/s measured from Chrome), while from Hugging Face the Maltese Gear Cube's 85 MB downloaded and started in under 9 s.

**How fast.** A scan takes about 1 s after *Read the puzzle* (measured in Chrome on a laptop's integrated GPU: Maltese 1.0 s, Tangram 0.8 s, Curvy 1.4 s; it was 20–46 s). Each photo is read once, with one look, as soon as its face is found, so most of the work is done while the other photos come in. Only when that answer is not legal and clear (a margin under 10 nats) are the photos read again with every look (3 to 5, nudged and averaged), which gives exactly the old answer. On the CPU (`?ep=wasm`, or no WebGPU) the networks take about 4× longer; `?int8=0` uses the float readers there, `?threads=N` sets the threads.

**How fast a solve is** (Chrome, WebAssembly, 4 threads, 8-bit Q-networks): Maltese about 10–15 s, Tangram about 1–2 s, Curvy a second or two (its shape walk is already done when a jumbled scan is checked), Megaminx about 3 s.

Choose the puzzle in the drop-down at the top of the side panel (or open `?puzzle=tangram-cube-extreme`).

**What works without them:**

| Missing | Still works |
|---|---|
| Networks | Typing in a known state, the legality check, the 3D model, solving |
| Solvers (`web/public/solver`) | Scanning and checking (a jumbled Curvy Copter Plus stays unverified: its check is the solver's shape walk) |

---

## Using the app

Pick the puzzle in the drop-down at the top of the side panel. Then there are three steps: **Photos → Check → Solve**.

### 1. Photos

<img src="docs/images/maltese-photos.png" alt="The Photos step with six photos of a Maltese Gear Cube, each face outlined where the network found it" width="880">

<sub>Six rendered photos from the evaluation set, uploaded in shuffled order. Each face is outlined where the network found it.</sub>

- **One photo of each face** (six; twelve for the Megaminx), uploaded or taken with the webcam, in any order and any way up.
- **Square-on, filling most of the frame**, with the face's edges in view. Hold the cube or set it on a table, and keep your fingers off the face's edges.
- **Even light**, without strong glare on the stickers.
- **Webcam mode** has a square guide, a focus meter and <kbd>Space</kbd> to capture. The preview is mirrored for a front camera (**Mirror** flips it); the saved photos never are.
- **Auto-capture:** the guide turns **green** when the networks find one new face that fills the square, holds steady and is read confidently. The photo is taken on the second green check in a row (about half a second; the second check makes sure the cube has stopped). Otherwise the guide turns **red** and shows the reason. The thresholds are in `web/src/photos.ts`.

Or **type in a state** you already have: the Maltese solver's 144-entry array, Tangram moves from solved, a Curvy Copter Plus pose list, or Megaminx moves from solved (or the 132 colours the Check step copies).

### 2. Check

Each face is shown as a card: the photo, flattened and turned upright, with a marker on every sticker in the colour the scanner chose.

<img src="docs/images/maltese-check.png" alt="The Check step: each photo flattened, with a ring on every sticker and gear, next to the rebuilt 3D model" width="880">

| Mark | Meaning |
|---|---|
| plain ring | the decoded colour |
| dashed amber circle | the scanner was unsure (under 90%); worth a look |
| purple dot | the decoder overruled the camera to make the puzzle legal |
| blue dot | you changed it |
| red circle | part of a problem that makes the puzzle impossible |
| diamond | a sticker tilted out of the face (Tangram, Curvy Copter Plus) |
| white line on a gear | where its long teeth point (Maltese) |

**Click any marker to fix it.** The editor shows a zoomed crop, what the camera read and how sure it was, and the colour choices (and *no sticker*, where there may be none). For gears it also shows the four tooth directions.

The **3D model** rebuilds on every change. The **legality check** explains each problem in words and circles the stickers involved. Once the state is legal you can solve it or copy the state. *Undo my changes* puts back what the scanner read.

### 3. Solve

<img src="docs/images/maltese-solve.png" alt="The Solve step: the next move in large type and in words, animated on the 3D model with the turning layer highlighted" width="880">

- The app tells you **how to hold the puzzle**, and labels the faces or parts the moves turn on the model.
- Each move is shown large, in notation and in words (*"Left (purple) face: 3 quarter turns counterclockwise"*). It is animated on the model, with the layer that turns next highlighted.
- **Keys:** <kbd>→</kbd> or <kbd>Space</kbd> for the next move, <kbd>←</kbd> to go back, <kbd>P</kbd> to play or pause, <kbd>Home</kbd>/<kbd>End</kbd> to jump. There is also a speed slider, a clickable move list, and *Copy the moves*.

<details>
<summary><b>Maltese Gear Cube notation</b></summary>

Hold the cube **blue on top, yellow in front, purple on the left**. The white-green-red corner (back, bottom, right) then never moves. `U`, `L` and `F` are the top, left and front faces. `′` means counterclockwise, and a number repeats the quarter turn: `L'3` is three counterclockwise quarter turns.

</details>

<details>
<summary><b>Tangram Cube Extreme notation</b></summary>

The app uses the simulator's notation (`U U2 U3 U2' U' D … F R L`). `U` and `D` are 60° steps of a corner layer, and `F`, `R` and `L` are 180° edge flips. Each move is named after a piece that never leaves its place, so you can follow a solution whatever shape the puzzle is in:

| Move | Where it is on the puzzle |
|---|---|
| U | the orange-yellow-green corner |
| D | the red-white-blue corner |
| F | the edge with the orange-white middle piece |
| R | the edge with the yellow-blue middle piece |
| L | the edge with the red-green middle piece |

These are the model's colours. For a cube stickered another way, the app gives them in that cube's colours (on a DaYan cube, the `U` corner is red-yellow-blue).

</details>

<details>
<summary><b>Curvy Copter Plus notation</b></summary>

The app uses the TwistyPuzzles forum notation for jumbling copters, as the 3D simulator does. Hold the puzzle **white on top, green in front**. Each of the 12 edges is named by the two faces it lies between (`UF`, `UR`, … `DL`), and the edge pieces never leave their places, however jumbled the puzzle is, so the names always find the right edge.

| Move | Turn |
|---|---|
| `UF` | that edge half a turn (180°) |
| `UF+` | that edge clockwise, seen from outside looking at the edge, to its next stop (70.5° or 109.5°, where other cuts line up) |
| `UF-` | the same, anticlockwise |

A solution starts with the moves that bring a jumbled puzzle back to the cube shape, then solves the cube shape with half turns and jumbling loops that come back flush.

</details>

<details>
<summary><b>Megaminx notation</b></summary>

Hold the puzzle **white on top, green in front**. The centres never move, so the faces keep their names: `U` top, `F` front, `R` and `L` either side of it, `BR` and `BL` at the back; `D` the bottom, with `DR`, `DL`, `DBR`, `DBL` and `B` around it (the 3D simulator's names).

| Move | Turn |
|---|---|
| `R` | that face a fifth of a turn (72°) clockwise, looking at it |
| `R'` | the same, counterclockwise |
| `R2`, `R2'` | two fifths (144°) |

The app names each face by its colour too, in your puzzle's colours.

</details>

---

## Under the hood: Maltese Gear Cube

| Stage | What happens | Where |
|---|---|---|
| Find the face | `FaceLocator`: a heatmap network for the four face corners. It looks at the whole photo, then again close up. | `web/src/local/maltese/vision.ts`, `web/src/local/vision.ts` |
| Flatten and cut | A homography from the corners, then 13 crops per face (4 stars, 4 gears, 4 edge halves, the centre), each turned to one canonical pose. | `web/src/local/<puzzle>/vision.ts` |
| Read | `SlotReader`: one ResNet trunk with a head per slot type. It outputs probabilities for each cell's colour and for each gear's colour and quarter turn, averaged over 5 slightly shifted crops. | `web/src/local/vision.ts` |
| Fit the photos together | Each photo could be any face, turned 4 ways (120 × 1024 arrangements). A quick score on corner and edge slots picks 24 candidates; those are decoded in full, and the most likely cube wins. | `web/src/local/maltese/vision.ts` (`findArrangement`) |
| Decode | The most likely **legal** cube under those probabilities. Pieces go into slots by Hungarian assignment, then the invariants are repaired at the lowest cost. A repair that would overrule a confident reading is flagged instead. | `web/src/local/maltese/decode.ts` |
| Solve | The state is turned into the solver's frame and mapped to its 144-entry array with a dictionary derived from the move tables. The ladder solver then runs, and each solution is replayed on its simulator. | `web/src/local/solver/`, `shared/maltese/` |

The decoder's invariants are proven from the order of the move group (`tools/derive_invariants.py` in commit `c615d6a`): a visible arrangement can be reached exactly when they hold.

<details>
<summary><b>Frames and conventions</b></summary>

- **Colours** are indices 0–5: white, yellow, green, blue, red, purple, which are the 3D model's U D F B L R faces (white up, green in front). **The solver numbers them differently:** 0 white, 1 yellow, 2 blue, 3 green, 4 purple, 5 red. `shared/maltese/solver_map.json` translates between the two.
- **A scan is described as it was photographed:** photo 1 is its F face, with that photo's top edge up. The decoder turns it to the **solver's frame**: the white-green-red corner at home, blue up, yellow in front, purple on the left. The solver's U, L, F are the model's B, R, D.
- **A face is a 4×4 grid of cells** (rows down, columns right, seen from outside) plus 4 gears. See `web/src/local/maltese/layout.ts`.

</details>

## Under the hood: Tangram Cube Extreme

A 60° corner turn tilts pieces out of the cube's outline, so the puzzle changes shape. The scanner reads it in any shape.

<p>
  <img src="docs/images/tangram-check.png" alt="Tangram Check step: circles mark flat stickers, diamonds mark stickers tilted out of the face" width="49%">
  <img src="docs/images/tangram-solve.png" alt="Tangram Solve step: a flip of the red-green edge, highlighted on the 3D model" width="49%">
</p>

| Stage | What happens | Where |
|---|---|---|
| Positions | Every sticker is always in one of **120 positions** (a centre and a normal): 66 on the cube and 54 tilted out. An observation is one value per position: colour 0–5, or 6 for none. | `shared/tangram/layout.json` |
| Find the face | `CornerLocator`: heatmaps for the four corners in the face's own order, with the turning corner third, so it also tells which way up the photo is. | `web/src/local/tangram/vision.ts` |
| Cut | The camera pose comes from the four corners (IPPE). Each of the face's 29 positions is cut out as a square in its own sticker's plane, so a tilted sticker looks like a flat one. | `web/src/local/<puzzle>/vision.ts` |
| Read | `PositionReader`: a ResNet trunk per crop plus a context network for the lighting. It reads 8 classes per position: six colours, **empty** and **hidden** (a sticker is there but something blocks the view). | `web/src/local/vision.ts` |
| Fit the photos together | All 720 ways to assign the photos to faces are tried, for the usual colours and then for every other colour layout. Six fit equally well (the puzzle's symmetries), but **only one is reachable** with the core fixed. If no answer is clear, the other colour layouts are checked first (a DaYan cube is not a wrongly turned photo), and only then each photo turned, in case the locator took the wrong corner. | `web/src/local/tangram/vision.ts` |
| Decode | Each piece fills one of **45 cells**; a linear assignment places them. An exact reachability test on the move group's stabiliser chain (Schreier–Sims: 0.6 s to build once, 0.65 ms per test) follows. If needed, the cheapest single or double change that makes the state reachable is applied. | `web/src/local/tangram/decode.ts`, `shared/tangram/chain.json` |
| Solve | The solver's move tables are stored over this repository's 120 positions (`shared/tangram/solver_tables.json`, checked against the solver when they were exported), so a state goes straight in; every solution is replayed on those tables and on the scanner's model. | `web/src/local/solver/` |

<details>
<summary><b>Why six face-on photos (and never corner-on)</b></summary>

A *face* is a side of the middle layer, which never changes shape. Every face always shows some flat stickers to square the camera to, and has a **turning corner** (one of the two three-coloured corner pieces, which only ever twist in place). Looking straight at a turning corner, a sticker that a 60° turn has tilted out looks exactly like the flat sticker in its place. This was measured on the 3D model before any training:

| Photos | Look-alike pairs told apart | Pieces hidden from every photo (60 scrambles) |
|---|---|---|
| 2, straight at the turning corners | 2 of 12 (10 pairs overlap 98–100%) | 39 of 60 scrambles had one |
| **6, face-on** | **12 of 12** (no overlap) | **none** |
| 6, face-on but 15° off square | 12 of 12 (at most 28% overlap) | none |

Face-on, every sticker on the cube's outline is seen flat in one photo, and every tilted sticker is seen at 48° in two photos.

</details>

<details>
<summary><b>Cubes stickered another way</b></summary>

Not every cube carries its colours where the model does. A **DaYan Tangram Cube Extreme** has turning corners in **red-yellow-blue** and **orange-white-green**, where the model has orange-yellow-green and red-white-blue. Every sticker is the model's colour with orange↔red and green↔blue swapped. Other cubes may be mirror images, or have different colours opposite each other.

- **One permutation describes it**, the cube's *colour layout*: `paint[c]` is the colour the cube shows where the model shows colour `c` (`web/src/local/colours.ts`). The networks read the colours they see. The decoder and the solver stay in the model's colours, so the solver needs nothing new. The app displays everything in the cube's own colours (`web/src/palette.ts`).
- **It is worked out on every scan.** Each layout class is tried with every face assignment: 120 classes for the Tangram (720 permutations up to 6 symmetries), and 30 for the Maltese, whose decoder already absorbs whole-cube turns. For the Tangram, all 86,400 combinations take 0.5 s (`web/src/local/tangram/vision.ts`).
- **A usual cube is never relabelled because of a poor photo.** The usual scheme is decoded first. Another layout is accepted only if its answer is legal, clear-cut (margin ≥ 10 nats), and better than the usual one by a prior plus 10 nats. The prior is 12 for a rearrangement like the DaYan's and 16 for a mirror image or different opposite pairs. A layout that falls short is only offered as a suggestion.
- **On the Check step**, one line says so ("Your cube is stickered differently from the usual: orange and red swapped; green and blue swapped"), with *Not right? Change the colours* to re-read the photos with another layout.

Measured on 300 rendered scans (the v1 networks' readings; no retries):

| | Before layout detection | With layout detection |
|---|---|---|
| Usual cubes, exactly right | 67.3% | 67.3% (same answer on every scan; never another layout) |
| Cubes stickered another way, exactly right | 3.3% | 65.3% (rearranged 71%, mirrored 62%, other pairs 63%) |
| A camera that makes red look orange | 62.7% | 62.7% (2 of 300 already-wrong scans get a wrong layout) |
| Three real DaYan webcam scans | doubtful (margins −9, 3, −4.5) | DaYan layout, legal, margins 16, 20, 22 |

</details>

## Under the hood: Curvy Copter Plus

A Helicopter Cube with curved cuts (cones tilted 32°) whose X-pieces are split into petals and small triangles. Turning an edge part way lines other cuts up, so pieces cross into other orbits and stick out: the puzzle **jumbles**, and its shapes are too many to list (over 10¹⁰). The scanner reads it in any shape.

| Stage | What happens | Where |
|---|---|---|
| Poses | The solver's state is a **pose per piece**: a kind (edge, corner, petal, triangle) at an exact orientation, 696 in all (rotation matrices in multiples of 1/729). Two placements **conflict** when their pieces would overlap (4,584 pairs). | `shared/curvy/layout.json` |
| Positions | Every sticker of every pose lies in one of **696 positions**: 96 on the cube, 600 tilted 22–48° out of it by jumbles. An observation is one value per position (colour or none). | `shared/curvy/layout.json` |
| Find the face | `MidpointLocator`: one heatmap with the face's four **edge midpoints**. An edge piece only spins about its own axis, so those points never move, however jumbled the puzzle is. They make a square, so the photo's way up is left open. | `web/src/local/curvy/vision.ts` |
| Cut | The camera pose from the four midpoints (IPPE). Each of the face's 160 positions (those within 53° of facing the camera) is cut out in its own sticker's plane. Every cube rotation maps the positions onto themselves, so every face, any way up, shows the same 160. | `web/src/local/<puzzle>/vision.ts` |
| Read | `PositionReader`: a ResNet trunk per crop plus a context network, 8 classes (six colours, empty, hidden). | `web/src/local/vision.ts` |
| Fit the photos together | Edge pieces never leave their slots and each has its own two colours, so each photo is scored against every face and quarter turn by its edges. For faces whose edges a jumble has turned away, the ways up are ranked by a fast bound on the whole likelihood. The best few are decoded in full. Colour layouts work as for the other puzzles. | `web/src/local/curvy/vision.ts` |
| Decode | The most likely state is an **integer program**: every piece in one pose of its kind, no two in one placement or in conflicting ones (HiGHS, about 0.2 s). Cube-shaped states must have their corner twists add up, which is the only condition left: edge flips and any arrangement of the corners, petals and triangles all occur. | `web/src/local/curvy/decode.ts` |
| Check and solve | The solver from Cube_Solving_Pipeline: a legality oracle that decides every move the way the 3D engine does, a learned **shape rung** that walks a jumbled puzzle back to the cube shape (which also proves the shape reachable), and a ladder for the cube shape. Every move is checked on the oracle and again on the browser's 3D engine. | `web/src/local/solver/curvy.ts`, `web/src/local/solver/ladder.ts` |

<details>
<summary><b>Small triangles twisted in place</b></summary>

A small triangle can turn a third of a turn in its own slot. It then tilts 27° out of the face and stands about 4 mm proud, while everything else stays cube-shaped. It is the closest look-alike on the puzzle (its sticker's centre moves only 1.6 mm), and it changes the solve. Each slot has two twisted poses (48 in all), and they are positions of their own, so the reader reads them like any other position: a colour where the sticker is, nothing where it is not.

A twisted triangle counts like a corner twist. Measured with the solver's shape walk: one twisted triangle on its own cannot be reached, but it can when a corner is turned the other way, or when other triangles (on the same face or any other) balance it. The decoder checks this rule for cube-shaped and near-cube states. If the rule fails, it fixes the reading by twisting or untwisting one piece, the cheapest one.

The training set has a targeted part of these states (`--states-mix twisted=1`): 15,000 photos of cube-shaped states, in any colours, with 1 to 4 triangles twisted on one face or several. Measured on photos and scans the networks were not trained on:

| | before the targeted set | after |
|---|---|---|
| twisted triangles read as twisted, single photos (153) | 98.7% | 100% |
| flat triangles read as flat, single photos (2,892) | 100% | 100% |
| twisted-triangle scans read exactly right (100) | 80% | 79% |

In scans, every flat-or-twisted mistake came with a misread of the whole puzzle (a wrong colour layout or a wrong face order). None was a single triangle read wrong in an otherwise right scan.

</details>

<details>
<summary><b>What six photos cannot see</b></summary>

Measured on 300 rendered scans (73 cube-shaped, the rest jumbled, 20 pieces out of shape on average): in **48%** of them, one to five stickers (mostly one or two) are hidden from all six photos by pieces standing out in front of them. Only one of those scans was cube-shaped. The decoder still places such a piece where the others leave room and gives it the colour the counts leave over, which is often right. The Check step marks it as unsure.

</details>

## Under the hood: Megaminx

A dodecahedron with twelve faces of eleven stickers: 12 centres that never move, 30 edges and 20 corners, 132 stickers in twelve colours.

| Stage | What happens | Where |
|---|---|---|
| Layout | The 3D engine's sticker order, with each face's five corners and five neighbours, and every face turn as a permutation of the 132 stickers. The solver uses the same order (`tools/export_solver.py` checks every move). | `shared/megaminx/layout.json` |
| Find the face | One heatmap with the face's **five corners**, the five strongest peaks, put in picture order. A pentagon looks the same every fifth of a turn, so the photo's way up is left open. | `web/src/local/megaminx/vision.ts` |
| Cut | The camera pose from the five corners (IPPE; a least-squares homography for the context picture). **66 positions** per photo: the face's own 11 stickers and its five neighbours' 55, seen at an angle, each cut out in its own sticker's plane. | `web/src/local/megaminx/vision.ts` |
| Read | `PositionReader`: a ResNet trunk per crop plus a context network, 13 classes (twelve colours, hidden). | `web/src/local/vision.ts` |
| Fit the photos together | The centres never move and each has its own colour, so each photo's six centres say which face it shows, which way up, and the puzzle's colour scheme (any arrangement of the twelve colours). A beam search with each photo in turn taken as the anchor, then the scheme and the faces improved in turn; the best few fits are decoded in full. | `web/src/local/megaminx/vision.ts` |
| Decode | Edges and corners each placed by the Hungarian algorithm, turned their likeliest way, then made legal at the least cost: an even permutation of each, edge flips adding up to 0 mod 2 and corner twists to 0 mod 3. | `web/src/local/megaminx/layout.ts` |
| Solve | Cube_Solving_Pipeline's subgroup ladder (`megaminx-faces/subgroup_m12_45`): an exact table of 194,880 states for the first rung, then three rungs searched by Q* with their 8-bit Q-networks. Each solution is replayed on the solver's tables and on the 3D engine. | `web/src/local/solver/ladder.ts`, `web/src/local/solver/index.ts` |

---

## Results

### Maltese Gear Cube

| Test | Result |
|---|---|
| Synthetic single faces (4,000), corners found by the network | 94.3% of faces read with no mistake; edge stickers 99.1%, stars 99.9%, gear turns 99.97% |
| Synthetic whole scans (400), photos shuffled | **99.5% exactly right** after decoding, 0.23 s per scan |
| Synthetic whole scans (400), fixed order | 98.75% exactly right (69.5% before decoding) |
| First real scan (6 iPhone photos, any order) | Every sticker checked by hand agrees with the photos. The decoder fixed 3 places, and the solver found a 299-move solution. |

### Tangram Cube Extreme (v1 networks)

| Test | Result |
|---|---|
| Locator, synthetic validation set | Photo found the right way up 100%; worst corner within 3% of the face's side on 98.8% of photos |
| Reader, synthetic validation set | Colour 96.7%, empty 99.7%, sticker-or-not 99.0% per position |
| Synthetic whole scans (300), usual colours | 67.3% exactly right, 100% decoded to a legal state |
| Real webcam photos | Red stickers are often read as orange. The decoder recovers some of these, and the v2 retrain targets the rest (see [Roadmap](#roadmap)) |

### Curvy Copter Plus (v1 networks)

Synthetic data only so far. Locator on 4,000 validation pictures: the midpoints are off by 0.72% of their spacing on average (p95 1.47%), and all four are within 3% in 99.8% of pictures. Reader: 99.0% of positions read right. End to end, on 300 rendered six-photo scans (73 cube-shaped, 227 jumbled), about 1.2 s a scan on the GPU:

| | exactly right |
|---|---|
| all scans | 74.0% |
| cube-shaped / jumbled | 80.8% / 71.8% |
| every sticker seen by some photo / some sticker seen by none | 77.7% / 69.9% |
| usual colours / stickered another way | 79.7% / 68.4% |

99.7% decode to a legal state. "Exactly right" counts a state as right even when it is read with the whole puzzle turned, because solving that state solves the puzzle held that way. Most wrong scans are wrong throughout (a wrong colour layout or a wrong face order); the rest have 2 to 10 stickers wrong, mostly petals and small triangles, which the Check step shows as unsure. Reports: `data/reports/curvy_scans_v1ft.json`, `curvy_twisted_*.json` (on the machine that ran them, with branch `slim-app`).

### Megaminx (v1 networks)

Synthetic data only so far. Locator on 4,000 validation pictures: the corners are off by 0.88% of the face's edge on average (p95 1.71%), and all five are within 3% in 99.4% of pictures. Reader: 85.2% of positions read right in single photos (twelve colours, several of them look-alikes: white, cream and gray; yellow and cream; blue and light blue). The twelve photos together are much better than one: every sticker is seen in about three photos, the centres fix the colour scheme, and every piece must be a real piece. End to end, on 300 rendered twelve-photo scans (shuffled, any way up), 1.6 s a scan on the GPU:

| | exactly right |
|---|---|
| all scans | 91.7% |
| usual colours / another colour scheme | 96.5% / 87.3% |

All 300 decode to a legal state, and "exactly right" counts a state read with the whole puzzle turned as right. Of the 25 wrong scans, 14 have yellow and cream swapped throughout: the rendered puzzles draw each colour's shade on its own, so some have a yellow paler than their cream, which no real puzzle does (the next data set keeps the pair in order). The rest have 2 to 3 pieces wrong. After the fit, each pair of colours in the scheme is also tried swapped, and the scan is flagged as doubtful when another reading comes within 10 nats. Reports: `data/reports/megaminx_photos_v1.json`, `megaminx_scans_v1_swaps.json` (on the machine that ran them).

---

## The local version

Branch [`slim-app`](../../tree/slim-app) is the same app with a Python server (FastAPI): it scans with PyTorch and solves with the ladders' original value networks, on a GPU when there is one, which gives somewhat shorter solutions. It also holds the tools that make this site's files (see [Quick start](#quick-start)) and the fixtures the web tests compare against (`tools/make_fixtures.py`, `tools/make_scan_fixtures.py`). The `scanner/…` files named in this code's comments are there.

---

## Training

This version is the app only: scanning, checking and solving. The pipeline that made the networks and the data behind it (the synthetic photo studio, dataset rendering with Playwright, the training and evaluation scripts, the ladder import tools and the solvers' full sources) is in commit [`c615d6a`](../../tree/c615d6a), with its own README section *Training your own models*. Check that commit out to retrain, then copy the new checkpoints into `data/checkpoints/` on branch `slim-app` and export them for this site.

The 3D meshes in `shared/meshes/` were baked from that commit's engines (manifold-3d CSG); re-bake them the same way if an engine's geometry changes.

---

## Development

All from `web/`:

| Command | What it checks |
|---|---|
| `npm run dev` | The app on http://localhost:5173 with hot reload |
| `npm run build` | TypeScript, then the site (`web/dist`) |
| `npm test` | The decoders and image maths against the Python ones (fixtures in `web/tests/fixtures`), and the solvers on random scrambles with onnxruntime-node (needs `web/public/solver`; `SOLVER_N=10` for more) |
| `SCAN_FIXTURES=dir npm test` | Also real scans, photo by photo, against the Python vision (fixtures from `tools/make_scan_fixtures.py dir` on branch `slim-app`; needs the networks in `web/public/models`) |
| `EVAL=1 SCAN_FIXTURES=dir npx vitest run tests/fast_eval.test.ts` | Every real scan through the app's scan: its time, whether one look was enough, and whether the answer is the Python one's (`READER=.../{puzzle}/reader.int8.onnx` for the 8-bit readers) |
| `PROFILE=1 SCAN_FIXTURES=dir npx vitest run tests/profile.test.ts` | Where a scan's time goes: network runs by input shape, and the slowest functions |

Options in the address: `?puzzle=<id>` opens a puzzle, `?ep=wasm` keeps the vision networks off the GPU, `?int8=0` uses the float readers there, `?threads=N` sets the WebAssembly threads, `?qnet=fp32` uses the solvers' float Q-networks.

On an iPhone or iPad the site runs WebAssembly on one thread by default, as if `?ep=wasm&threads=1` were in the address. With WebGPU or threaded WebAssembly, iOS killed the tab as soon as the networks started, and Safari reloaded it with every photo gone. `?ep=webgpu` or `?threads=N` still overrides this, for testing.

---

## Repository layout

```
web/                      Vite + TypeScript + three.js: the site
  src/app.ts              the shell: the puzzle drop-down, the steps, the Driver interface
  src/photos.ts, check.ts, solve.ts, view3d.ts    the three steps and the 3D model, shared by every puzzle
  src/puzzles/            one driver per puzzle: photo guidance, reading a scan, decoding, solving, moves in words
  src/vendor/             the 3D simulator's puzzle engines (state and moves)
  src/local/              everything the app computes, in a Web Worker (worker.ts, services.ts):
    vision.ts, cv.ts        the networks' input and output, the camera pose, crops, resampling
    maltese/, tangram/, curvy/, megaminx/   each puzzle's layout, decoder and scan
    solver/               the solvers: the ladder (exact tables, Q* search), the Curvy legality oracle and shape walk
  assets.json             the GitHub release with the networks and solvers, and each file's checksum
  scripts/fetch-assets.mjs   npm run assets: downloads and checks them
  public/models/, public/solver/   not in git: the networks and solvers (made on branch slim-app, from its release)
  tests/                  vitest, with the Python answers as fixtures
shared/                   sticker layouts, solver tables and baked 3D meshes
docs/images/              the README's pictures
```

## Adding a puzzle

1. **Python side** (branch `slim-app`): the puzzle's scanner and solver in `scanner/<key>/`, and its networks and solver exported for the browser.
2. **Scanner** (`web/src/local/<key>/`): `layout.ts`, `decode.ts`, `vision.ts`, a service in `web/src/local/services.ts`, and its solver in `web/src/local/solver/index.ts`.
3. **Engine** (`web/src/vendor/<key>/`): the puzzle's state and moves from the 3D simulator, and its meshes baked into `shared/meshes/<puzzle-id>.bin`.
4. **App** (`web/src/puzzles/<key>.ts`): a `Driver` (see `web/src/app.ts`), listed in `web/src/main.ts`.

**Decide the camera angles first.** Before you render a dataset, measure on the 3D model which views tell apart every state the reader has to read, as was done for the Tangram's look-alike stickers.

## Roadmap

- [ ] **Tangram: retrain on v2 data** (`--layouts 0.5 --wide-shades`) so the readers tell red from orange on real webcams, and evaluate on real scans.
- [ ] **Maltese: measure on real photos.** About 30 real scans with known states, scored with the evaluation tools in commit `c615d6a`. Targets: 99.8% per sticker, and 95% of scans needing no manual fix. Fine-tune on real scans if needed.
- [ ] **Curvy Copter Plus: real photos.** Collect real scans with known states, score them, and fine-tune on them.
- [ ] **Curvy Copter Plus: stickers no photo sees.** About half of jumbled scans hide one or two stickers from all six photos. An optional extra photo of a corner would close that gap.
- [ ] **Megaminx: v2 data.** Keep look-alike colours in order on each rendered puzzle (yellow more saturated than cream, as on real puzzles), retrain, then collect real twelve-photo scans with known states and fine-tune on them.
- [ ] More puzzles.

## Acknowledgements

- **3D engines** come from [combinatorics-puzzle-simulator](https://github.com/TirthPatel3223/combinatorics-puzzle-simulator) ([try it live](https://tirthpatel3223.github.io/combinatorics-puzzle-simulator/)): the puzzles' state and move code is vendored into `web/src/vendor/`, and the meshes in `shared/meshes/` were baked from its renderers (the Megaminx's by `web/tools/bake-megaminx.gen.ts` on branch `full-version`). Local additions are `MalteseState.fromPoses` and `rotated`, and the whole-cube rotation table in `moves.ts`.
- **Solvers** come from Cube_Solving_Pipeline ([deeprubik-ladder](https://github.com/TirthPatel3223/deeprubik-ladder), commits `d3e5c1b` and, for the Curvy Copter Plus, `71ad76b`). The browser solvers (`web/src/local/solver/`) are ports of its `tools/browser_solver` (Q* search, the Curvy legality oracle and masked shape search), and its Q-and-V networks are the learned rungs; the full sources of the earlier solvers are in commit `c615d6a` under `third_party/`.
- The learned rungs follow the approach of [DeepCubeA](https://www.nature.com/articles/s42256-019-0070-z) (Agostinelli et al., *Solving the Rubik's cube with deep reinforcement learning and search*, 2019).
- Built with [ONNX Runtime Web](https://onnxruntime.ai/), [three.js](https://threejs.org/), [HiGHS](https://highs.dev/) and [Vite](https://vite.dev/); the networks were trained with [PyTorch](https://pytorch.org/), and the training data was rendered with [Playwright](https://playwright.dev/) and the meshes built with [Manifold](https://github.com/elalish/manifold).

The Maltese Gear Cube, the Tangram Cube Extreme, the Curvy Copter Plus (designed by Tom van der Zanden) and the Megaminx are products of their respective makers; this project is not affiliated with them.

## License

[MIT](LICENSE) © 2026 Tirth Patel
