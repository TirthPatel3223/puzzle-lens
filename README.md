<div align="center">

# Puzzle Lens

**Photograph a scrambled twisty puzzle. Check it in 3D. Follow the solution move by move.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![TypeScript](https://img.shields.io/badge/TypeScript-three.js-3178C6?logo=typescript&logoColor=white)](https://threejs.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<br>

<img src="docs/images/tangram-demo.gif" alt="Six photos of a scrambled Tangram Cube Extreme are read, checked on the 3D model, and solved move by move" width="880">

<sub>Six rendered photos of a scrambled Tangram Cube Extreme: read in about a second, checked on the 3D model, then solved move by move.</sub>

</div>

Take six photos of a scrambled puzzle, one per face, in any order and any way up. Puzzle Lens reads every sticker with neural networks trained only on synthetic renders. It works out which photo shows which face and snaps the readings to the most likely *legal* state. You can check the result on an exact 3D model of the puzzle, and a hierarchical subgroup solver then plays a verified solution back in 3D.

Everything runs on your own machine: a small Python server (vision, decoders, solvers) and a browser app (TypeScript + three.js).

This branch, `slim-app`, is the local version. It also makes and publishes the networks and solver files of the website, which is branch [`production`](../../tree/production). See [Branches](#branches-keep-all-four) for what every branch is for.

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
| **Maltese Gear Cube** (Meffert's) | ≈ 4.5 × 10⁵⁸ | Trained: **99.5%** of synthetic scans exactly right | Ladder solver: a verified solution in about 10–20 s |
| **Tangram Cube Extreme** (DaYan) | 4.75 × 10²⁸ | Trained (v1, experimental): about 67% of synthetic scans exactly right; mistakes can be fixed by hand in the app | Ladder solver: about 90 moves in about 5 s |
| **Curvy Copter Plus** (Meffert's) | jumbles: over 10¹⁰ shapes | Trained (v1, experimental): about 74% of synthetic scans exactly right (81% cube-shaped, 72% jumbled) | Shape walk + ladder: about 80–180 moves in 4–10 s |
| **Megaminx** | ≈ 1.0 × 10⁶⁸ | Trained (v1, synthetic only): about 92% of synthetic twelve-photo scans exactly right, in any colour scheme | Ladder solver (an exact table, then three Q-network rungs, on onnxruntime): about 90–105 face turns in about 3 s |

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
- [Results](#results)
- [Command line and HTTP API](#command-line-and-http-api)
- [Training](#training)
- [Development](#development)
- [Repository layout](#repository-layout)
- [Adding a puzzle](#adding-a-puzzle)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

---

## How it works

![The pipeline: six photos, find the face, flatten and cut, read stickers, fit the photos together, decode to the most likely legal state, check in 3D, solve, follow along](docs/images/pipeline.svg)

**The 3D engines are the ground truth.** The 3D simulator's engines rendered the training photos (so every label is exact) and produced the sticker layouts the Python side reads and the 3D meshes the app shows (`shared/`). The browser replays every solution on the same engines before you see it.

## Highlights

- **Photos in any order, any way up.** Every corner piece shows on three photos, and only one arrangement of the photos makes all of them real pieces. The scanner searches every arrangement and keeps the one that decodes best.
- **Only legal states come out.** The decoder assigns pieces to slots (Hungarian algorithm), then repairs the puzzle's invariants at the lowest cost. For the Tangram, an exact reachability test on the move group (Schreier–Sims) decides legality. Where the decoder overrules the camera, the app marks the sticker.
- **Trained on synthetic photos only.** The datasets were rendered in Chrome by the real 3D model, with random lighting, camera poses, sticker shades, backgrounds and hands; augmentations added what real cameras do (white balance, blur, noise, JPEG artefacts). See [Training](#training).
- **Webcam auto-capture.** The networks check the live picture about four times a second. When a new face is held steady and read confidently, the photo is taken automatically.
- **Unusual sticker colours are detected on every scan.** Some cubes put their colours in other places than the model does (a DaYan Tangram has red and orange swapped, and green and blue). The scanner works out each cube's colour layout from its photos, while the solver keeps working in the model's colours.
- **Every solution is verified.** It is replayed on the solver's own tables, then on the scanner's model of the puzzle (the Curvy Copter Plus: on the solver's legality oracle), and again on the 3D engine in the browser.

---

## Quick start

**Prerequisites:** Python 3.10+ and Node.js 20.19+. An NVIDIA GPU with CUDA is recommended; everything also runs on the CPU, with slower solves.

### 1. Install

```bash
git clone https://github.com/TirthPatel3223/puzzle-lens.git
cd puzzle-lens

# PyTorch first: choose the build for your machine at https://pytorch.org/get-started/locally/
pip install torch torchvision
pip install -e ".[test]"
pip install pillow-heif            # optional: read iPhone photos (HEIC)

cd web
npm install
npm run build                      # the app the server shows
cd ..
```

### 2. Get the trained models

The networks and solver ladders are about 1 GB unpacked, so they are not stored in git. They belong in `data/` (or wherever `CUBE_SCANNER_DATA` points).

**Option A: download them** from the [latest release](https://github.com/TirthPatel3223/puzzle-lens/releases/latest):

```bash
curl -LO https://github.com/TirthPatel3223/puzzle-lens/releases/latest/download/checkpoints.zip
curl -LO https://github.com/TirthPatel3223/puzzle-lens/releases/latest/download/ladder-maltese.zip
curl -LO https://github.com/TirthPatel3223/puzzle-lens/releases/latest/download/ladder-tangram.zip

# unpack at the repository root (each archive contains its data/... paths)
python -m zipfile -e checkpoints.zip .
python -m zipfile -e ladder-maltese.zip .
python -m zipfile -e ladder-tangram.zip .
```

> On Windows PowerShell, type `curl.exe` instead of `curl`.

| Archive | Download | Unpacked | Unpacks to |
|---|---|---|---|
| `checkpoints.zip` | 193 MB | ~200 MB | `data/checkpoints/` (Maltese `locator.pt`, `reader.pt`), `data/checkpoints/tangram/` |
| `ladder-maltese.zip` | 290 MB | ~540 MB | `data/ladders/learned_r7/` |
| `ladder-tangram.zip` | 251 MB | ~330 MB | `data/ladders/tangram_extreme/learned_r7/` |

The Megaminx's networks (`data/checkpoints/megaminx/`) are not in the release yet either. Its solver is the website's: put the files of `solver/megaminx/` in `web/public/solver/megaminx/`, from the website's assets (`npm run assets` on branch `production` puts them in that branch's `web/public/solver/`) or with `tools/export_solver.py --puzzle megaminx --out web/public/solver`.

The Curvy Copter Plus's networks (`data/checkpoints/curvy/`) and solver (`data/ladders/curvy_plus/`, about 420 MB) are not in the release yet. Copy them from a machine that has them; `tools/import_ladder.py --puzzle curvy` in commit `c615d6a` assembles the solver from a Cube_Solving_Pipeline checkout.

**Option B: build them yourself** with the training pipeline (see [Training](#training)).

### 3. Run

```bash
python -m scanner serve --open     # http://127.0.0.1:8000
```

The networks load on the first scan (a few seconds) and each solver on its first solve. Add `--warm` to load the solvers at start-up. Choose the puzzle in the drop-down at the top of the side panel (or open `?puzzle=tangram-cube-extreme`).

**What works without the models:**

| Missing | Still works |
|---|---|
| Networks | Typing in a known state, the legality check, the 3D model, solving |
| Solver ladder | Scanning and checking |

---

## Using the app

Pick the puzzle in the drop-down at the top of the side panel. Then there are three steps: **Photos → Check → Solve**.

### 1. Photos

<img src="docs/images/maltese-photos.png" alt="The Photos step with six photos of a Maltese Gear Cube, each face outlined where the network found it" width="880">

<sub>Six rendered photos from the evaluation set, uploaded in shuffled order. Each face is outlined where the network found it.</sub>

- **One photo of each face**, uploaded or taken with the webcam, in any order and any way up.
- **Square-on, filling most of the frame**, with the face's edges in view. Hold the cube or set it on a table, and keep your fingers off the face's edges.
- **Even light**, without strong glare on the stickers.
- **Webcam mode** has a square guide, a focus meter and <kbd>Space</kbd> to capture. The preview is mirrored for a front camera (**Mirror** flips it); the saved photos never are.
- **Auto-capture:** the guide turns **green** when the networks find one new face that fills the square, holds steady and is read confidently. After 3 seconds of green, the photo is taken. Otherwise the guide turns **red** and shows the reason. The thresholds are in `web/src/photos.ts`.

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

---

## Under the hood: Maltese Gear Cube

| Stage | What happens | Where |
|---|---|---|
| Find the face | `FaceLocator`: a heatmap network for the four face corners. It looks at the whole photo, then again close up. | `scanner/maltese/vision.py`, `scanner/vision.py` |
| Flatten and cut | A homography from the corners, then 13 crops per face (4 stars, 4 gears, 4 edge halves, the centre), each turned to one canonical pose. | `scanner/<puzzle>/vision.py` |
| Read | `SlotReader`: one ResNet trunk with a head per slot type. It outputs probabilities for each cell's colour and for each gear's colour and quarter turn, averaged over 5 slightly shifted crops. | `scanner/vision.py` |
| Fit the photos together | Each photo could be any face, turned 4 ways (120 × 1024 arrangements). A quick score on corner and edge slots picks 24 candidates; those are decoded in full, and the most likely cube wins. | `scanner/maltese/vision.py` (`find_arrangement`) |
| Decode | The most likely **legal** cube under those probabilities. Pieces go into slots by Hungarian assignment, then the invariants are repaired at the lowest cost. A repair that would overrule a confident reading is flagged instead. | `scanner/maltese/decode.py` |
| Solve | The state is turned into the solver's frame and mapped to its 144-entry array with a dictionary derived from the move tables. The ladder solver then runs, and each solution is replayed on its simulator. | `scanner/maltese/`, `scanner/ladder.py`, `shared/maltese/` |

The decoder's invariants are proven from the order of the move group (`tools/derive_invariants.py` in commit `c615d6a`): a visible arrangement can be reached exactly when they hold.

<details>
<summary><b>Frames and conventions</b></summary>

- **Colours** are indices 0–5: white, yellow, green, blue, red, purple, which are the 3D model's U D F B L R faces (white up, green in front). **The solver numbers them differently:** 0 white, 1 yellow, 2 blue, 3 green, 4 purple, 5 red. `shared/maltese/solver_map.json` translates between the two.
- **A scan is described as it was photographed:** photo 1 is its F face, with that photo's top edge up. The decoder turns it to the **solver's frame**: the white-green-red corner at home, blue up, yellow in front, purple on the left. The solver's U, L, F are the model's B, R, D.
- **A face is a 4×4 grid of cells** (rows down, columns right, seen from outside) plus 4 gears. See `scanner/maltese/layout.py`.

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
| Find the face | `CornerLocator`: heatmaps for the four corners in the face's own order, with the turning corner third, so it also tells which way up the photo is. | `scanner/tangram/vision.py` |
| Cut | The camera pose comes from the four corners (IPPE). Each of the face's 29 positions is cut out as a square in its own sticker's plane, so a tilted sticker looks like a flat one. | `scanner/<puzzle>/vision.py` |
| Read | `PositionReader`: a ResNet trunk per crop plus a context network for the lighting. It reads 8 classes per position: six colours, **empty** and **hidden** (a sticker is there but something blocks the view). | `scanner/vision.py` |
| Fit the photos together | All 720 ways to assign the photos to faces are tried, for the usual colours and then for every other colour layout. Six fit equally well (the puzzle's symmetries), but **only one is reachable** with the core fixed. | `scanner/tangram/vision.py` |
| Decode | Each piece fills one of **45 cells**; a linear assignment places them. An exact reachability test on the move group's stabiliser chain (Schreier–Sims: 0.6 s to build once, 0.65 ms per test) follows. If needed, the cheapest single or double change that makes the state reachable is applied. | `scanner/tangram/decode.py`, `shared/tangram/chain.npz` |
| Solve | The solver's move tables are stored over this repository's 120 positions (`shared/tangram/solver_tables.json`, checked against the solver when they were exported), so a state goes straight in; every solution is replayed on those tables and on the scanner's model. | `scanner/tangram/__init__.py`, `scanner/ladder.py` |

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

- **One permutation describes it**, the cube's *colour layout*: `paint[c]` is the colour the cube shows where the model shows colour `c` (`scanner/colours.py`). The networks read the colours they see. The decoder and the solver stay in the model's colours, so the solver needs nothing new. The app displays everything in the cube's own colours (`web/src/palette.ts`).
- **It is worked out on every scan.** Each layout class is tried with every face assignment: 120 classes for the Tangram (720 permutations up to 6 symmetries), and 30 for the Maltese, whose decoder already absorbs whole-cube turns. For the Tangram, all 86,400 combinations take 0.5 s (`scanner/tangram/vision.py`).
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
| Find the face | `MidpointLocator`: one heatmap with the face's four **edge midpoints**. An edge piece only spins about its own axis, so those points never move, however jumbled the puzzle is. They make a square, so the photo's way up is left open. | `scanner/curvy/vision.py` |
| Cut | The camera pose from the four midpoints (IPPE). Each of the face's 160 positions (those within 53° of facing the camera) is cut out in its own sticker's plane. Every cube rotation maps the positions onto themselves, so every face, any way up, shows the same 160. | `scanner/<puzzle>/vision.py` |
| Read | `PositionReader`: a ResNet trunk per crop plus a context network, 8 classes (six colours, empty, hidden). | `scanner/vision.py` |
| Fit the photos together | Edge pieces never leave their slots and each has its own two colours, so each photo is scored against every face and quarter turn by its edges. For faces whose edges a jumble has turned away, the ways up are ranked by a fast bound on the whole likelihood. The best few are decoded in full. Colour layouts work as for the other puzzles. | `scanner/curvy/vision.py` |
| Decode | The most likely state is an **integer program**: every piece in one pose of its kind, no two in one placement or in conflicting ones (HiGHS, about 0.2 s). Cube-shaped states must have their corner twists add up, which is the only condition left: edge flips and any arrangement of the corners, petals and triangles all occur. | `scanner/curvy/decode.py` |
| Check and solve | The solver from Cube_Solving_Pipeline: a batched legality oracle that decides every move the way the 3D engine does, a learned **shape rung** that walks a jumbled puzzle back to the cube shape (which also proves the shape reachable), and a ladder for the cube shape. Every move is checked on the oracle and again on the browser's 3D engine. | `scanner/curvy/solver.py`, `scanner/ladder.py` |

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

99.7% decode to a legal state. "Exactly right" counts a state as right even when it is read with the whole puzzle turned, because solving that state solves the puzzle held that way. Most wrong scans are wrong throughout (a wrong colour layout or a wrong face order); the rest have 2 to 10 stickers wrong, mostly petals and small triangles, which the Check step shows as unsure. Reports: `data/reports/curvy_scans_v1ft.json`, `curvy_twisted_*.json`.

### Megaminx (v1 networks)

Synthetic data only so far. Locator on 4,000 validation pictures: the corners are off by 0.88% of the face's edge on average (p95 1.71%), and all five are within 3% in 99.4% of pictures. Reader: 85.2% of positions read right in single photos (twelve colours, several of them look-alikes: white, cream and gray; yellow and cream; blue and light blue). The twelve photos together are much better than one: every sticker is seen in about three photos, the centres fix the colour scheme, and every piece must be a real piece. End to end, on 300 rendered twelve-photo scans (shuffled, any way up), 1.6 s a scan on the GPU:

| | exactly right |
|---|---|
| all scans | 91.7% |
| usual colours / another colour scheme | 96.5% / 87.3% |

All 300 decode to a legal state, and "exactly right" counts a state read with the whole puzzle turned as right. Of the 25 wrong scans, 14 have yellow and cream swapped throughout: the rendered puzzles draw each colour's shade on its own, so some have a yellow paler than their cream, which no real puzzle does (the next data set keeps the pair in order). The rest have 2 to 3 pieces wrong. After the fit, each pair of colours in the scheme is also tried swapped, and the scan is flagged as doubtful when another reading comes within 10 nats. Reports: `data/reports/megaminx_photos_v1.json`, `megaminx_scans_v1_swaps.json` (on the machine that ran them).

The Megaminx's scanner is `scanner/megaminx/` (the same steps as the website's `web/src/local/megaminx/` on branch `production`): five face corners located, 66 positions read per photo (its own 11 stickers and its neighbours' 55), the twelve photos fitted together by their centres, which also give the colour scheme, and a legal decode. Its solver is `scanner/qladder.py`, the website's ladder solver in Python on the same exported files.

Evaluation reports are written to `data/reports/`.

> **Windows Application Control.** On some Windows machines a policy blocks torchvision's native module (and HiGHS's). `scanner/vision.py` then builds the same ResNet-18 in plain PyTorch (the checkpoints load the same), so nothing needs to be turned off.

---

## Command line and HTTP API

```bash
python -m scanner serve [--host 127.0.0.1] [--port 8000] [--warm] [--open]
```

The server mounts each puzzle's endpoints under `/api/<puzzle-id>/`, where the puzzle id is `maltese-gear-cube`, `tangram-cube-extreme`, `curvy-copter-plus` or `megaminx`. Interactive docs are at `/docs` while the server is running.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Every puzzle's networks and solver: found, loaded, ready |
| `POST …/vision/scan` | Six photos (Megaminx: twelve) in, a decoded state out (with per-sticker confidence) |
| `POST …/vision/check` | Live webcam check of one frame (nothing is stored) |
| `POST …/vision/locate` | Find the face in one photo |
| `POST …/decode` | Decode or validate an edited state |
| `POST …/from-array` (Maltese), `POST …/from-moves` (Tangram, Megaminx), `POST …/from-poses` (Curvy) | Build a state from an array, a move sequence or a pose list |
| `POST …/check` (Curvy) | Can moves reach this state? (the solver's shape walk, and the corners' twists) |
| `POST …/solve` | Solve a state; the solution is verified before it is returned |
| `POST …/solver/load`, `POST …/vision/load` | Warm up the solver or the networks |

---

## Training

This version is the app only: scanning, checking and solving. The pipeline that made the networks and the data behind it (the synthetic photo studio, dataset rendering with Playwright, the training and evaluation scripts, the ladder import tools and the solvers' full sources) is in commit [`c615d6a`](../../tree/c615d6a), with its own README section *Training your own models*. Check that commit out to retrain, then copy the new checkpoints into `data/checkpoints/`.

The 3D meshes in `shared/meshes/` were baked from that commit's engines (manifold-3d CSG); re-bake them the same way if an engine's geometry changes.

---

## Development

```bash
python -m scanner serve            # API on :8000
cd web && npm run dev              # app on http://localhost:5173 with hot reload; /api is proxied to :8000
```

| Command | What it checks |
|---|---|
| `pytest -m "not solver"` | Decoders, face searches, the API (fast, no ladders needed) |
| `pytest` | All of the above, plus a solve and verification round trip for each puzzle (needs the ladders) |
| `cd web && npm run build` | TypeScript, then the app the server shows |

Set `CUBE_SCANNER_DATA` to keep checkpoints and ladders outside the repository (default: `data/`).

### Files for the website (branch `production`)

The website is a separate, web-only branch: it reads photos and solves in the browser, with no server. Its networks and solvers are made here, from the checkpoints and ladders in `data/` (`pip install -e ".[export]"` first):

| Command | Writes |
|---|---|
| `python tools/export_onnx.py --out <web>/public/models` | the vision networks as ONNX (float16 weights) |
| `python tools/quantize_onnx.py --out <web>/public/models` | 8-bit readers for computers without WebGPU (calibrated on `data/real` scans; the Megaminx, until it has real ones, on its rendered scans) |
| `python tools/export_solver.py --pipeline ../Cube_Solving_Pipeline --out <web>/public/solver` | each ladder (moves, exact tables), the pipeline's Q-networks, the Curvy shape network and legality oracle, and the Megaminx ladder (its Q-network rungs from `data/qrung/megaminx/onnx`) |
| `python tools/release_assets.py --web <web> --upload` | publishes `models/` and `solver/` to Hugging Face (`TirthPatel3223/puzzle-lens-assets`, where visitors download them from) and as a GitHub release (tag `assets-<date>`, the backup), checks every file on Hugging Face, and writes `<web>/assets.json` with the Hugging Face commit as `"cdn"`. Commit that file on branch `production` and push. Needs `gh auth login` and `hf auth login`. Without `--upload` it only writes the manifest |
| `python tools/make_fixtures.py`, `python tools/make_scan_fixtures.py <dir>` | the web tests' fixtures: Python answers the TypeScript ports are checked against |

`<web>` is the website checkout's `web/` folder.

---

## Repository layout

```
scanner/                  Python package: one FastAPI server for all three puzzles
  server.py               the shared routes (health, locate, live check, scan, decode, solve) and each puzzle's extras
  common.py, colours.py   paths, lazy loading, request checks; colour layouts
  vision.py               the networks' building blocks, the camera pose, crops, the shared scan steps
  ladder.py               the subgroup-ladder solver (exact tables and learned value networks, beam search)
  maltese/, tangram/, curvy/
    layout.py             what the puzzle shows: positions, pieces, moves
    decode.py             the most likely legal state
    vision.py             the puzzle's networks and how its photos are read
    __init__.py           the puzzle's endpoints and solver (curvy/solver.py: the legality oracle and shape walk)
tools/                    exports for the website: networks (ONNX), solvers, test fixtures
web/                      Vite + TypeScript + three.js: one app
  src/app.ts              the shell: the puzzle drop-down, the steps, the Driver interface
  src/photos.ts, check.ts, solve.ts, view3d.ts    the three steps and the 3D model, shared by every puzzle
  src/puzzles/            one driver per puzzle: photo guidance, reading a scan, decoding, solving, moves in words
  src/vendor/             the 3D simulator's puzzle engines (state and moves)
shared/                   sticker layouts, solver tables and baked 3D meshes, read by both sides
tests/                    pytest
data/                     not in git: checkpoints and ladders
```

## Adding a puzzle

1. **Server** (`scanner/<key>/`): `layout.py`, `decode.py`, `vision.py`, and a `Puzzle` subclass in `__init__.py` (its `scan`, `decode`, `solve` and any extra endpoints). Add it to `create_app` in `scanner/server.py`.
2. **Engine** (`web/src/vendor/<key>/`): the puzzle's state and moves from the 3D simulator, and its meshes baked into `shared/meshes/<puzzle-id>.bin`.
3. **App** (`web/src/puzzles/<key>.ts`): a `Driver` (see `web/src/app.ts`), listed in `web/src/main.ts`.

**Decide the camera angles first.** Before you render a dataset, measure on the 3D model which views tell apart every state the reader has to read, as was done for the Tangram's look-alike stickers.

## Roadmap

- [ ] **Tangram: retrain on v2 data** (`--layouts 0.5 --wide-shades`) so the readers tell red from orange on real webcams, and evaluate on real scans.
- [ ] **Maltese: measure on real photos.** About 30 real scans with known states, scored with the evaluation tools in commit `c615d6a`. Targets: 99.8% per sticker, and 95% of scans needing no manual fix. Fine-tune on real scans if needed.
- [ ] **Curvy Copter Plus: real photos.** Collect real scans with known states, score them, and fine-tune on them.
- [ ] **Megaminx: v2 data.** Keep look-alike colours in order on each rendered puzzle (yellow more saturated than cream, as on real puzzles), retrain, then collect real twelve-photo scans with known states and fine-tune on them; put the networks in the release.
- [ ] **Curvy Copter Plus: stickers no photo sees.** About half of jumbled scans hide one or two stickers from all six photos. An optional extra photo of a corner would close that gap.
- [ ] More puzzles.

## Acknowledgements

- **3D engines** come from [combinatorics-puzzle-simulator](https://github.com/TirthPatel3223/combinatorics-puzzle-simulator) ([try it live](https://tirthpatel3223.github.io/combinatorics-puzzle-simulator/)): the puzzles' state and move code is vendored into `web/src/vendor/`, and the meshes in `shared/meshes/` were baked from its renderers. Local additions are `MalteseState.fromPoses` and `rotated`, and the whole-cube rotation table in `moves.ts`.
- **Solvers** come from Cube_Solving_Pipeline ([deeprubik-ladder](https://github.com/TirthPatel3223/deeprubik-ladder), commits `d3e5c1b` and, for the Curvy Copter Plus, `71ad76b`). The parts the app uses are merged into `scanner/ladder.py` and `scanner/curvy/solver.py`; the full sources are in commit `c615d6a` under `third_party/`.
- The learned rungs follow the approach of [DeepCubeA](https://www.nature.com/articles/s42256-019-0070-z) (Agostinelli et al., *Solving the Rubik's cube with deep reinforcement learning and search*, 2019).
- Built with [PyTorch](https://pytorch.org/), [FastAPI](https://fastapi.tiangolo.com/), [OpenCV](https://opencv.org/), [SciPy](https://scipy.org/), [three.js](https://threejs.org/) and [Vite](https://vite.dev/); the training data was rendered with [Playwright](https://playwright.dev/) and the meshes built with [Manifold](https://github.com/elalish/manifold).

The Maltese Gear Cube, the Tangram Cube Extreme, the Curvy Copter Plus (designed by Tom van der Zanden) and the Megaminx are products of their respective makers; this project is not affiliated with them.

## License

[MIT](LICENSE) © 2026 Tirth Patel
