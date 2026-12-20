# Performance in the browser

Measured with the headless visitor in `web/e2e/smoke.mjs`, run in Docker against the site built and served as it
will be deployed (`docker compose run --rm --build browser`, see the README). The raw reports are in
[`performance/`](performance/).

## How it was measured (2026-12-20)

- **Browser:** Playwright's headless Chromium 161 on Linux, in a container capped at 4 CPUs on a 16-core PC.
  The Docker VM had about 1.9 GB of memory.
- **No GPU:** there is no WebGPU in the container. Photos are read on the CPU and the 3D view is drawn in software.
- **Visits:** 3 puzzles, each from a typed state and from one real scan's six photos (the first complete scan per
  puzzle in `data/real`). Each case was visited twice: first with an empty cache, then again in the same browser
  profile, as a returning visitor.
- **Times:**
  - *Photos read* runs from clicking "Read the puzzle" until the state is ready to solve.
  - *Search* is the "found in" time the app reports: the solver's own work.
  - *Solve* runs from clicking "Solve it" until the result shows. It also covers replaying and checking the solution
    on the 3D model, which is slow when drawn without a GPU.

Every one of the 36 visits found a solution and checked it. The typed states and scans were the same in all three runs.

| Run | Report | Cross-origin isolated | Cores the browser reports | Solver threads |
|---|---|---|---|---|
| 1. one thread | `2026-12-20-1-one-thread.json` | no | 16 | 1 |
| 2. reports 16 cores | `2026-12-20-2-reports-16-cores.json` | yes | 16 | 4 |
| 3. four cores | `2026-12-20-3-four-cores.json` | yes | 4 | 4 |

- **Run 1** reached the site at `http://site`. Chrome treats plain http as a secure context only on localhost, so it
  ignored the isolation headers and WebAssembly ran on one thread. A deployed site is https and does not have this
  problem. The test now treats that address as secure.
- **Run 2** fixed that. The browser still reported the PC's 16 cores, but the app uses at most 4 solver threads
  (`min(4, cores)` in `web/src/local/worker.ts`), so it matched the 4-CPU cap anyway.
- **Run 3** also makes the browser report 4 cores (`CPUS`, set from `BROWSER_CPUS`), as a 4-core laptop would.
  Runs 2 and 3 used the same number of threads, so their times differ only by run-to-run noise.

## Results

Times in seconds: first visit / repeat visit.

### Tangram Cube Extreme (typed: 88 moves; photos: 88 moves)

| | Run 1: one thread | Run 2: reports 16 cores | Run 3: four cores |
|---|---|---|---|
| Typed: search | 14.7 / 13.1 | 7.7 / 5.4 | 8.2 / 5.2 |
| Typed: solve | 16.2 / 13.7 | 8.8 / 6.2 | 9.6 / 5.9 |
| Photos: read | 4.4 / 4.3 | 2.6 / 2.4 | 2.6 / 2.4 |
| Photos: search | 13.5 / 13.2 | 5.6 / 5.2 | 5.6 / 5.5 |
| Photos: solve | 14.4 / 13.8 | 6.1 / 6.2 | 6.5 / 6.3 |

### Maltese Gear Cube (typed: 454 quarter turns; photos: 447)

| | Run 1: one thread | Run 2: reports 16 cores | Run 3: four cores |
|---|---|---|---|
| Typed: search | 84.0 / 82.1 | 34.0 / 33.8 | 32.0 / 31.4 |
| Typed: solve | 97.0 / 91.0 | 46.4 / 43.0 | 41.4 / 44.6 |
| Photos: read | 3.8 / 3.6 | 2.7 / 2.6 | 2.4 / 2.3 |
| Photos: search | 84.8 / 84.8 | 38.5 / 34.2 | 33.0 / 32.3 |
| Photos: solve | 93.5 / 92.8 | 52.1 / 47.0 | 45.6 / 44.1 |

### Curvy Copter Plus (typed: 149 moves; photos: 278 moves)

| | Run 1: one thread | Run 2: reports 16 cores | Run 3: four cores |
|---|---|---|---|
| Typed: check | 9.8 / 9.4 | 5.8 / 5.5 | 5.3 / 4.0 |
| Typed: search | 3.8 / 3.9 | 2.2 / 2.0 | 2.1 / 1.9 |
| Typed: solve | 16.9 / 17.3 | 17.8 / 24.0 | 21.1 / 22.4 |
| Photos: read | 12.6 / 11.6 | 6.2 / 5.4 | 5.3 / 5.0 |
| Photos: search | 27.5 / 27.4 | 12.0 / 13.2 | 12.1 / 12.0 |
| Photos: solve | 46.7 / 46.1 | 31.8 / 32.9 | 30.2 / 30.8 |

### Downloads

| Puzzle | First visit | Repeat visit | Largest files |
|---|---|---|---|
| Tangram | 48.6 MB | 0 MB | locator 23.2, reader 12, ONNX Runtime wasm 7.3, solver networks 2.9 + 2.6 |
| Maltese | 76 MB | 0 MB | locator 23.2, solver tables 20.8, reader 17, ONNX Runtime wasm 7.3, solver networks 4.2 + 2.6 |
| Curvy | 58 MB | 0 MB | locator 23.2, reader 12, ONNX Runtime wasm 7.3, oracle 3.7, solver networks 3.6 + 2.7 + 2.5 |

In runs 1–3, the photo-reading networks (locator and reader) downloaded when the page opened, even if the visitor
only typed a state.

## Run 4: the download button (2026-12-20)

Report `2026-12-20-4-download-button.json`, set up as run 3 (isolated, 4 cores, 4 threads). A puzzle's networks and
solver now download only when the visitor presses *Download the networks* on that puzzle's page, all at once and in
4 MB pieces, and they are kept in Cache Storage. Photos unlock once the networks have started. The test browser opens
the site through a relay on `localhost`, so the page is a secure context like the https site.

All 12 visits passed. Times in seconds, first visit / repeat visit:

| | Tangram | Maltese | Curvy |
|---|---|---|---|
| Networks downloaded and started (first visit only) | 1.3 | 1.3 | 1.3 |
| Typed: check | 1.0 / 1.0 | 1.0 / 0.9 | 4.2 / 3.7 |
| Typed: solve | 6.5 / 6.0 | 40.5 / 44.6 | 23.3 / 20.0 |
| Photos: read | 1.7 / 1.6 | 1.8 / 1.7 | 2.9 / 2.7 |
| Photos: solve | 6.0 / 6.0 | 46.4 / 43.3 | 33.5 / 30.5 |
| Downloaded, first visit / repeat | 48.6 / 0 MB | 76 / 0 MB | 58 / 0 MB |

- **Photos read faster** (Maltese 1.8 s, was 2.4; Curvy 2.9 s, was 5.3), because the networks are already running
  when the photos arrive.
- **Solves are unchanged** from run 3.
- **The 1.3 s download is from a server on the same machine.** On the deployed site it depends on the host. Measured
  from Chrome on 2026-12-19, Vercel sent these files at 0.2–0.3 MB/s and Hugging Face at 3.0 MB/s.

## For comparison: your own Chrome

An earlier check in Chrome on the same PC, with a GPU, against `npm run preview` (approximate, the report was not
kept):

- **Tangram:** photos read in 1.9 s, solved in 2–4 s.
- **Maltese:** photos read in 2.3 s, solved in 11–14 s.
- **Curvy:** checked in 5.4 s, photos read in 4.4 s, solved in 4.4 s.

## What the numbers say

- **Cross-origin isolation matters most.** Without it the solver runs on one thread, and a Maltese solve takes about
  90 s instead of about 45 s. Keep the COOP/COEP headers in `web/vercel.json`.
- **Cores above 4 make no difference.** The app uses 4 threads at most, so runs 2 and 3 match.
- **On Curvy, most of the solve is not the search.** The search took 2 s of a 21 s solve. The rest is most likely the
  3D replay drawn without a GPU, which a visitor with any GPU would mostly not wait for. This has not been measured
  step by step.
- **Docker is 2–3× slower than your own Chrome**, even at 4 threads. A 4-CPU cap, no GPU and the small VM all
  contribute; their shares have not been separated.
- **Repeat visits download nothing.** The browser cache keeps every file.
