# Curvy Copter Plus solver (vendored)

Copied unchanged from Cube_Solving_Pipeline (deeprubik-ladder), committed HEAD `71ad76b` (branch
`universal-network`), with `git archive`: `core/` (only the 20 modules the Curvy Copter Plus solver imports) and
`puzzles/curvy/{oracle,plus_home,plus_solver}.py`. The working tree's uncommitted edits were left out.

It is kept apart from `third_party/cube_solver/` (the older copy the Maltese Gear Cube and the Tangram Cube
Extreme use) because both import themselves as `core` and `puzzles`, and the two `core` packages differ. The
scanner runs this one in its own process: `scanner/puzzles/curvy/solver_worker.py`.

Its data (the oracle's facts, the shape network, the cube-shape ladder) is not code and lives in
`data/ladders/curvy_plus/`: `python tools/import_ladder.py --puzzle curvy`. How it was built and how well it
does: the pipeline's `docs/bandaged.md`, section 5.
