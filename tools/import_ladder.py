"""Copy the solver's built ladder (tables and trained value networks) into this repository.

The ladder is what makes the solver fast: three exact tables and two value networks, about
430 MB, built and trained in Cube_Solving_Pipeline. It is not versioned there or here.

    python tools/import_ladder.py                       # Maltese Gear Cube, from ../Cube_Solving_Pipeline
    python tools/import_ladder.py --from D:/somewhere/data/ladders/learned_r7
    python tools/import_ladder.py --puzzle tangram      # Tangram Cube Extreme (once its solver is trained)
    python tools/import_ladder.py --puzzle curvy        # Curvy Copter Plus: shape network, home ladder and facts

The Curvy Copter Plus solver is three parts, gathered into data/ladders/curvy_plus/:
    facts/          the legality oracle's tables (Cube_Modeling tools/export/out/partial/curvy-copter-plus/facts)
    home_puzzle.npz, shape_davi.pt      the cube-shape puzzle and the learned shape rung (pipeline data/partial/)
    home_ladder/    the cube-shape puzzle's ladder: ladder.json and rungs/ (pipeline data/auto/curvy_copter_plus_home/)

To rebuild it from nothing instead, see third_party/cube_solver/UPSTREAM_README.md.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scanner.paths import DATA  # noqa: E402

PIPELINE_LADDERS = ROOT.parent / "Cube_Solving_Pipeline" / "data" / "ladders"
#: Per puzzle: the ladder folder under data/ladders, the same in the pipeline and here
#: (scanner/puzzles/<key>/solver.py reads it; the pipeline's puzzles/registry.py PuzzleEntry.cache_dir writes it).
NAMES = {"maltese": "learned_r7", "tangram": "tangram_extreme/learned_r7"}


PIPELINE = ROOT.parent / "Cube_Solving_Pipeline"
MODELING = ROOT.parent / "Cube_Modeling"
#: The Curvy Copter Plus solver: (source, target under data/ladders/curvy_plus, which files).
CURVY_PARTS = [
    (MODELING / "tools/export/out/partial/curvy-copter-plus/facts", "facts",
     ("header.json", "cat.i8", "cand.u8", "probe.u8", "pairs.i32", "apply.i32")),
    (PIPELINE / "data/partial/curvy_copter_plus", ".", ("home_puzzle.npz", "shape_davi.pt")),
    (PIPELINE / "data/auto/curvy_copter_plus_home/auto_r4_cap64", "home_ladder", ("ladder.json",)),
    # the rungs' actions (.json), tables (.npz) and networks (.pt); not their training leftovers
    (PIPELINE / "data/auto/curvy_copter_plus_home/auto_r4_cap64/rungs", "home_ladder/rungs", ("*.json", "*.npz", "*.pt")),
]
CURVY_SKIP = (".best.pt", ".states.npz", ".train.json")


def copy_file(f: Path, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size == f.stat().st_size and dest.stat().st_mtime >= f.stat().st_mtime:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, dest)
    print(f"  {dest.relative_to(DATA)}  ({f.stat().st_size / 1e6:.1f} MB)")
    return True


def import_curvy() -> None:
    target = DATA / "ladders" / "curvy_plus"
    copied = skipped = 0
    for source, sub, patterns in CURVY_PARTS:
        if not source.is_dir():
            sys.exit(f"no {source}: build the Curvy Copter Plus solver in Cube_Solving_Pipeline first (docs/bandaged.md, section 5)")
        files = sorted({f for pat in patterns for f in source.glob(pat) if f.is_file() and not f.name.endswith(CURVY_SKIP)})
        if not files:
            sys.exit(f"nothing to copy in {source}")
        for f in files:
            if copy_file(f, target / sub / f.name):
                copied += 1
            else:
                skipped += 1
    print(f"Curvy Copter Plus solver in {target}: {copied} files copied, {skipped} already up to date")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", choices=sorted([*NAMES, "curvy"]), default="maltese")
    ap.add_argument("--from", dest="source", help="a built ladder directory (default: the pipeline's for --puzzle)")
    ap.add_argument("--name", help="folder name under data/ladders (default: the one the puzzle's solver reads)")
    args = ap.parse_args()
    if args.puzzle == "curvy":
        import_curvy()
        return
    args.name = args.name or NAMES[args.puzzle]
    args.source = args.source or str(PIPELINE_LADDERS / args.name)

    source = Path(args.source)
    if not source.is_dir():
        sys.exit(f"no ladder at {source}")
    target = DATA / "ladders" / args.name
    target.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    for f in sorted(source.iterdir()):
        if not f.is_file() or f.suffix == ".bak":
            continue
        dest = target / f.name
        if dest.exists() and dest.stat().st_size == f.stat().st_size and dest.stat().st_mtime >= f.stat().st_mtime:
            skipped += 1
            continue
        shutil.copy2(f, dest)
        copied += 1
        print(f"  {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")
    print(f"ladder in {target}: {copied} files copied, {skipped} already up to date")


if __name__ == "__main__":
    main()
