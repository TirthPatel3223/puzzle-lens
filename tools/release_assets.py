"""Publish the website's networks and solvers as a GitHub release, and write the manifest the website reads.

    python tools/release_assets.py --web <production checkout>/web                     write web/assets.json only
    python tools/release_assets.py --web <production checkout>/web --upload            also create the release

The files are those export_onnx.py, quantize_onnx.py and export_solver.py made in <web>/public/models and
<web>/public/solver. They are too big for git (about 290 MB), so the site (branch production) keeps only
web/assets.json: the release's repository and tag, and each file's path, release asset name, size and SHA-256.
Its web/scripts/fetch-assets.mjs (npm run assets, run by Vercel before the build) downloads and checks them.

A release's files never change: a new export is a new tag (default assets-<today>). After --upload, commit the
new web/assets.json on branch production. Needs the GitHub CLI (gh), signed in, for --upload.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FOLDERS = ("models", "solver")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout.strip()


def collect(public: Path, exclude: list[str]) -> list[dict]:
    files = []
    for folder in FOLDERS:
        root = public / folder
        if not root.is_dir():
            sys.exit(f"{root} is missing: make it first (see the README)")
        for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.name.endswith(".part")):
            rel = path.relative_to(public).as_posix()
            if any(Path(rel).match(pattern) for pattern in exclude):
                continue
            files.append({"path": rel, "asset": rel.replace("/", "__"), "size": path.stat().st_size,
                          "sha256": sha256(path)})
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--web", type=Path, required=True, help="the website's web/ folder (branch production)")
    ap.add_argument("--tag", default=f"assets-{datetime.date.today().isoformat()}", help="the release's tag")
    ap.add_argument("--repo", help="owner/name on GitHub (default: this checkout's)")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="leave out matching paths, e.g. 'solver/*/*[!8].onnx' (repeatable)")
    ap.add_argument("--upload", action="store_true", help="create the release (otherwise only write the manifest)")
    args = ap.parse_args()

    web = args.web.resolve()
    repo = args.repo or gh("repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner")
    files = collect(web / "public", args.exclude)
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files, {total / 1e6:.0f} MB, for {repo} release {args.tag}")

    if args.upload:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
        notes = (f"The networks and solvers the website downloads at build time (web/assets.json on branch "
                 f"production), made with the tools at {commit[:7]}.\n\n"
                 + "\n".join(f"- `{f['path']}`: {f['size'] / 1e6:.1f} MB" for f in files))
        with tempfile.TemporaryDirectory() as tmp:
            staged = []
            for f in files:  # release assets have no folders: each goes up under its flat name
                dst = Path(tmp) / f["asset"]
                try:
                    os.link(web / "public" / f["path"], dst)
                except OSError:
                    shutil.copyfile(web / "public" / f["path"], dst)
                staged.append(str(dst))
            subprocess.run(["gh", "release", "create", args.tag, "--repo", repo, "--target", commit,
                            "--title", f"Website networks and solvers ({args.tag})", "--notes", notes, *staged],
                           check=True)

    manifest = {"repo": repo, "tag": args.tag, "files": files}
    (web / "assets.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {web / 'assets.json'}" + ("" if args.upload else " (not uploaded: add --upload to create the release)"))


if __name__ == "__main__":
    main()
