"""Publish the website's networks and solvers, and write the manifest the website reads (web/assets.json).

    python tools/release_assets.py --web <production checkout>/web --upload    publish, check and write the manifest
    python tools/release_assets.py --web <production checkout>/web             write the manifest only (see below)

The files are those export_onnx.py, quantize_onnx.py and export_solver.py made in <web>/public/models and
<web>/public/solver (about 300 MB, too big for git). --upload puts them in two places:

- Hugging Face, the repository TirthPatel3223/puzzle-lens-assets (--hf-repo), laid out like web/public. This is where
  visitors' browsers download them from: the manifest's "cdn" names the commit this upload made, so the site always
  gets exactly these files.
- A GitHub release of this repository (tag assets-<today>, --tag), the backup: the site's `npm run assets`
  (web/scripts/fetch-assets.mjs on branch production) downloads it for local builds and the Docker test.

Then it downloads every file back from Hugging Face and checks its size and SHA-256, and writes <web>/assets.json:
the release's repository and tag, the "cdn", and each file's path, release asset name, size and SHA-256. Commit that
file on branch production and push: Vercel deploys it.

Without --upload only the manifest is written. It keeps the old manifest's "cdn" only when the files are the same as
the old manifest's; otherwise the "cdn" is left out, and the deployed site would have no files (it serves none
itself), so do not commit such a manifest: publish with --upload.

Needs the GitHub CLI (gh) and the Hugging Face CLI login (hf auth login), both signed in, for --upload.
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
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FOLDERS = ("models", "solver")
HF_REPO = "TirthPatel3223/puzzle-lens-assets"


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


def stage(public: Path, files: list[dict], tmp: Path, flat: bool) -> list[Path]:
    """The files in a temporary folder (hard links where possible): flat names for a release, else as in public/."""
    out = []
    for f in files:
        dst = tmp / (f["asset"] if flat else f["path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(public / f["path"], dst)
        except OSError:
            shutil.copyfile(public / f["path"], dst)
        out.append(dst)
    return out


def upload_hf(public: Path, files: list[dict], hf_repo: str, tag: str, commit: str) -> str:
    """Make the Hugging Face repository hold exactly these files; returns the commit it made."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit('huggingface_hub is missing: pip install -e ".[export]"')
    api = HfApi()
    api.create_repo(hf_repo, repo_type="model", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage(public, files, Path(tmp), flat=False)
        info = api.upload_folder(
            repo_id=hf_repo, repo_type="model", folder_path=tmp,
            # files of an older export that this one no longer has go (older commits keep them)
            delete_patterns=[f"{folder}/**" for folder in FOLDERS],
            commit_message=f"Networks and solver files of release {tag} (tools at {commit[:7]})")
    return info.oid


def check_cdn(cdn: str, files: list[dict]) -> None:
    """Download every file back from the cdn, as a visitor's browser would, and check it."""
    def one(f: dict) -> str | None:
        h, n = hashlib.sha256(), 0
        with urllib.request.urlopen(cdn + f["path"], timeout=120) as r:
            for block in iter(lambda: r.read(1 << 20), b""):
                h.update(block)
                n += len(block)
        return None if n == f["size"] and h.hexdigest() == f["sha256"] else f["path"]

    with ThreadPoolExecutor(6) as pool:
        bad = [p for p in pool.map(one, files) if p]
    if bad:
        sys.exit(f"these files on {cdn} differ from the ones here: {', '.join(bad)}")
    print(f"checked: all {len(files)} files on Hugging Face are identical")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--web", type=Path, required=True, help="the website's web/ folder (branch production)")
    ap.add_argument("--tag", default=f"assets-{datetime.date.today().isoformat()}", help="the release's tag")
    ap.add_argument("--repo", help="owner/name on GitHub (default: this checkout's)")
    ap.add_argument("--hf-repo", default=HF_REPO, help=f"the Hugging Face repository (default {HF_REPO})")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="leave out matching paths, e.g. 'solver/*/*[!8].onnx' (repeatable)")
    ap.add_argument("--upload", action="store_true", help="publish (otherwise only write the manifest)")
    args = ap.parse_args()

    web = args.web.resolve()
    public = web / "public"
    repo = args.repo or gh("repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner")
    files = collect(public, args.exclude)
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files, {total / 1e6:.0f} MB, for {repo} release {args.tag} and Hugging Face {args.hf_repo}")

    old_path = web / "assets.json"
    old = json.loads(old_path.read_text(encoding="utf-8")) if old_path.exists() else {}
    cdn = None
    if args.upload:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
        notes = (f"The networks and solvers of the website (branch production). Visitors download them from "
                 f"Hugging Face ({args.hf_repo}); this release is the backup that `npm run assets` downloads. "
                 f"Made with the tools at {commit[:7]}.\n\n"
                 + "\n".join(f"- `{f['path']}`: {f['size'] / 1e6:.1f} MB" for f in files))
        with tempfile.TemporaryDirectory() as tmp:
            staged = stage(public, files, Path(tmp), flat=True)  # release assets have no folders
            subprocess.run(["gh", "release", "create", args.tag, "--repo", repo, "--target", commit,
                            "--title", f"Website networks and solvers ({args.tag})", "--notes", notes,
                            *map(str, staged)], check=True)
        oid = upload_hf(public, files, args.hf_repo, args.tag, commit)
        cdn = f"https://huggingface.co/{args.hf_repo}/resolve/{oid}/"
        check_cdn(cdn, files)
    else:
        same = [(f["path"], f["sha256"]) for f in old.get("files", [])] == [(f["path"], f["sha256"]) for f in files]
        cdn = old.get("cdn") if same else None
        if not cdn:
            print("warning: these files are not on Hugging Face, so this manifest has no \"cdn\" and the deployed "
                  "site would have no files: do not commit it; publish with --upload")

    manifest = {"repo": repo, "tag": args.tag if args.upload or not old else old.get("tag", args.tag),
                **({"cdn": cdn} if cdn else {}), "files": files}
    old_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {old_path}" + ("" if args.upload else " (not published: add --upload)"))


if __name__ == "__main__":
    main()
