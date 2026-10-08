#!/usr/bin/env python3
"""Fetch the SkillCorner open data used by the Analytics Cup entries.

Clones (or updates) the two public repositories and then downloads the Git LFS
tracking objects directly over HTTPS, verifying each file against the size
recorded in its LFS pointer. No git-lfs needed.

Usage: python -m movesync.fetch_data [--dest DIR] [--football] [--basketball]
"""
import argparse, subprocess, sys, urllib.request
from pathlib import Path

REPOS = {
    "football": ("https://github.com/SkillCorner/opendata.git", "opendata", "master",
                 "data/matches/{id}/{id}_tracking_extrapolated.jsonl",
                 "https://media.githubusercontent.com/media/SkillCorner/opendata/master/"),
    "basketball": ("https://github.com/SkillCorner/opendata-basketball.git", "opendata-basketball", "main",
                   "data/matches/{id}/{id}_tracking_data.jsonl.gz",
                   "https://media.githubusercontent.com/media/SkillCorner/opendata-basketball/main/"),
}


def pointer_size(path: Path):
    try:
        head = path.read_bytes()[:200]
    except OSError:
        return None
    if not head.startswith(b"version https://git-lfs"):
        return None
    for line in head.decode(errors="replace").splitlines():
        if line.startswith("size "):
            return int(line.split()[1])
    return None


def fetch(url: str, dest: Path, want: int):
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = tmp.stat().st_size
    if got != want:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: got {got} bytes, expected {want}")
    tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data"); ap.add_argument("--football", action="store_true"); ap.add_argument("--basketball", action="store_true")
    a = ap.parse_args()
    sports = [s for s, flag in (("football", a.football), ("basketball", a.basketball)) if flag] or ["football", "basketball"]
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    for sport in sports:
        url, folder, branch, pattern, media = REPOS[sport]
        repo = dest / folder
        if not repo.exists():
            subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, url, str(repo)], check=True)
        for mdir in sorted((repo / "data" / "matches").glob("*")):
            if not mdir.is_dir() or mdir.name.startswith("."):
                continue
            rel = pattern.format(id=mdir.name)
            path = repo / rel
            want = pointer_size(path)
            if want is None:
                print(f"ok   {rel}")
                continue
            print(f"get  {rel} ({want / 1e6:.0f} MB)")
            fetch(media + rel, path, want)
        print(f"{sport}: data at {repo / 'data'}  ->  export SKILLCORNER_{sport.upper()}={repo / 'data'}")


if __name__ == "__main__":
    main()
