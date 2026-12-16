"""Build the pinned Splash release."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/incoai/splash.git"
VERSION = "1.8.2"
REVISION = "dc47951c3e2b778f3acae00dfd598eaa1be59c1b"
CHECKOUT = ROOT / "cache/splash-upstream" / VERSION
METALLIBS = {
    "splash.metallib": "0744c2b852388c027314eced91a1313e6c46b96eb9b77b916c8072fa16b90763",
    "host-step.metallib": "8e177c753e2051cd8a31c79bf031b3fae8daf04f5564ced9fc37db064bdfe51a",
}


def git(repo, *args, **kwargs):
    return subprocess.run(["git", "-C", repo, *args], **kwargs)


def checkout(repo):
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", VERSION, UPSTREAM, repo],
            check=True,
        )
    head = git(repo, "rev-parse", "HEAD", check=True, capture_output=True, text=True).stdout.strip()
    if head != REVISION:
        raise ValueError(f"{repo} is at {head}. Move it aside to build Splash {VERSION} ({REVISION}).")
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no", check=True, capture_output=True).stdout
    if dirty:
        raise ValueError(f"{repo} has source changes. This build uses unmodified Splash {VERSION}.")


def release_libraries(repo, release_dir):
    metadata = json.loads((release_dir / "release.json").read_text())
    if metadata["version"] != VERSION:
        raise ValueError(f"Expected the extracted Splash {VERSION} release at {release_dir}.")
    for name, digest in METALLIBS.items():
        with (release_dir / "engine" / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"{name} does not match the official Splash {VERSION} release.")
    build = repo / "build"
    build.mkdir(exist_ok=True)
    for name in METALLIBS:
        shutil.copyfile(release_dir / "engine" / name, build / name)
    return [flag for name in METALLIBS for flag in ("-o", f"build/{name}")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvfp4", action="store_true", help="compatibility option; NVFP4 is built in")
    parser.add_argument("--release-dir", type=Path, help="reuse the matching official release's Metal libraries")
    args = parser.parse_args()
    if args.nvfp4:
        print(f"Splash {VERSION} includes NVFP4. Set QWEN4_KV_FORMAT=nvfp4 when starting the server.")
    try:
        checkout(CHECKOUT)
        make_options = release_libraries(CHECKOUT, args.release_dir.expanduser()) if args.release_dir else []
        subprocess.run(
            ["make", "-j" + os.getenv("JOBS", "2"), *make_options, "build/splash"],
            cwd=CHECKOUT, check=True,
        )
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
