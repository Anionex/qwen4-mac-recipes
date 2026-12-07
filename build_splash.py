"""Build the pinned Splash release, optionally with the project's NVFP4 support."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/incoai/splash.git"
VERSION = "1.7.7"
REVISION = "26e237fdc067d1f0622bba42a063835ef9656b2f"
METALLIBS = {
    "splash.metallib": "163e5252fb8dc0b0c61cf1fff1977e5571085a85867897f88a6b1a75d010cffd",
    "host-step.metallib": "8e177c753e2051cd8a31c79bf031b3fae8daf04f5564ced9fc37db064bdfe51a",
}


def git(repo, *args, **kwargs):
    return subprocess.run(["git", "-C", repo, *args], **kwargs)


def checkout(repo, nvfp4):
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
    if nvfp4:
        patch = ROOT / "nvfp4.patch"
        if not dirty:
            git(repo, "apply", "--check", patch, check=True)
            git(repo, "apply", patch, check=True)
        else:
            git(repo, "apply", "--reverse", "--check", patch, check=True)
    elif dirty:
        raise ValueError(f"{repo} has source changes. The default build uses unmodified Splash {VERSION}.")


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
    parser.add_argument("--nvfp4", action="store_true", help="build the opt-in NVFP4 engine separately")
    parser.add_argument("--release-dir", type=Path, help="reuse the matching official release's Metal libraries")
    args = parser.parse_args()
    repo = ROOT / "cache/splash-upstream" / ("nvfp4" if args.nvfp4 else "stock")
    try:
        checkout(repo, args.nvfp4)
        make_options = release_libraries(repo, args.release_dir.expanduser()) if args.release_dir else []
        subprocess.run(
            ["make", "-j" + os.getenv("JOBS", "2"), *make_options, "build/splash"],
            cwd=repo, check=True,
        )
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
