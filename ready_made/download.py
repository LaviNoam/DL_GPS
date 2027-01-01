"""Fetches Depth Anything 3 for this test: its program, the weights of its three sizes and three small packages. 2.3 GB, only once.

python -m ready_made.download ~/GPS_local/label_model_test

Everything has a fixed version and the weights are checked, so everyone gets exactly what the results were measured with.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Callable
from functools import partial
from pathlib import Path

from ready_made.cameras import WEIGHTS

PROGRAM, VERSION = "https://github.com/ByteDance-Seed/Depth-Anything-3", "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
PACKAGES = ("einops==0.8.2", "omegaconf==2.4.0", "addict==2.4.0")
PAGES = "https://huggingface.co/depth-anything"
FILES = {  # page of every size, its version, and the SHA-256 of model.safetensors
    "small": ("DA3-SMALL", "e08cab65ca0ec38e7826075418411ab90cab4da3", "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"),
    "base": ("DA3-BASE", "f4a6c9b3c95e41c82048423d3493a81ec3fa810e", "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5"),
    "large": ("DA3-LARGE-1.1", "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c", "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64"),
}  # fmt: skip


def fetch(target: Path, how: Callable[[Path], None]) -> None:
    """Calls how(temporary name) and then renames, so whatever has its real name is complete. Does nothing if it is there already."""
    if target.exists():
        return
    part = target.with_name(target.name + ".part")
    if part.is_dir():  # left by a start that was stopped
        shutil.rmtree(part)
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Fetching", target, flush=True)
    how(part)
    part.rename(target)


def program(part: Path) -> None:
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", PROGRAM, part], check=True)
    subprocess.run(["git", "-C", part, "checkout", "-q", VERSION, "--", "src", "LICENSE"], check=True)


def packages(part: Path) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", part, *PACKAGES], check=True)


def weights(size: str, part: Path) -> None:
    page, version, right = FILES[size]
    found = hashlib.sha256()
    with urllib.request.urlopen(f"{PAGES}/{page}/resolve/{version}/model.safetensors", timeout=60) as source, open(part, "wb") as f:
        while block := source.read(1 << 20):
            found.update(block)
            f.write(block)
    if found.hexdigest() != right:
        raise ValueError(f"The downloaded weights of {page} are not the ones of this test. Start again.")


def run(folder: Path) -> None:
    fetch(folder / "code", program)
    fetch(folder / "libs", packages)
    for size, name in WEIGHTS.items():
        fetch(folder / name / "model.safetensors", partial(weights, size))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="where to put it, outside the repository")
    run(ap.parse_args().folder.expanduser().resolve())
