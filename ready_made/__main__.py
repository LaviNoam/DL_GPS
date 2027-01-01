"""Runs the whole test, step by step. Finished steps are not repeated, so it can be stopped and started again.

python -m ready_made --data ~/GPS_local --da3 ~/GPS_local/label_model_test
"""
from __future__ import annotations

import argparse
import gc
import logging
import subprocess
import sys
from pathlib import Path

from ready_made.common import SIZES, TUNED_PARTS, Folders


def steps() -> list[str]:
    tune = [f"fine_tune:{s}:{part}" for s in SIZES for part in TUNED_PARTS]
    return ["prepare", *(f"training_groups:{s}" for s in SIZES), "places", *tune, *(f"new_photos:{s}" for s in SIZES), "evaluate"]


def run(step: str, folders: Folders) -> None:
    import torch

    from ready_made import evaluate, fine_tune, groups, places, prepare

    logging.disable(logging.INFO)  # the ready-made model reports every call
    gc.collect()
    torch.cuda.empty_cache()
    name, *words = step.split(":")
    if name == "prepare":
        prepare.run(folders)
    elif name == "training_groups":
        groups.training_groups(folders, words[0])
    elif name == "places":
        places.run(folders)
    elif name == "fine_tune":
        fine_tune.run(folders, *words)
    elif name == "new_photos":
        groups.new_photos(folders, words[0], tuned=False)
        groups.new_photos(folders, words[0], tuned=True)
    elif name == "evaluate":
        print(evaluate.run(folders).query("check in ['validation', 'visits']").to_string(index=False))


def in_notebook(nb: dict, data: Path, da3: Path) -> None:
    """The whole test from the open training notebook, as on Colab. nb: its variables, so step 1 doesn't have to read the photos again."""
    from ready_made import download, prepare

    folders = Folders(data, da3)
    download.run(da3)
    prepare.run(folders, nb)
    for step in steps()[1:]:
        print("==", step, flush=True)
        run(step, folders)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder that holds GPS_DATA and GPS_runs")
    ap.add_argument("--da3", type=Path, required=True, help="folder with Depth Anything 3 (see README.md)")
    ap.add_argument("--step", choices=steps(), metavar="STEP", help="only this step: " + ", ".join(steps()))
    args = ap.parse_args()
    if args.step:
        run(args.step, Folders(args.data.expanduser().resolve(), args.da3.expanduser().resolve()))
        return
    for step in steps():  # each in a program of its own, so that the next one finds the graphics card empty
        print("==", step, flush=True)
        subprocess.run([sys.executable, "-m", "ready_made", "--data", args.data, "--da3", args.da3, "--step", step], check=True)


if __name__ == "__main__":
    main()
