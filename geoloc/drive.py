"""Find the shared project folder on a mounted Google Drive, for any teammate.

Everything on Drive lives under one folder, GPS_Project:

    GPS_Project/
    ├── GPS_DATA/        raw phone photos (blur_review/ inside it: photos set aside)
    ├── GPS_qc/          quality-check reports
    └── GPS_dataset/     the built dataset (images/ + gt.csv)

Its path differs per person: the owner has it in My Drive, a teammate reaches it
through a shortcut (anywhere in their My Drive), and it could also sit in a
Shared drive. `find_project_dir()` tries each of these, so notebooks never
hard-code a path.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_FOLDER_NAME = "GPS_Project"
PROJECT_FOLDER_ID = "1QSrrIefaL2uj51DdA07hNoEs-hVIGvNs"
RAW_SUBDIR = "GPS_DATA"
QC_SUBDIR = "GPS_qc"
DATASET_SUBDIR = "GPS_dataset"
DEFAULT_MOUNT = "/content/drive"


def _search(root: Path, name: str, max_depth: int, max_dirs: int = 2000) -> Path | None:
    """Breadth-first search for a folder called `name` under root."""
    level, seen = [root], 0
    for _ in range(max_depth):
        nxt = []
        for d in level:
            try:
                entries = sorted(os.scandir(d), key=lambda e: e.name)
            except OSError:
                continue
            for e in entries:
                try:
                    if not e.is_dir():
                        continue
                except OSError:
                    continue
                if e.name == name:
                    return Path(e.path)
                if not e.name.startswith("."):
                    nxt.append(Path(e.path))
                seen += 1
                if seen >= max_dirs:
                    return None
        level = nxt
    return None


def find_project_dir(mount: str | Path = DEFAULT_MOUNT, name: str = PROJECT_FOLDER_NAME,
                     folder_id: str = PROJECT_FOLDER_ID, override: str | Path | None = None,
                     max_depth: int = 3) -> Path:
    """Return the project folder on a mounted Drive.

    Order: `override` (if given) -> My Drive/<name> -> a shortcut's target
    (.shortcut-targets-by-id/<id>/<name>) -> Shared drives/*/<name> -> a search
    of My Drive up to `max_depth` folders deep (shortcuts look like folders).
    """
    if override:
        p = Path(override)
        if not p.is_dir():
            raise FileNotFoundError(f"PROJECT_DIR override not found: {p}")
        return p

    mount = Path(mount)
    candidates = [mount / "MyDrive" / name,
                  mount / ".shortcut-targets-by-id" / folder_id / name]
    shared = mount / "Shareddrives"
    if shared.is_dir():
        candidates += sorted(shared.glob(f"*/{name}"))
    for c in candidates:
        if c.is_dir():
            return c

    found = _search(mount / "MyDrive", name, max_depth)
    if found is not None:
        return found
    raise FileNotFoundError(
        f"Couldn't find the '{name}' folder in {mount}. If it was shared with you, "
        f"open it in Google Drive and choose Organize -> Add shortcut -> My Drive, "
        f"then run again. Or set PROJECT_DIR to its full path.")


def project_paths(project_dir: Path) -> dict[str, Path]:
    """Standard sub-folders of the project folder."""
    return {"project": project_dir,
            "raw": project_dir / RAW_SUBDIR,
            "qc": project_dir / QC_SUBDIR,
            "dataset": project_dir / DATASET_SUBDIR}
