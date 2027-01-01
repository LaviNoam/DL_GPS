"""Steps 2 and 5: the ready-made model looks at groups of 10 photos, the photo in question and the 9 training photos most like it."""
from __future__ import annotations

import numpy as np
import torch

from ready_made.cameras import Photos, cool_down, load, look
from ready_made.common import PARTS, Folders, K, load_part, similarity, tuned_part, walks, whole


def look_at(net, photos: Photos, names: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
    """rows: groups x 10 row numbers of the photo table, the photo in question first."""
    got = []
    for n, group in enumerate(rows):
        got.append([x[0].cpu().numpy().astype(np.float32) for x in look(net, photos.many(names[group])[None])])
        if n % 60 == 59:
            cool_down()
    place, yaw, bad = (np.stack(x) for x in zip(*got))
    return {"rows": rows, "place": place, "yaw": yaw, "bad": bad}


def training_groups(folders: Folders, size: str) -> None:
    """A group for every photo that is used in any part, with photos of other visits or phones. Used for learning only, never as a test."""
    file = folders.file("training", size)
    if file.exists():
        return
    table, final = folders.table(), load_part(folders, "final")
    used = np.unique(np.concatenate([final.train, *(np.r_[p.train, p.new] for p in (load_part(folders, n) for n in PARTS))]))
    assert not table.test.to_numpy()[used].any()
    like = similarity(np.load(folders.file("features", end="npy")), used, final, table, "cuda").cpu().numpy()
    walk = walks(table, np.arange(len(table)))
    like[walk[used][:, None] == walk[final.train][None]] = -9
    nearest = np.argsort(-like, axis=1, kind="stable")[:, :K]
    net = load(folders.da3, size)
    answers = look_at(net, Photos(folders.data), table.name.to_numpy(), np.c_[used, final.train[nearest]])
    with whole(file) as f:
        np.savez(f, **answers)
    print(f"{size}: {len(used)} groups of training photos", flush=True)


def new_photos(folders: Folders, size: str, tuned: bool) -> None:
    """Every left-out photo with the 9 training photos that our model finds most similar, as it would be for a new photo."""
    table, photos = folders.table(), None
    for part in PARTS:
        file = folders.file("new", size + "_tuned" * tuned, part)
        if file.exists():
            continue
        z = np.load(folders.file("ours", part))
        assert set(z["similar"].ravel()) <= set(z["train"]) and not set(z["new"]) & set(z["train"])
        photos = photos or Photos(folders.data)
        net = load(folders.da3, size, tuned=folders.file("tuned", size, tuned_part(part), end="pt") if tuned else None)
        answers = look_at(net, photos, table.name.to_numpy(), np.c_[z["new"], z["similar"]])
        with whole(file) as f:
            np.savez(f, **answers)
        del net
        torch.cuda.empty_cache()
        print(f"{size}, {'after' if tuned else 'before'} the fine-tuning: {part}, {len(z['new'])} photos", flush=True)
