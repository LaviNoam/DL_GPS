"""The check that Colab or another computer has the data of the model in use."""
import pandas as pd

from geoloc.same_data import SPLIT_IN_USE, data_differences

IN_USE = [("a.jpg", "TRAIN", False), ("b.jpg", "fold1", False), ("c.jpg", "TEST", False), ("blurry.jpg", "TRAIN", True)]


def compare(tmp_path, photos):
    path = tmp_path / "split.csv"
    pd.DataFrame(IN_USE, columns=["name", "fold", "aside"]).to_csv(path, index=False)
    return data_differences(pd.DataFrame(photos, columns=["name", "fold", "aside"]), path)


def test_the_same_data(tmp_path):
    assert compare(tmp_path, IN_USE) == []
    assert compare(tmp_path, IN_USE[::-1]) == []  # the order does not matter
    assert compare(tmp_path, IN_USE[:3]) == []  # nor do blurry photos: the model never sees them


def test_every_kind_of_difference(tmp_path):
    found = compare(tmp_path, [("a.jpg", "TRAIN", False), ("b.jpg", "fold2", False), ("new.jpg", "TRAIN", False)])
    assert found == [
        "1 photos are missing, for example c.jpg",
        "1 photos are new, for example new.jpg",
        "1 photos are in another part, for example b.jpg",
    ]
    # A photo of the model in use that was set aside as blurry since then is missing from the training
    assert compare(tmp_path, [("a.jpg", "TRAIN", True), *IN_USE[1:]]) == ["1 photos are missing, for example a.jpg"]


def test_the_split_in_the_repository_can_be_compared():
    assert data_differences(pd.read_csv(SPLIT_IN_USE)) == []
