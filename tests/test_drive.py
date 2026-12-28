import pytest

from geoloc.drive import find_project_dir, project_paths

NAME, FID = "GPS_Project", "abc123"


def test_owner_my_drive(tmp_path):
    (tmp_path / "MyDrive" / NAME).mkdir(parents=True)
    assert find_project_dir(tmp_path, NAME, FID) == tmp_path / "MyDrive" / NAME


def test_shortcut_target(tmp_path):
    (tmp_path / "MyDrive").mkdir()
    target = tmp_path / ".shortcut-targets-by-id" / FID / NAME
    target.mkdir(parents=True)
    assert find_project_dir(tmp_path, NAME, FID) == target


def test_shared_drive(tmp_path):
    (tmp_path / "MyDrive").mkdir()
    (tmp_path / "Shareddrives" / "Team" / NAME).mkdir(parents=True)
    assert find_project_dir(tmp_path, NAME, FID) == tmp_path / "Shareddrives" / "Team" / NAME


def test_nested_shortcut_in_my_drive(tmp_path):
    nested = tmp_path / "MyDrive" / "Courses" / "DL" / NAME
    nested.mkdir(parents=True)
    assert find_project_dir(tmp_path, NAME, FID) == nested


def test_override_and_missing(tmp_path):
    assert find_project_dir(tmp_path, NAME, FID, override=tmp_path) == tmp_path
    (tmp_path / "MyDrive").mkdir()
    with pytest.raises(FileNotFoundError, match="Add shortcut"):
        find_project_dir(tmp_path, NAME, FID)
    with pytest.raises(FileNotFoundError):
        find_project_dir(tmp_path, NAME, FID, override=tmp_path / "nope")


def test_project_paths(tmp_path):
    p = project_paths(tmp_path)
    assert p["raw"].name == "GPS_DATA" and p["qc"].name == "GPS_qc"
