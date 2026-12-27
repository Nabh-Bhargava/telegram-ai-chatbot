"""Tests for saving and loading the owner."""

from localchat.owner import Owner, OwnerInfo


def test_missing_file_means_no_owner(tmp_path):
    assert Owner(tmp_path / "owner.json").load() is None


def test_save_then_load(tmp_path):
    owner = Owner(tmp_path / "data" / "owner.json")  # the folder is created on save
    owner.save(OwnerInfo(user_id=42, label="Nabh"))
    assert owner.load() == OwnerInfo(user_id=42, label="Nabh")


def test_corrupt_file_means_no_owner(tmp_path):
    path = tmp_path / "owner.json"
    path.write_text("not json", encoding="utf-8")
    assert Owner(path).load() is None