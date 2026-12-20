"""Tests for layout discovery and archive indexing.

Uses synthetic mini-archives so the logic is testable without the 1.56 GB dataset.
"""

from __future__ import annotations

import pytest

from rafdb_prep.errors import LayoutError
from rafdb_prep.layout import ARTEFACT_KINDS, RawLayout, index_archive, scan_unexpected_files
from rafdb_prep.names import SampleKey


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def make_archive(root, samples=((("train", 1), 4), (("test", 1), 5))):
    """Create a minimal archive with the official directory names.

    ``samples`` is a sequence of ``((split, num), label)`` pairs where ``split`` is
    ``"train"``/``"test"`` and ``num`` is the official 1-based sample number.
    Empty directories are still created, so an empty archive is discoverable.
    """
    base = root / "rafdb_basic"
    dirs = {
        "original": "Image/original",
        "aligned": "Image/aligned",
        "manual": "Annotation/manual",
        "auto": "Annotation/auto",
        "bbox": "Annotation/boundingbox",
    }
    for relative in dirs.values():
        (base / relative).mkdir(parents=True, exist_ok=True)
    (base / "EmoLabel").mkdir(parents=True, exist_ok=True)

    label_rows = []
    for (split, num), label in samples:
        key = SampleKey(split, num)
        for kind, relative in dirs.items():
            _touch(base / relative / key.filename(kind))
        label_rows.append(f"{key.filename('original')} {label}")

    (base / "EmoLabel/list_patition_label.txt").write_text(
        "\n".join(label_rows) + ("\n" if label_rows else ""), encoding="utf-8"
    )
    return base


class TestRawLayoutDiscovery:
    def test_finds_wrapper_directory(self, tmp_path):
        make_archive(tmp_path)
        layout = RawLayout.discover(tmp_path)
        assert layout.root.name == "rafdb_basic"

    def test_finds_flat_layout(self, tmp_path):
        base = make_archive(tmp_path)
        layout = RawLayout.discover(base)
        assert layout.root == base

    def test_missing_directory_raises(self, tmp_path):
        with pytest.raises(LayoutError):
            RawLayout.discover(tmp_path)

    def test_missing_label_file_raises(self, tmp_path):
        base = make_archive(tmp_path)
        (base / "EmoLabel/list_patition_label.txt").unlink()
        with pytest.raises(LayoutError):
            RawLayout.discover(tmp_path)

    def test_nonexistent_root_raises(self, tmp_path):
        with pytest.raises(LayoutError):
            RawLayout.discover(tmp_path / "nope")

    @pytest.mark.parametrize("kind", ARTEFACT_KINDS)
    def test_path_for_uses_official_names(self, tmp_path, kind):
        base = make_archive(tmp_path)
        layout = RawLayout.discover(base)
        path = layout.path_for(SampleKey("train", 1), kind)
        assert path.name == SampleKey("train", 1).filename(kind)
        assert path.is_file()


class TestIndexArchive:
    def test_indexes_complete_samples(self, tmp_path):
        base = make_archive(tmp_path, samples=((("train", 1), 4), (("test", 1), 5)))
        index = index_archive(RawLayout.discover(base))
        assert len(index.samples) == 2
        assert not index.incomplete
        assert index.label_count == 2

    def test_labels_come_from_the_label_file(self, tmp_path):
        base = make_archive(tmp_path, samples=((("train", 1), 7),))
        index = index_archive(RawLayout.discover(base))
        assert index.samples[0].label_id == 7

    def test_missing_artefact_is_reported_not_dropped(self, tmp_path):
        base = make_archive(tmp_path, samples=((("train", 1), 4),))
        (base / "Annotation/auto/train_00001_auto_attri.txt").unlink()
        index = index_archive(RawLayout.discover(base))
        assert not index.samples
        assert len(index.incomplete) == 1
        assert "auto" in index.incomplete[0].reason
        assert index.problems

    def test_per_class_counts_ignore_presence(self, tmp_path):
        base = make_archive(tmp_path, samples=((("train", 1), 4), (("train", 2), 4), (("train", 3), 1)))
        (base / "Annotation/auto/train_00001_auto_attri.txt").unlink()
        index = index_archive(RawLayout.discover(base))
        assert index.label_counts_by_split["train"] == {4: 2, 1: 1}

    def test_limit_stops_early(self, tmp_path):
        samples = tuple((("train", n), 4) for n in range(1, 11))
        base = make_archive(tmp_path, samples=samples)
        index = index_archive(RawLayout.discover(base), limit=4)
        assert len(index.samples) == 4

    def test_split_counts_are_separate(self, tmp_path):
        base = make_archive(tmp_path, samples=((("train", 1), 4), (("test", 1), 4)))
        index = index_archive(RawLayout.discover(base))
        assert index.label_counts_by_split["train"] == {4: 1}
        assert index.label_counts_by_split["test"] == {4: 1}


class TestScanUnexpectedFiles:
    def test_clean_archive_reports_nothing(self, tmp_path):
        base = make_archive(tmp_path)
        assert scan_unexpected_files(RawLayout.discover(base)) == []

    def test_extra_augmented_file_is_reported(self, tmp_path):
        base = make_archive(tmp_path)
        _touch(base / "Image/aligned/train_99999_aligned.jpg")
        unexpected = scan_unexpected_files(RawLayout.discover(base))
        assert len(unexpected) == 1
        assert "no matching label row" in unexpected[0]

    def test_unparseable_name_is_reported(self, tmp_path):
        base = make_archive(tmp_path)
        _touch(base / "Image/aligned/aug_101186_aligned.jpg")
        unexpected = scan_unexpected_files(RawLayout.discover(base))
        assert any("unparseable" in entry for entry in unexpected)
