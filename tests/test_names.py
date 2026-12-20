"""Tests for name normalisation and the official label mapping."""

from __future__ import annotations

import pytest

from rafdb_prep.constants import EMOTION_LABELS
from rafdb_prep.errors import LayoutError
from rafdb_prep.names import SampleKey, class_folder_name, parse_sample_key


class TestSampleKey:
    def test_train_ids_are_five_digits(self):
        key = SampleKey(split="train", num=1)
        assert key.image_id == "train_00001"

    def test_test_ids_are_four_digits(self):
        key = SampleKey(split="test", num=1)
        assert key.image_id == "test_0001"

    def test_rejects_unknown_split(self):
        with pytest.raises(LayoutError):
            SampleKey(split="validation", num=1)

    def test_rejects_zero_index(self):
        with pytest.raises(LayoutError):
            SampleKey(split="train", num=0)

    def test_sorting_is_numeric(self):
        keys = [SampleKey("train", 10), SampleKey("train", 2), SampleKey("train", 1)]
        assert [k.num for k in sorted(keys)] == [1, 2, 10]

    @pytest.mark.parametrize(
        "kind,expected",
        [
            ("original", "train_00007.jpg"),
            ("aligned", "train_00007_aligned.jpg"),
            ("manual", "train_00007_manu_attri.txt"),
            ("auto", "train_00007_auto_attri.txt"),
            ("bbox", "train_00007_boundingbox.txt"),
        ],
    )
    def test_filename_per_artefact(self, kind, expected):
        assert SampleKey("train", 7).filename(kind) == expected

    def test_filename_test_split_padding(self):
        assert SampleKey("test", 7).filename("aligned") == "test_0007_aligned.jpg"

    def test_unknown_artefact_kind(self):
        with pytest.raises(LayoutError):
            SampleKey("train", 7).filename("mask")


class TestParseSampleKey:
    @pytest.mark.parametrize("kind", ["original", "aligned", "manual", "auto", "bbox"])
    def test_round_trip_all_kinds(self, kind):
        key = SampleKey("train", 123)
        assert parse_sample_key(key.filename(kind), kind) == key

    def test_round_trip_test_split(self):
        key = SampleKey("test", 3068)
        assert parse_sample_key(key.filename("manual"), "manual") == key

    def test_accepts_path_prefix(self):
        assert parse_sample_key("Annotation/manual/train_00001_manu_attri.txt", "manual").num == 1

    def test_rejects_wrong_suffix(self):
        with pytest.raises(LayoutError):
            parse_sample_key("train_00001.jpg", "aligned")

    def test_rejects_unparseable_stem(self):
        with pytest.raises(LayoutError):
            parse_sample_key("aug_101186_aligned.jpg", "aligned")


class TestClassFolderName:
    def test_prefix_keeps_id_order(self):
        names = [class_folder_name(i, EMOTION_LABELS[i]) for i in range(1, 8)]
        assert names == sorted(names)

    def test_names_are_readable(self):
        assert class_folder_name(4, "happiness") == "4_happiness"


class TestLabelMapping:
    def test_ids_are_one_based_and_not_alphabetical(self):
        # Transcribing the official README: 1 surprise ... 7 neutral.
        assert EMOTION_LABELS[1] == "surprise"
        assert EMOTION_LABELS[4] == "happiness"
        assert EMOTION_LABELS[7] == "neutral"

    def test_all_seven_classes_present(self):
        assert sorted(EMOTION_LABELS) == [1, 2, 3, 4, 5, 6, 7]
