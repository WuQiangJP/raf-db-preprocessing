"""Tests for the annotation parsers, using hand-written fixtures.

The fixtures reproduce the exact official formats documented in
``rafdb_basic/README.txt`` so the parsers are pinned to the spec, not to whatever
a particular mirror happened to ship.
"""

from __future__ import annotations

import math

import pytest

from rafdb_prep.annotations import (
    parse_auto,
    parse_bbox,
    parse_label_file,
    parse_manual,
)
from rafdb_prep.errors import AnnotationParseError


def write(tmp_path, name: str, text: str):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


MANUAL_OK = "270.170\t330.696\r\n374.086\t302.670\r\n325.068\t401.369\r\n312.030\t445.782\r\n399.256\t424.842\r\n1\r\n0\r\n2\r\n"


class TestParseManual:
    def test_reads_five_landmarks_and_three_attributes(self, tmp_path):
        annotation, issues = parse_manual(write(tmp_path, "train_00001_manu_attri.txt", MANUAL_OK))
        assert len(annotation.landmarks) == 5
        assert not issues
        assert annotation.landmarks[0].x == pytest.approx(270.170)
        assert annotation.landmarks[4].y == pytest.approx(424.842)

    def test_maps_attribute_ids_to_names(self, tmp_path):
        annotation, _ = parse_manual(write(tmp_path, "a.txt", MANUAL_OK))
        assert (annotation.gender, annotation.race, annotation.age_range) == ("female", "caucasian", "20-39")

    @pytest.mark.parametrize(
        "gender,race,age,expected",
        [
            (0, 1, 0, ("male", "african-american", "0-3")),
            (1, 2, 1, ("female", "asian", "4-19")),
            (2, 0, 3, ("unsure", "caucasian", "40-69")),
            (2, 2, 4, ("unsure", "asian", "70+")),
        ],
    )
    def test_full_attribute_table(self, tmp_path, gender, race, age, expected):
        text = MANUAL_OK.rsplit("\r\n", 4)[0] + f"\r\n{gender}\r\n{race}\r\n{age}\r\n"
        annotation, _ = parse_manual(write(tmp_path, "a.txt", text))
        assert (annotation.gender, annotation.race, annotation.age_range) == expected

    def test_wrong_line_count_raises(self, tmp_path):
        with pytest.raises(AnnotationParseError):
            parse_manual(write(tmp_path, "a.txt", "1 2\r\n3 4\r\n"))

    def test_out_of_range_attribute_is_reported_not_fatal(self, tmp_path):
        text = MANUAL_OK.rsplit("\r\n", 4)[0] + "\r\n9\r\n0\r\n2\r\n"
        annotation, issues = parse_manual(write(tmp_path, "a.txt", text))
        assert annotation.gender_id == 9
        assert issues
        assert "gender" in issues.messages[0]

    def test_blank_coordinate_becomes_nan_and_is_reported(self, tmp_path):
        text = MANUAL_OK.replace("270.170\t330.696", "\t330.696", 1)
        annotation, issues = parse_manual(write(tmp_path, "a.txt", text))
        assert math.isnan(annotation.landmarks[0].x)
        assert not annotation.landmarks[0].valid
        assert issues

    def test_trailing_star_is_tolerated(self, tmp_path):
        text = MANUAL_OK.replace("270.170", "270.170*", 1)
        annotation, _ = parse_manual(write(tmp_path, "a.txt", text))
        assert annotation.landmarks[0].x == pytest.approx(270.170)

    def test_blank_lines_are_ignored(self, tmp_path):
        text = MANUAL_OK.replace("\r\n", "\r\n\r\n", 1)
        annotation, _ = parse_manual(write(tmp_path, "a.txt", text))
        assert len(annotation.landmarks) == 5


class TestParseAuto:
    def test_reads_37_landmarks(self, tmp_path):
        text = "\n".join(f"{i}.5\t{i}.25" for i in range(37)) + "\n"
        annotation, issues = parse_auto(write(tmp_path, "train_00001_auto_attri.txt", text))
        assert len(annotation.landmarks) == 37
        assert not issues
        assert annotation.landmarks[36].x == pytest.approx(36.5)

    def test_wrong_row_count_raises(self, tmp_path):
        text = "\n".join(f"{i} {i}" for i in range(36)) + "\n"
        with pytest.raises(AnnotationParseError):
            parse_auto(write(tmp_path, "a.txt", text))

    def test_missing_pair_is_nan_with_issue(self, tmp_path):
        rows = [f"{i}.5\t{i}.25" for i in range(37)]
        rows[10] = "12.5"
        annotation, issues = parse_auto(write(tmp_path, "a.txt", "\n".join(rows) + "\n"))
        assert not annotation.landmarks[10].valid
        assert issues


class TestParseBbox:
    def test_reads_four_coordinates(self, tmp_path):
        bbox, issues = parse_bbox(write(tmp_path, "a.txt", "213.920090 199.133484 484.330719 526.302246 "))
        assert (bbox.x1, bbox.y1, bbox.x2, bbox.y2) == pytest.approx((213.920090, 199.133484, 484.330719, 526.302246))
        assert bbox.valid
        assert not issues

    def test_computes_extent(self, tmp_path):
        bbox, _ = parse_bbox(write(tmp_path, "a.txt", "10 20 40 80"))
        assert (bbox.width, bbox.height) == pytest.approx((30, 60))

    def test_degenerate_box_is_reported(self, tmp_path):
        bbox, issues = parse_bbox(write(tmp_path, "a.txt", "40 20 10 80"))
        assert not bbox.valid
        assert issues

    def test_too_few_tokens_raise(self, tmp_path):
        with pytest.raises(AnnotationParseError):
            parse_bbox(write(tmp_path, "a.txt", "1 2 3"))

    def test_extra_tokens_are_reported(self, tmp_path):
        bbox, issues = parse_bbox(write(tmp_path, "a.txt", "1 2 3 4 5"))
        assert bbox.valid
        assert issues


class TestParseLabelFile:
    def test_reads_name_to_label_pairs(self, tmp_path):
        path = write(tmp_path, "list_patition_label.txt", "train_00001.jpg 5\r\ntrain_00002.jpg 1\r\ntest_0001.jpg 4\r\n")
        mapping = parse_label_file(path)
        assert mapping == {"train_00001.jpg": 5, "train_00002.jpg": 1, "test_0001.jpg": 4}

    def test_duplicate_row_raises(self, tmp_path):
        path = write(tmp_path, "a.txt", "train_00001.jpg 5\ntrain_00001.jpg 6\n")
        with pytest.raises(AnnotationParseError):
            parse_label_file(path)

    def test_malformed_row_raises(self, tmp_path):
        path = write(tmp_path, "a.txt", "train_00001.jpg\n")
        with pytest.raises(AnnotationParseError):
            parse_label_file(path)

    def test_blank_lines_skipped(self, tmp_path):
        path = write(tmp_path, "a.txt", "\ntrain_00001.jpg 5\n\n")
        assert parse_label_file(path) == {"train_00001.jpg": 5}
