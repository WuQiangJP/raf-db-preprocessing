"""End-to-end tests for the preprocessing pipeline on a synthetic archive."""

from __future__ import annotations

import csv
import json

import pytest

from rafdb_prep.pipeline import PrepOptions, run_preprocessing

KINDS_DIRS = {
    "original": "Image/original",
    "aligned": "Image/aligned",
    "manual": "Annotation/manual",
    "auto": "Annotation/auto",
    "bbox": "Annotation/boundingbox",
}

MANUAL_TEMPLATE = "\t".join(["12.5", "20.5"]) + "\n"

pytest.importorskip("PIL")


def _make_jpeg(path, size=(120, 90)):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (200, 120, 90)).save(path, format="JPEG")


def make_archive(root, samples):
    """samples: list of dicts with split, num, label, attrs."""
    base = root / "rafdb_basic"
    for relative in KINDS_DIRS.values():
        (base / relative).mkdir(parents=True, exist_ok=True)
    (base / "EmoLabel").mkdir(parents=True, exist_ok=True)

    label_rows = []
    for sample in samples:
        from rafdb_prep.names import SampleKey

        key = SampleKey(sample["split"], sample["num"])
        _make_jpeg(base / KINDS_DIRS["original"] / key.filename("original"), (160, 200))
        _make_jpeg(base / KINDS_DIRS["aligned"] / key.filename("aligned"), (100, 100))
        manual = base / KINDS_DIRS["manual"] / key.filename("manual")
        manual.parent.mkdir(parents=True, exist_ok=True)
        manual.write_text(MANUAL_TEMPLATE * 5 + "1\n0\n2\n", encoding="utf-8")
        auto = base / KINDS_DIRS["auto"] / key.filename("auto")
        auto.parent.mkdir(parents=True, exist_ok=True)
        auto.write_text("\n".join(f"{i}.0\t{i}.5" for i in range(37)) + "\n", encoding="utf-8")
        bbox = base / KINDS_DIRS["bbox"] / key.filename("bbox")
        bbox.parent.mkdir(parents=True, exist_ok=True)
        bbox.write_text("10 20 110 160 \n", encoding="utf-8")
        label_rows.append(f"{key.filename('original')} {sample['label']}")
    label_path = base / "EmoLabel/list_patition_label.txt"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(label_rows) + "\n", encoding="utf-8")
    return base


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class TestRunPreprocessing:
    def test_writes_metadata_and_imagefolder(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        stats = run_preprocessing(raw, PrepOptions(out_dir=out))

        assert stats.written == 1
        assert stats.skipped == 0
        rows = read_csv(out / "metadata" / "samples.csv")
        assert len(rows) == 1
        assert rows[0]["label_id"] == "4"
        assert rows[0]["label_name"] == "happiness"
        assert (out / "imagefolder/train/4_happiness/train_00001.jpg").is_file()

    def test_paths_are_relative_to_archive_root(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        row = read_csv(out / "metadata" / "samples.csv")[0]
        assert row["original_path"] == "Image/original/train_00001.jpg"
        assert row["aligned_path"] == "Image/aligned/train_00001_aligned.jpg"
        assert str(tmp_path) not in row["original_path"]

    def test_records_image_dimensions(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 1}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        row = read_csv(out / "metadata" / "samples.csv")[0]
        assert (row["width"], row["height"]) == ("160", "200")
        assert (row["aligned_width"], row["aligned_height"]) == ("100", "100")

    def test_records_attributes(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 1}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        row = read_csv(out / "metadata" / "samples.csv")[0]
        assert (row["gender"], row["race"], row["age_range"]) == ("female", "caucasian", "20-39")

    def test_records_bbox(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 1}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        row = read_csv(out / "metadata" / "samples.csv")[0]
        assert row["bbox_valid"] == "True"
        assert float(row["bbox_x2"]) == pytest.approx(110.0)

    def test_landmarks_csv_is_long_format(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 1}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        rows = read_csv(out / "metadata" / "landmarks.csv")
        assert len(rows) == 5 + 37
        assert {row["source"] for row in rows} == {"manual", "auto"}
        manual = [row for row in rows if row["source"] == "manual"]
        assert [int(row["idx"]) for row in manual] == [0, 1, 2, 3, 4]

    def test_synthetic_counts_do_not_match_official(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        stats = run_preprocessing(raw, PrepOptions(out_dir=out))
        assert stats.counts_match_official() == {"train": False, "test": False}
        meta = json.loads((out / "metadata" / "labels.json").read_text(encoding="utf-8"))
        assert meta["counts_match_official"]["train"] is False

    def test_label_json_carries_official_mapping(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        meta = json.loads((out / "metadata" / "labels.json").read_text(encoding="utf-8"))
        assert meta["label_mapping"] == {
            "1": "surprise", "2": "fear", "3": "disgust", "4": "happiness",
            "5": "sadness", "6": "anger", "7": "neutral",
        }
        assert meta["license"].startswith("Non-commercial")

    def test_report_is_written(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        report = json.loads((out / "reports" / "validation.json").read_text(encoding="utf-8"))
        assert report["complete"] is False  # one sample != 15339
        assert report["stats"]["written"] == 1
        assert "landmark_slots" in report
        assert "duplicates" in report

    def test_duplicate_report_flags_identical_images(self, tmp_path):
        # The fixture writes identical bytes for both samples, so they must collide.
        raw = make_archive(
            tmp_path / "raw",
            [{"split": "train", "num": 1, "label": 4}, {"split": "train", "num": 2, "label": 4}],
        )
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        duplicates = json.loads((out / "reports" / "duplicates.json").read_text(encoding="utf-8"))
        assert duplicates["original"]["duplicate_groups"] == 1
        assert duplicates["original"]["duplicate_images"] == 2
        assert duplicates["original"]["cross_split_groups"] == 0

    def test_duplicate_report_flags_cross_split_leakage(self, tmp_path):
        raw = make_archive(
            tmp_path / "raw",
            [{"split": "train", "num": 1, "label": 4}, {"split": "test", "num": 1, "label": 4}],
        )
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        duplicates = json.loads((out / "reports" / "duplicates.json").read_text(encoding="utf-8"))
        assert duplicates["original"]["cross_split_groups"] == 1
        members = duplicates["original"]["groups"][0]["members"]
        assert {m["split"] for m in members} == {"train", "test"}

    def test_refuses_to_clobber_without_overwrite(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        with pytest.raises(Exception):
            run_preprocessing(raw, PrepOptions(out_dir=out))

    def test_overwrite_replaces_previous_output(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        stats = run_preprocessing(raw, PrepOptions(out_dir=out, overwrite=True))
        assert stats.written == 1

    def test_missing_artefact_goes_to_skipped_csv(self, tmp_path):
        raw = make_archive(
            tmp_path / "raw",
            [{"split": "train", "num": 1, "label": 4}, {"split": "train", "num": 2, "label": 4}],
        )
        (raw / "Annotation/auto/train_00002_auto_attri.txt").unlink()
        out = tmp_path / "out"
        stats = run_preprocessing(raw, PrepOptions(out_dir=out))
        assert (stats.written, stats.skipped) == (1, 1)
        skipped = read_csv(out / "metadata" / "skipped.csv")
        assert skipped[0]["image_id"] == "train_00002"
        assert "auto" in skipped[0]["reason"]

    def test_no_imagefolder_option(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out, write_imagefolder=False))
        assert not (out / "imagefolder").exists()
        assert (out / "metadata" / "samples.csv").is_file()

    def test_no_verify_option_skips_hashing(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out, verify_images=False))
        row = read_csv(out / "metadata" / "samples.csv")[0]
        assert row["sha256_original"] == ""
        assert row["width"] == "0"

    def test_limit_processes_subset(self, tmp_path):
        samples = [{"split": "train", "num": n, "label": 4} for n in range(1, 6)]
        raw = make_archive(tmp_path / "raw", samples)
        out = tmp_path / "out"
        stats = run_preprocessing(raw, PrepOptions(out_dir=out, limit=2))
        assert stats.written == 2

    def test_link_originals_creates_symlinks(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out, link_originals=True))
        link = out / "original/train/train_00001.jpg"
        assert link.is_symlink()

    def test_deterministic_hashes(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "train", "num": 1, "label": 4}])
        run_preprocessing(raw, PrepOptions(out_dir=tmp_path / "a"))
        run_preprocessing(raw, PrepOptions(out_dir=tmp_path / "b"))
        a = read_csv(tmp_path / "a/metadata/samples.csv")[0]["sha256_aligned"]
        b = read_csv(tmp_path / "b/metadata/samples.csv")[0]["sha256_aligned"]
        assert a == b and len(a) == 64

    def test_test_split_uses_four_digit_names(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [{"split": "test", "num": 1, "label": 5}])
        out = tmp_path / "out"
        run_preprocessing(raw, PrepOptions(out_dir=out))
        assert (out / "imagefolder/test/5_sadness/test_0001.jpg").is_file()

    def test_empty_archive_writes_headers(self, tmp_path):
        raw = make_archive(tmp_path / "raw", [])
        out = tmp_path / "out"
        stats = run_preprocessing(raw, PrepOptions(out_dir=out))
        assert stats.written == 0
        assert (out / "metadata" / "samples.csv").read_text(encoding="utf-8").startswith("image_id,split,")
