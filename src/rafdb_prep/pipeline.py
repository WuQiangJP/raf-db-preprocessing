"""The preprocessing pipeline: raw archive -> metadata tables + ImageFolder tree.

Outputs (under ``--out``)::

    metadata/samples.csv        one row per sample: label, bbox, attributes, sizes, hashes
    metadata/landmarks.csv      long format: image_id, source, idx, x, y, valid
    metadata/labels.json        official id -> name mappings and count reconciliation
    metadata/skipped.csv        samples dropped by validation, with the reason
    reports/validation.json     machine-readable run summary
    imagefolder/<split>/<id>_<name>/*.jpg    training-ready aligned crops (100x100)
    original/<split>/*.jpg      optional symlink tree over the original-size images

Design rules the code enforces rather than documents:

1. Labels come from ``EmoLabel/list_patition_label.txt`` only -- never from a
   directory name or a repack's folder ordering.
2. A sample with a missing or unreadable artefact lands in ``skipped.csv`` with a
   reason; it is never silently dropped and never guessed.
3. Images are copied byte-for-byte. No resizing, no re-encoding, no augmentation,
   so a published model can state exactly what it trained on.
4. Counts are reconciled against the official per-class totals and the result is
   written to the report, so a mismatch is visible instead of assumed away.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .annotations import parse_auto, parse_bbox, parse_manual
from .constants import (
    AGE_LABELS,
    EMOTION_IDS,
    EMOTION_LABELS,
    GENDER_LABELS,
    N_LANDMARKS_AUTO,
    N_LANDMARKS_MANUAL,
    OFFICIAL_COUNTS,
    OFFICIAL_SPLITS,
    RACE_LABELS,
    TOTAL_IMAGES,
)
from .errors import ValidationError
from .layout import IndexedSample, RawLayout, index_archive, scan_unexpected_files
from .names import class_folder_name

SAMPLE_FIELDS = [
    "image_id",
    "split",
    "label_id",
    "label_name",
    "original_path",
    "aligned_path",
    "width",
    "height",
    "aligned_width",
    "aligned_height",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "bbox_valid",
    "gender_id",
    "gender",
    "race_id",
    "race",
    "age_id",
    "age_range",
    "manual_landmarks_valid",
    "auto_landmarks_valid",
    "sha256_original",
    "sha256_aligned",
]

LANDMARK_FIELDS = ["image_id", "split", "source", "idx", "x", "y", "valid"]


@dataclass
class PrepOptions:
    """Knobs for :func:`run_preprocessing`."""

    out_dir: Path
    copy_images: bool = True
    write_imagefolder: bool = True
    link_originals: bool = False
    verify_images: bool = True
    limit: int | None = None
    overwrite: bool = False


@dataclass
class PrepStats:
    """Aggregate result of a run."""

    label_rows: int = 0
    written: int = 0
    skipped: int = 0
    per_class: dict[str, Counter] = field(default_factory=lambda: {s: Counter() for s in OFFICIAL_SPLITS})
    issues: list[str] = field(default_factory=list)
    landmark_slots: dict[str, list[Counter]] = field(default_factory=dict)

    def counts_match_official(self) -> dict[str, bool]:
        return {
            split: {label_id: self.per_class[split].get(label_id, 0) for label_id in EMOTION_IDS} == OFFICIAL_COUNTS[split]
            for split in OFFICIAL_SPLITS
        }

    def as_dict(self) -> dict:
        return {
            "label_rows": self.label_rows,
            "written": self.written,
            "skipped": self.skipped,
            "per_class": {split: {str(k): v for k, v in sorted(c.items())} for split, c in self.per_class.items()},
            "counts_match_official": self.counts_match_official(),
            "issue_count": len(self.issues),
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _duplicate_report(rows: list[dict]) -> dict:
    """Group samples by file hash and flag cross-split duplicates.

    RAF-DB ships a handful of byte-identical images, and several of those pairs
    straddle the official train/test split. That is leakage in the published
    split, not something this tool introduces, so it is reported rather than
    silently repaired: a caller who wants a clean split must drop one side and
    say so in their results.
    """
    report: dict[str, dict] = {}
    for column, label in (("sha256_original", "original"), ("sha256_aligned", "aligned")):
        groups: dict[str, list[dict]] = {}
        for row in rows:
            digest = row.get(column) or ""
            if not digest:
                continue
            groups.setdefault(digest, []).append(row)

        duplicates = []
        for digest, members in sorted(groups.items()):
            if len(members) < 2:
                continue
            splits = sorted({member["split"] for member in members})
            duplicates.append(
                {
                    "sha256": digest,
                    "count": len(members),
                    "cross_split": len(splits) > 1,
                    "members": [
                        {"image_id": m["image_id"], "split": m["split"], "label_id": int(m["label_id"])}
                        for m in members
                    ],
                }
            )
        report[label] = {
            "duplicate_groups": len(duplicates),
            "duplicate_images": sum(group["count"] for group in duplicates),
            "cross_split_groups": sum(1 for group in duplicates if group["cross_split"]),
            "groups": duplicates,
        }
    return report


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def _bbox_row(bbox) -> list:
    return [bbox.x1, bbox.y1, bbox.x2, bbox.y2, bbox.valid]


class _Outputs:
    """Owns the output tree; refuses to clobber unless told to."""

    def __init__(self, options: PrepOptions) -> None:
        self.options = options
        self.out = Path(options.out_dir)
        self.metadata = self.out / "metadata"
        self.reports = self.out / "reports"
        self.imagefolder = self.out / "imagefolder"
        self.originals = self.out / "original"

    def prepare(self) -> None:
        self.metadata.mkdir(parents=True, exist_ok=True)
        self.reports.mkdir(parents=True, exist_ok=True)
        if self.options.write_imagefolder:
            self._reset(self.imagefolder)
            for split in OFFICIAL_SPLITS:
                for label_id in EMOTION_IDS:
                    (self.imagefolder / split / class_folder_name(label_id, EMOTION_LABELS[label_id])).mkdir(
                        parents=True, exist_ok=True
                    )
        if self.options.link_originals:
            self._reset(self.originals)
            for split in OFFICIAL_SPLITS:
                (self.originals / split).mkdir(parents=True, exist_ok=True)

    def _reset(self, directory: Path) -> None:
        if directory.exists():
            if not self.options.overwrite:
                raise ValidationError(f"{directory} already exists; pass --overwrite to replace it")
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)


def _place(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if copy:
        shutil.copyfile(src, dst)
    else:
        dst.symlink_to(src.resolve())


def _process_sample(sample: IndexedSample, layout: RawLayout, options: PrepOptions) -> tuple[dict, list[dict], list[str]]:
    """Parse one sample; return (csv row, landmark rows, problems)."""
    problems: list[str] = []

    manual, manual_issues = parse_manual(sample.paths["manual"])
    auto, auto_issues = parse_auto(sample.paths["auto"])
    bbox, bbox_issues = parse_bbox(sample.paths["bbox"])
    for issues in (manual_issues, auto_issues, bbox_issues):
        problems.extend(issues.messages)

    width = height = aligned_width = aligned_height = 0
    sha_original = sha_aligned = ""
    if options.verify_images:
        try:
            width, height = _image_size(sample.paths["original"])
            aligned_width, aligned_height = _image_size(sample.paths["aligned"])
        except Exception as exc:  # corrupt JPEG or missing codec
            raise ValidationError(f"{sample.image_id}: image decode failed: {exc}") from exc
        sha_original = _sha256(sample.paths["original"])
        sha_aligned = _sha256(sample.paths["aligned"])

    row = {
        "image_id": sample.image_id,
        "split": sample.split,
        "label_id": sample.label_id,
        "label_name": EMOTION_LABELS[sample.label_id],
        # Paths are stored relative to the archive root so the table is portable
        # and carries no local filesystem layout.
        "original_path": sample.paths["original"].relative_to(layout.root).as_posix(),
        "aligned_path": sample.paths["aligned"].relative_to(layout.root).as_posix(),
        "width": width,
        "height": height,
        "aligned_width": aligned_width,
        "aligned_height": aligned_height,
        "bbox_x1": bbox.x1,
        "bbox_y1": bbox.y1,
        "bbox_x2": bbox.x2,
        "bbox_y2": bbox.y2,
        "bbox_valid": bbox.valid,
        "gender_id": manual.gender_id,
        "gender": manual.gender,
        "race_id": manual.race_id,
        "race": manual.race,
        "age_id": manual.age_id,
        "age_range": manual.age_range,
        "manual_landmarks_valid": sum(1 for point in manual.landmarks if point.valid),
        "auto_landmarks_valid": sum(1 for point in auto.landmarks if point.valid),
        "sha256_original": sha_original,
        "sha256_aligned": sha_aligned,
    }

    landmark_rows: list[dict] = []
    for source, landmarks in (("manual", manual.landmarks), ("auto", auto.landmarks)):
        for idx, point in enumerate(landmarks):
            landmark_rows.append(
                {
                    "image_id": sample.image_id,
                    "split": sample.split,
                    "source": source,
                    "idx": idx,
                    "x": f"{point.x:.3f}" if point.valid else "",
                    "y": f"{point.y:.3f}" if point.valid else "",
                    "valid": point.valid,
                }
            )
    return row, landmark_rows, problems


def run_preprocessing(raw_dir: Path | str, options: PrepOptions) -> PrepStats:
    """Run the pipeline end to end and write every output."""
    layout = RawLayout.discover(raw_dir)
    index = index_archive(layout, limit=options.limit)

    stats = PrepStats(label_rows=index.label_count)
    stats.issues.extend(index.problems)
    stats.landmark_slots = {
        "manual": [Counter() for _ in range(N_LANDMARKS_MANUAL)],
        "auto": [Counter() for _ in range(N_LANDMARKS_AUTO)],
    }
    for item in index.incomplete:
        stats.skipped += 1

    outputs = _Outputs(options)
    outputs.prepare()

    skipped_rows = [{"image_id": item.key.image_id, "reason": item.reason} for item in index.incomplete]
    written_rows: list[dict] = []

    with (outputs.metadata / "samples.csv").open("w", newline="", encoding="utf-8") as sample_handle, (
        outputs.metadata / "landmarks.csv"
    ).open("w", newline="", encoding="utf-8") as landmark_handle:
        sample_writer = csv.DictWriter(sample_handle, fieldnames=SAMPLE_FIELDS)
        sample_writer.writeheader()
        landmark_writer = csv.DictWriter(landmark_handle, fieldnames=LANDMARK_FIELDS)
        landmark_writer.writeheader()

        for sample in index.samples:
            try:
                row, landmark_rows, problems = _process_sample(sample, layout, options)
            except ValidationError as exc:
                stats.skipped += 1
                skipped_rows.append({"image_id": sample.image_id, "reason": str(exc)})
                continue

            sample_writer.writerow(row)
            landmark_writer.writerows(landmark_rows)
            written_rows.append(row)
            stats.written += 1
            stats.per_class[sample.split][sample.label_id] += 1
            if problems:
                stats.issues.extend(f"{sample.image_id}: {message}" for message in problems)

            for source in ("manual", "auto"):
                counters = stats.landmark_slots[source]
                for entry in landmark_rows:
                    if entry["source"] != source:
                        continue
                    counters[entry["idx"]]["valid" if entry["valid"] else "missing"] += 1

            if options.write_imagefolder:
                _place(
                    sample.paths["aligned"],
                    outputs.imagefolder / sample.split / class_folder_name(sample.label_id, EMOTION_LABELS[sample.label_id]) / f"{sample.image_id}.jpg",
                    copy=True,
                )
            if options.link_originals:
                _place(sample.paths["original"], outputs.originals / sample.split / f"{sample.image_id}.jpg", copy=False)

    if skipped_rows:
        with (outputs.metadata / "skipped.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "reason"])
            writer.writeheader()
            writer.writerows(skipped_rows)

    labels_meta = {
        "dataset": "RAF-DB (Real-world Affective Faces Database)",
        "source": "http://www.whdeng.cn/RAF/model1.html",
        "citation": "Li, Deng, Du. Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild. CVPR 2017.",
        "license": "Non-commercial research and education only. Images may not be redistributed.",
        "label_mapping": {str(k): v for k, v in sorted(EMOTION_LABELS.items())},
        "gender_mapping": {str(k): v for k, v in sorted(GENDER_LABELS.items())},
        "race_mapping": {str(k): v for k, v in sorted(RACE_LABELS.items())},
        "age_mapping": {str(k): v for k, v in sorted(AGE_LABELS.items())},
        "landmark_counts": {"manual": N_LANDMARKS_MANUAL, "auto": N_LANDMARKS_AUTO},
        "official_counts": {split: {str(k): v for k, v in sorted(c.items())} for split, c in OFFICIAL_COUNTS.items()},
        "processed_counts": {
            split: {str(k): stats.per_class[split].get(k, 0) for k in EMOTION_IDS} for split in OFFICIAL_SPLITS
        },
        "counts_match_official": stats.counts_match_official(),
    }
    (outputs.metadata / "labels.json").write_text(
        json.dumps(labels_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    duplicates = _duplicate_report(written_rows)
    (outputs.reports / "duplicates.json").write_text(
        json.dumps(duplicates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    expected = TOTAL_IMAGES if options.limit is None else options.limit
    report = {
        "raw_root": str(layout.root),
        "label_file": str(layout.label_file),
        "options": {
            "copy_images": options.copy_images,
            "write_imagefolder": options.write_imagefolder,
            "link_originals": options.link_originals,
            "verify_images": options.verify_images,
            "limit": options.limit,
        },
        "expected_samples": expected,
        "stats": stats.as_dict(),
        "complete": stats.written + stats.skipped >= expected,
        "unexpected_files": scan_unexpected_files(layout) if options.limit is None else [],
        "landmark_slots": {
            source: [{"valid": c["valid"], "missing": c["missing"]} for c in counters]
            for source, counters in stats.landmark_slots.items()
        },
        "duplicates": {
            "original": {k: duplicates["original"][k] for k in ("duplicate_groups", "duplicate_images", "cross_split_groups")},
            "aligned": {k: duplicates["aligned"][k] for k in ("duplicate_groups", "duplicate_images", "cross_split_groups")},
        },
        "issues": stats.issues,
    }
    (outputs.reports / "validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stats
