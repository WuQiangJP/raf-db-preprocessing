"""Discovery and integrity checks for the official RAF-DB archive.

The preprocessor accepts either

* the full archive as published (``rafdb_basic/`` with five sibling directories), or
* a trimmed tree that only carries the directories it needs.

Nothing is inferred from directory names alone: each artefact is looked up by the
file name derived from :class:`rafdb_prep.names.SampleKey`, so a mirror that
renamed or re-cut files fails loudly instead of producing a silently wrong set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .constants import LABEL_FILE, RAW_DIRS
from .errors import LayoutError
from .names import SampleKey, parse_sample_key

ARTEFACT_KINDS: tuple[str, ...] = ("original", "aligned", "manual", "auto", "bbox")


@dataclass(frozen=True)
class RawLayout:
    """Resolved on-disk locations of the official archive."""

    root: Path
    images_original: Path
    images_aligned: Path
    annotations_manual: Path
    annotations_auto: Path
    annotations_bbox: Path
    label_file: Path

    @classmethod
    def discover(cls, root: Path | str) -> "RawLayout":
        """Locate the archive root, tolerating one wrapper directory."""
        base = Path(root).expanduser().resolve()
        if not base.is_dir():
            raise LayoutError(f"raw directory does not exist: {base}")

        candidates = [base]
        candidates.extend(sorted(p for p in base.iterdir() if p.is_dir() and p.name.lower() == "rafdb_basic"))

        for candidate in candidates:
            layout = cls._try_candidate(candidate)
            if layout is not None:
                return layout

        expected = ", ".join(RAW_DIRS.values())
        raise LayoutError(f"could not find a RAF-DB layout under {base}; expected {expected} and {LABEL_FILE}")

    @classmethod
    def _try_candidate(cls, candidate: Path) -> "RawLayout | None":
        paths = {key: candidate / rel for key, rel in RAW_DIRS.items()}
        label_file = candidate / LABEL_FILE
        for path in paths.values():
            if not path.is_dir():
                return None
        if not label_file.is_file():
            return None
        return cls(
            root=candidate,
            images_original=paths["original"],
            images_aligned=paths["aligned"],
            annotations_manual=paths["manual"],
            annotations_auto=paths["auto"],
            annotations_bbox=paths["bbox"],
            label_file=label_file,
        )

    def dir_for(self, kind: str) -> Path:
        try:
            return {
                "original": self.images_original,
                "aligned": self.images_aligned,
                "manual": self.annotations_manual,
                "auto": self.annotations_auto,
                "bbox": self.annotations_bbox,
            }[kind]
        except KeyError:
            raise LayoutError(f"unknown artefact kind {kind!r}") from None

    def path_for(self, key: SampleKey, kind: str) -> Path:
        return self.dir_for(kind) / key.filename(kind)


@dataclass(frozen=True)
class IndexedSample:
    """One sample with every artefact path resolved, before parsing."""

    key: SampleKey
    label_id: int
    paths: dict[str, Path]

    @property
    def image_id(self) -> str:
        return self.key.image_id

    @property
    def split(self) -> str:
        return self.key.split


@dataclass(frozen=True)
class IncompleteSample:
    """A label row whose artefacts are not all present on disk."""

    key: SampleKey
    missing: tuple[str, ...]

    @property
    def reason(self) -> str:
        return "missing artefact(s): " + ", ".join(self.missing)


@dataclass
class ArchiveIndex:
    """Result of cross-referencing the label file against the directories."""

    layout: RawLayout
    samples: list[IndexedSample] = field(default_factory=list)
    incomplete: list[IncompleteSample] = field(default_factory=list)
    label_count: int = 0
    label_counts_by_split: dict[str, dict[int, int]] = field(default_factory=dict)
    unparseable_label_rows: list[str] = field(default_factory=list)

    @property
    def problems(self) -> list[str]:
        issues = list(self.unparseable_label_rows)
        issues.extend(f"{item.key.image_id}: {item.reason}" for item in self.incomplete)
        return issues


def index_archive(layout: RawLayout, limit: int | None = None) -> ArchiveIndex:
    """Cross-reference the label file against the five artefact directories.

    Labels come exclusively from ``EmoLabel/list_patition_label.txt``. Samples
    whose artefacts are missing are reported in ``incomplete`` rather than
    dropped, so the caller can write them to ``skipped.csv`` with a reason.
    """
    from .annotations import parse_label_file

    label_map = parse_label_file(layout.label_file)
    index = ArchiveIndex(layout=layout, label_count=len(label_map))
    index.label_counts_by_split = {"train": {}, "test": {}}

    by_split: dict[str, list[SampleKey]] = {"train": [], "test": []}
    for filename in label_map:
        try:
            key = parse_sample_key(filename, "original")
        except LayoutError as exc:
            index.unparseable_label_rows.append(str(exc))
            continue
        by_split[key.split].append(key)

    for split in ("train", "test"):
        for key in sorted(by_split[split]):
            label_id = label_map[key.filename("original")]
            counts = index.label_counts_by_split[split]
            counts[label_id] = counts.get(label_id, 0) + 1

            missing = tuple(kind for kind in ARTEFACT_KINDS if not layout.path_for(key, kind).is_file())
            if missing:
                index.incomplete.append(IncompleteSample(key=key, missing=missing))
                continue
            index.samples.append(
                IndexedSample(key=key, label_id=label_id, paths={kind: layout.path_for(key, kind) for kind in ARTEFACT_KINDS})
            )
            if limit is not None and len(index.samples) >= limit:
                return index
    return index


def scan_unexpected_files(layout: RawLayout, label_keys: set[SampleKey] | None = None) -> list[str]:
    """Report files in the five directories that the label file does not cover.

    A repack that ships extra augmented copies shows up here. Reported, never
    deleted: the caller decides.
    """
    from .annotations import parse_label_file

    if label_keys is None:
        label_keys = {parse_sample_key(name, "original") for name in parse_label_file(layout.label_file)}

    unexpected: list[str] = []
    for kind in ARTEFACT_KINDS:
        directory = layout.dir_for(kind)
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                unexpected.append(f"{kind}: {path.name} (not a regular file)")
                continue
            try:
                key = parse_sample_key(path.name, kind)
            except LayoutError:
                unexpected.append(f"{kind}: {path.name} (unparseable name)")
                continue
            if key not in label_keys:
                unexpected.append(f"{kind}: {path.name} (no matching label row)")
    return unexpected
