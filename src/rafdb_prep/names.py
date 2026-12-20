"""Image-name normalisation for the official RAF-DB naming scheme.

The official release stores the same sample under five different file names::

    Image/original/train_00001.jpg
    Image/aligned/train_00001_aligned.jpg
    Annotation/manual/train_00001_manu_attri.txt
    Annotation/auto/train_00001_auto_attri.txt
    Annotation/boundingbox/train_00001_boundingbox.txt
    EmoLabel/list_patition_label.txt -> "train_00001.jpg 5"

All of them collapse to the same key ``("train", 1)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .constants import SUFFIXES
from .errors import LayoutError

_STEM_RE = re.compile(r"^(?P<split>train|test)_(?P<num>\d+)$")


@dataclass(frozen=True, order=True)
class SampleKey:
    """A single RAF-DB sample, identified by split and zero-padded number."""

    split: str
    num: int

    def __post_init__(self) -> None:
        if self.split not in ("train", "test"):
            raise LayoutError(f"unknown split {self.split!r}")
        if self.num <= 0:
            raise LayoutError(f"invalid sample number {self.num}")

    @property
    def image_id(self) -> str:
        """Canonical id, e.g. ``train_00001``."""
        width = 5 if self.split == "train" else 4
        return f"{self.split}_{self.num:0{width}d}"

    def filename(self, kind: str) -> str:
        """Return the official file name for one artefact ``kind``."""
        try:
            suffix = SUFFIXES[kind]
        except KeyError:
            raise LayoutError(f"unknown artefact kind {kind!r}") from None
        stem = f"{self.split}_{self.num:05d}" if self.split == "train" else f"{self.split}_{self.num:04d}"
        return f"{stem}{suffix}"


def parse_sample_key(filename: str, kind: str = "original") -> SampleKey:
    """Parse any official RAF-DB file name into a :class:`SampleKey`."""
    name = filename.rsplit("/", 1)[-1]
    try:
        suffix = SUFFIXES[kind]
    except KeyError:
        raise LayoutError(f"unknown artefact kind {kind!r}") from None
    if kind == "original":
        stem = name[: -len(suffix)] if name.endswith(suffix) else name
    else:
        if not name.endswith(suffix):
            raise LayoutError(f"{filename!r} does not end with {suffix!r}")
        stem = name[: -len(suffix)]
    match = _STEM_RE.match(stem)
    if not match:
        raise LayoutError(f"cannot parse RAF-DB sample name {filename!r}")
    return SampleKey(split=match.group("split"), num=int(match.group("num")))


def class_folder_name(label_id: int, label_name: str) -> str:
    """Folder name for ImageFolder layouts.

    Prefixed with the official id so that alphabetical ordering by
    ``torchvision.datasets.ImageFolder`` still resolves to the official id order
    (``1_surprise`` < ``2_fear`` < ... < ``7_neutral``), while the folder itself
    says what the class means.
    """
    return f"{label_id}_{label_name}"
