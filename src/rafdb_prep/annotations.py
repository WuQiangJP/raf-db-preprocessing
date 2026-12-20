"""Parsers for the official RAF-DB annotation files.

Formats, from ``rafdb_basic/README.txt``:

``Annotation/manual/train_00001_manu_attri.txt`` -- 8 lines::

    270.170\t330.696      x, y of 5 landmarks (levator labii? no: eye centres,
    374.086\t302.670       nose tip, mouth corners) -- tab separated
    ...
    1                     gender: 0 male, 1 female, 2 unsure
    0                     race:   0 caucasian, 1 african-american, 2 asian
    2                     age:    0 (0-3), 1 (4-19), 2 (20-39), 3 (40-69), 4 (70+)

``Annotation/auto/train_00001_auto_attri.txt`` -- 37 lines of ``x\ty``.

``Annotation/boundingbox/train_00001_boundingbox.txt`` -- one line of four
space-separated floats ``x1 y1 x2 y2``.

The autodetected landmarks come from the Face++ API and are sometimes written
with a trailing ``*`` or missing; individual coordinate pairs can be blank. Those
cases are reported as ``NaN`` rather than silently dropped, so downstream code
can decide.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from .constants import AGE_LABELS, GENDER_LABELS, N_LANDMARKS_AUTO, N_LANDMARKS_MANUAL, RACE_LABELS
from .errors import AnnotationParseError


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float

    @property
    def valid(self) -> bool:
        return not (math.isnan(self.x) or math.isnan(self.y))


_NAN = Landmark(float("nan"), float("nan"))


@dataclass(frozen=True)
class ManualAnnotation:
    """Contents of one ``*_manu_attri.txt`` file."""

    landmarks: tuple[Landmark, ...]
    gender_id: int
    race_id: int
    age_id: int

    @property
    def gender(self) -> str:
        return GENDER_LABELS[self.gender_id]

    @property
    def race(self) -> str:
        return RACE_LABELS[self.race_id]

    @property
    def age_range(self) -> str:
        return AGE_LABELS[self.age_id]


@dataclass(frozen=True)
class AutoAnnotation:
    """Contents of one ``*_auto_attri.txt`` file."""

    landmarks: tuple[Landmark, ...]


@dataclass(frozen=True)
class BoundingBox:
    """Contents of one ``*_boundingbox.txt`` file, in original-image pixels."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def valid(self) -> bool:
        values = (self.x1, self.y1, self.x2, self.y2)
        if any(math.isnan(v) for v in values):
            return False
        return self.x2 > self.x1 and self.y2 > self.y1


@dataclass
class ParseIssues:
    """Non-fatal problems accumulated while parsing a single sample."""

    messages: list[str] = field(default_factory=list)

    def add(self, message: str) -> None:
        self.messages.append(message)

    def __bool__(self) -> bool:
        return bool(self.messages)


def _to_int(token: str, where: str) -> int:
    try:
        return int(token)
    except ValueError as exc:
        raise AnnotationParseError(f"{where}: expected an integer, got {token!r}") from exc


def _to_float(token: str, where: str, allow_bad: bool = False) -> float:
    cleaned = token.strip().rstrip("*")
    if not cleaned:
        if allow_bad:
            return float("nan")
        raise AnnotationParseError(f"{where}: empty numeric field")
    try:
        return float(cleaned)
    except ValueError as exc:
        if allow_bad:
            return float("nan")
        raise AnnotationParseError(f"{where}: expected a float, got {token!r}") from exc


def parse_manual(path: Path) -> tuple[ManualAnnotation, ParseIssues]:
    """Parse an official ``*_manu_attri.txt`` file."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    lines = [ln for ln in lines if ln != ""]
    issues = ParseIssues()
    expected = N_LANDMARKS_MANUAL + 3
    if len(lines) != expected:
        raise AnnotationParseError(f"{path.name}: expected {expected} non-empty lines, got {len(lines)}")

    landmarks: list[Landmark] = []
    for idx in range(N_LANDMARKS_MANUAL):
        parts = lines[idx].split()
        if len(parts) != 2:
            issues.add(f"landmark {idx}: expected 2 values, got {len(parts)}")
            landmarks.append(_NAN)
            continue
        landmarks.append(
            Landmark(_to_float(parts[0], f"{path.name} landmark {idx}", True),
                     _to_float(parts[1], f"{path.name} landmark {idx}", True))
        )

    gender = _to_int(lines[N_LANDMARKS_MANUAL], f"{path.name} gender")
    race = _to_int(lines[N_LANDMARKS_MANUAL + 1], f"{path.name} race")
    age = _to_int(lines[N_LANDMARKS_MANUAL + 2], f"{path.name} age")
    for value, table, name in ((gender, GENDER_LABELS, "gender"), (race, RACE_LABELS, "race"), (age, AGE_LABELS, "age")):
        if value not in table:
            issues.add(f"{name} id {value} outside the official range")

    return ManualAnnotation(tuple(landmarks), gender, race, age), issues


def parse_auto(path: Path) -> tuple[AutoAnnotation, ParseIssues]:
    """Parse an official ``*_auto_attri.txt`` file (37 landmark pairs)."""
    raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [ln.strip() for ln in raw if ln.strip() != ""]
    issues = ParseIssues()
    if len(lines) != N_LANDMARKS_AUTO:
        issues.add(f"{path.name}: expected {N_LANDMARKS_AUTO} landmarks, got {len(lines)}")
    landmarks: list[Landmark] = []
    for idx, line in enumerate(lines):
        parts = line.split()
        if len(parts) != 2:
            issues.add(f"{path.name} landmark {idx}: expected 2 values, got {len(parts)}")
            landmarks.append(_NAN)
            continue
        landmarks.append(
            Landmark(_to_float(parts[0], f"{path.name} landmark {idx}", True),
                     _to_float(parts[1], f"{path.name} landmark {idx}", True))
        )
    if len(lines) != N_LANDMARKS_AUTO:
        raise AnnotationParseError(
            f"{path.name}: expected {N_LANDMARKS_AUTO} landmark rows, got {len(lines)}"
        )
    return AutoAnnotation(tuple(landmarks)), issues


def parse_bbox(path: Path) -> tuple[BoundingBox, ParseIssues]:
    """Parse an official ``*_boundingbox.txt`` file."""
    issues = ParseIssues()
    tokens = path.read_text(encoding="utf-8", errors="replace").split()
    if len(tokens) < 4:
        raise AnnotationParseError(f"{path.name}: expected 4 coordinates, got {len(tokens)}")
    if len(tokens) > 4:
        issues.add(f"{path.name}: {len(tokens)} tokens, using the first 4")
    x1, y1, x2, y2 = (_to_float(t, f"{path.name} bbox", True) for t in tokens[:4])
    bbox = BoundingBox(x1, y1, x2, y2)
    if not bbox.valid:
        issues.add(f"{path.name}: degenerate bounding box {bbox}")
    return bbox, issues


def parse_label_file(path: Path) -> dict[str, int]:
    """Parse ``EmoLabel/list_patition_label.txt`` (note the official typo).

    Returns ``{"train_00001.jpg": 5, ...}``. Raises on duplicate or malformed rows,
    because a silently dropped row would shift a whole class.
    """
    mapping: dict[str, int] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise AnnotationParseError(f"{path.name}:{lineno}: expected '<name> <label>', got {line!r}")
        name, label_token = parts
        label = _to_int(label_token, f"{path.name}:{lineno}")
        if name in mapping:
            raise AnnotationParseError(f"{path.name}:{lineno}: duplicate entry for {name}")
        mapping[name] = label
    return mapping
