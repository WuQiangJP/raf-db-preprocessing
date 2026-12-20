"""RAF-DB preprocessing toolkit.

Prepares the Real-world Affective Faces Database (RAF-DB) for training:
a normalised metadata table, an ImageFolder tree, and a validated report.

The dataset itself is **not** included and is licensed for non-commercial
research only. See ``README.md`` and ``NOTICE.md``.
"""

from __future__ import annotations

from .constants import EMOTION_LABELS, OFFICIAL_COUNTS, TOTAL_IMAGES
from .errors import AnnotationParseError, LayoutError, RafdbError, ValidationError
from .layout import IndexedSample, RawLayout, index_archive
from .names import SampleKey, parse_sample_key
from .pipeline import PrepOptions, PrepStats, run_preprocessing

__all__ = [
    "AnnotationParseError",
    "EMOTION_LABELS",
    "IndexedSample",
    "LayoutError",
    "OFFICIAL_COUNTS",
    "PrepOptions",
    "PrepStats",
    "RafdbError",
    "RawLayout",
    "SampleKey",
    "TOTAL_IMAGES",
    "ValidationError",
    "index_archive",
    "parse_sample_key",
    "run_preprocessing",
]

__version__ = "0.1.0"
