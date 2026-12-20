"""Exception types raised by rafdb_prep."""

from __future__ import annotations


class RafdbError(Exception):
    """Base class for all package errors."""


class LayoutError(RafdbError):
    """The raw RAF-DB tree does not match the expected official layout."""


class AnnotationParseError(RafdbError):
    """A per-image annotation file could not be parsed."""


class ValidationError(RafdbError):
    """Integrity validation failed; details live in the report."""
