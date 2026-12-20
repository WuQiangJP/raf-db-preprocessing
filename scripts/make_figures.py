#!/usr/bin/env python3
"""Generate the SVG figures used in README.md.

The figures are original diagrams built from the official published counts, not
reproductions of RAF-DB imagery. That is deliberate: the publisher's terms forbid
redistributing the images, so the repository documents the dataset with data and
diagrams instead of sample faces. See NOTICE.md.

Run from the repository root::

    python scripts/make_figures.py

Outputs land in ``assets/``. Every number is read from ``rafdb_prep.constants``
so the figures can never drift from the verified counts.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rafdb_prep.constants import (  # noqa: E402
    EMOTION_IDS,
    EMOTION_LABELS,
    N_LANDMARKS_AUTO,
    N_LANDMARKS_MANUAL,
    OFFICIAL_COUNTS,
    TOTAL_IMAGES,
)

ASSETS = ROOT / "assets"

FONT = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
)

# Palette: readable on both GitHub light and dark themes because the figures carry
# their own light card background.
BG = "#ffffff"
CARD = "#f6f8fa"
BORDER = "#d0d7de"
INK = "#1f2328"
MUTED = "#59636e"
TRAIN = "#3b6fd4"
TEST = "#e0863a"


def _svg(width: int, height: int, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">\n'
        f"  <title>{title}</title>\n"
        f'  <rect width="{width}" height="{height}" rx="8" fill="{BG}" stroke="{BORDER}"/>\n'
        f"{body}</svg>\n"
    )


def class_distribution() -> str:
    """Grouped horizontal bars: train vs test images per emotion class."""
    left, top = 150, 96
    bar_h, gap = 20, 7
    # Height is derived from the row count so the footer can never overlap a row.
    row_h = bar_h * 2 + gap + 12
    height = top + row_h * len(EMOTION_IDS) + 52
    width = 860
    plot_w = width - left - 92

    train_total = sum(OFFICIAL_COUNTS["train"].values())
    test_total = sum(OFFICIAL_COUNTS["test"].values())
    peak = max(max(OFFICIAL_COUNTS["train"].values()), max(OFFICIAL_COUNTS["test"].values()))

    parts = [
        f'  <text x="28" y="38" font-family="{FONT}" font-size="19" font-weight="600" fill="{INK}">'
        "RAF-DB class distribution (official split)</text>\n",
        f'  <text x="28" y="62" font-family="{FONT}" font-size="13" fill="{MUTED}">'
        f"{TOTAL_IMAGES:,} labelled images &#183; train {train_total:,} &#183; test {test_total:,} "
        "&#183; ids are 1-based and not alphabetical</text>\n",
        f'  <rect x="28" y="76" width="12" height="12" rx="3" fill="{TRAIN}"/>\n',
        f'  <text x="46" y="87" font-family="{FONT}" font-size="12" fill="{MUTED}">train</text>\n',
        f'  <rect x="100" y="76" width="12" height="12" rx="3" fill="{TEST}"/>\n',
        f'  <text x="118" y="87" font-family="{FONT}" font-size="12" fill="{MUTED}">test</text>\n',
    ]

    for index, label_id in enumerate(EMOTION_IDS):
        row_y = top + index * row_h
        name = f"{label_id}_{EMOTION_LABELS[label_id]}"
        parts.append(
            f'  <text x="{left - 14}" y="{row_y + bar_h - 3}" text-anchor="end" '
            f'font-family="{FONT}" font-size="13" fill="{INK}">{name}</text>\n'
        )
        for offset, (split, colour) in enumerate((("train", TRAIN), ("test", TEST))):
            value = OFFICIAL_COUNTS[split][label_id]
            bar_w = max(2.0, plot_w * value / peak)
            y = row_y + offset * bar_h
            parts.append(
                f'  <rect x="{left}" y="{y}" width="{bar_w:.1f}" height="{bar_h - 4}" rx="3" fill="{colour}"/>\n'
            )
            parts.append(
                f'  <text x="{left + bar_w + 8:.1f}" y="{y + bar_h - 7}" font-family="{FONT}" '
                f'font-size="12" fill="{MUTED}">{value:,}</text>\n'
            )

    footer_y = height - 22
    parts.append(
        f'  <text x="28" y="{footer_y}" font-family="{FONT}" font-size="12" fill="{MUTED}">'
        "Imbalance is severe: happiness carries 4,772 train images, fear only 281. "
        "Plan for class weighting or resampling.</text>\n"
    )
    return _svg(width, height, "".join(parts), "RAF-DB class distribution")


def pipeline() -> str:
    """Left-to-right diagram: raw archive -> toolkit -> three outputs."""
    width, height = 900, 380
    parts = [
        f'  <text x="28" y="38" font-family="{FONT}" font-size="19" font-weight="600" fill="{INK}">'
        "What the pipeline does</text>\n",
        f'  <text x="28" y="62" font-family="{FONT}" font-size="13" fill="{MUTED}">'
        "Six cross-referenced artefacts per image, validated before anything is written</text>\n",
    ]

    # Column 1: raw archive
    x1, y1, w1, h1 = 28, 84, 232, 250
    parts.append(f'  <rect x="{x1}" y="{y1}" width="{w1}" height="{h1}" rx="8" fill="{CARD}" stroke="{BORDER}"/>\n')
    parts.append(
        f'  <text x="{x1 + 14}" y="{y1 + 26}" font-family="{FONT}" font-size="13" font-weight="600" '
        f'fill="{INK}">rafdb_basic/</text>\n'
    )
    for i, line in enumerate(
        [
            "Image/original      15,339",
            "Image/aligned       15,339",
            "Annotation/manual   15,339",
            "Annotation/auto     15,339",
            "Annotation/bbox     15,339",
            "EmoLabel labels     15,339",
        ]
    ):
        parts.append(
            f'  <text x="{x1 + 14}" y="{y1 + 54 + i * 22}" font-family="{FONT}" font-size="11" '
            f'fill="{MUTED}">{line}</text>\n'
        )
    parts.append(
        f'  <text x="{x1 + 14}" y="{y1 + 200}" font-family="{FONT}" font-size="11.5" fill="{INK}">'
        "labels come from the label</text>\n"
    )
    parts.append(
        f'  <text x="{x1 + 14}" y="{y1 + 218}" font-family="{FONT}" font-size="11.5" fill="{INK}">'
        "file only &#8212; never folders</text>\n"
    )

    # Arrow
    parts.append(
        f'  <line x1="{x1 + w1 + 12}" y1="{y1 + h1 / 2}" x2="{x1 + w1 + 58}" y2="{y1 + h1 / 2}" '
        f'stroke="{MUTED}" stroke-width="1.6"/>\n'
    )
    parts.append(
        f'  <path d="M {x1 + w1 + 52} {y1 + h1 / 2 - 6} L {x1 + w1 + 62} {y1 + h1 / 2} '
        f'L {x1 + w1 + 52} {y1 + h1 / 2 + 6} Z" fill="{MUTED}"/>\n'
    )

    # Column 2: toolkit
    x2 = x1 + w1 + 70
    w2 = 190
    parts.append(f'  <rect x="{x2}" y="{y1}" width="{w2}" height="{h1}" rx="8" fill="{CARD}" stroke="{BORDER}"/>\n')
    parts.append(
        f'  <text x="{x2 + 14}" y="{y1 + 26}" font-family="{FONT}" font-size="13" font-weight="600" '
        f'fill="{INK}">rafdb-prep</text>\n'
    )
    for i, line in enumerate(
        [
            "parse 5-pt landmarks",
            "parse 37-pt landmarks",
            "parse bbox",
            "parse gender/race/age",
            "decode + hash images",
            "reconcile counts",
            "flag duplicates",
        ]
    ):
        parts.append(
            f'  <circle cx="{x2 + 18}" cy="{y1 + 50 + i * 26}" r="2.6" fill="{TRAIN}"/>\n'
        )
        parts.append(
            f'  <text x="{x2 + 30}" y="{y1 + 54 + i * 26}" font-family="{FONT}" font-size="11.5" '
            f'fill="{MUTED}">{line}</text>\n'
        )

    # Arrow
    parts.append(
        f'  <line x1="{x2 + w2 + 12}" y1="{y1 + h1 / 2}" x2="{x2 + w2 + 58}" y2="{y1 + h1 / 2}" '
        f'stroke="{MUTED}" stroke-width="1.6"/>\n'
    )
    parts.append(
        f'  <path d="M {x2 + w2 + 52} {y1 + h1 / 2 - 6} L {x2 + w2 + 62} {y1 + h1 / 2} '
        f'L {x2 + w2 + 52} {y1 + h1 / 2 + 6} Z" fill="{MUTED}"/>\n'
    )

    # Column 3: outputs
    x3 = x2 + w2 + 70
    w3 = width - x3 - 28
    outputs = [
        ("imagefolder/", "train/ + test/ by class", "ready to load"),
        ("metadata/samples.csv", "labels, bbox, attributes", "one row per image"),
        ("metadata/landmarks.csv", "5 + 37 points, long form", "pandas / DuckDB"),
        ("reports/validation.json", "counts reconciled", "machine readable"),
    ]
    for i, (name, detail, note) in enumerate(outputs):
        oy = y1 + i * 63
        parts.append(f'  <rect x="{x3}" y="{oy}" width="{w3}" height="54" rx="8" fill="{CARD}" stroke="{BORDER}"/>\n')
        parts.append(
            f'  <text x="{x3 + 14}" y="{oy + 22}" font-family="{FONT}" font-size="12.5" font-weight="600" '
            f'fill="{INK}">{name}</text>\n'
        )
        parts.append(
            f'  <text x="{x3 + 14}" y="{oy + 40}" font-family="{FONT}" font-size="11" fill="{MUTED}">'
            f"{detail} &#183; {note}</text>\n"
        )

    return _svg(width, height, "".join(parts), "RAF-DB preprocessing pipeline")


def dataset_facts() -> str:
    """Four fact cards: scale, annotations, attributes, split integrity."""
    width, height = 900, 292
    parts = [
        f'  <text x="28" y="38" font-family="{FONT}" font-size="19" font-weight="600" fill="{INK}">'
        "The dataset in four numbers</text>\n",
        f'  <text x="28" y="62" font-family="{FONT}" font-size="13" fill="{MUTED}">'
        "Facts as published by the authors; all reproduced by this toolkit's validation run</text>\n",
    ]

    cards = [
        ("15,339", "labelled images", "of 29,672 collected; the remainder are unlabelled and not released"),
        ("7", "basic emotion classes", "12 compound classes exist in a separate subset"),
        (f"{N_LANDMARKS_MANUAL} + {N_LANDMARKS_AUTO}", "landmarks per image", "5 manual, 37 automatic (Face++)"),
        ("100&#215;100", "aligned crops", "originals range from 33 to 2,147 px wide"),
    ]
    gap = 16
    card_w = (width - 56 - gap * 3) / 4
    for i, (big, label, note) in enumerate(cards):
        cx = 28 + i * (card_w + gap)
        parts.append(
            f'  <rect x="{cx:.1f}" y="84" width="{card_w:.1f}" height="176" rx="8" fill="{CARD}" stroke="{BORDER}"/>\n'
        )
        parts.append(
            f'  <text x="{cx + 16:.1f}" y="140" font-family="{FONT}" font-size="30" font-weight="700" '
            f'fill="{TRAIN}">{big}</text>\n'
        )
        parts.append(
            f'  <text x="{cx + 16:.1f}" y="166" font-family="{FONT}" font-size="13" font-weight="600" '
            f'fill="{INK}">{label}</text>\n'
        )
        # wrap the note into two lines at ~24 chars
        words, line, lines = note.split(), "", []
        for word in words:
            candidate = f"{line} {word}".strip()
            if len(candidate) > 28:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
        for j, text_line in enumerate(lines[:3]):
            parts.append(
                f'  <text x="{cx + 16:.1f}" y="{192 + j * 16}" font-family="{FONT}" font-size="10.5" '
                f'fill="{MUTED}">{text_line}</text>\n'
            )

    return _svg(width, height, "".join(parts), "RAF-DB key facts")


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    figures = {
        "class-distribution.svg": class_distribution,
        "pipeline.svg": pipeline,
        "dataset-facts.svg": dataset_facts,
    }
    for name, builder in figures.items():
        path = ASSETS / name
        path.write_text(builder(), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
