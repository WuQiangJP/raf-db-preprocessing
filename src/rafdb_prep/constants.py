"""Official RAF-DB constants.

Every value in this module is transcribed from ``rafdb_basic/README.txt`` and the
shipped ``EmoLabel/list_patition_label.txt``, not guessed. The label *ids* matter:
RAF-DB does **not** use the 0-based ImageNet-style ordering that many re-packs use,
and several public repacks renumber the classes, so always map through this table.
"""

from __future__ import annotations

OFFICIAL_SPLITS: tuple[str, ...] = ("train", "test")

#: Official emotion id -> name. Ids are 1-based and are *not* alphabetical.
EMOTION_LABELS: dict[int, str] = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happiness",
    5: "sadness",
    6: "anger",
    7: "neutral",
}

#: Stable ordering used for folder names and parquet categories.
EMOTION_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)

GENDER_LABELS: dict[int, str] = {0: "male", 1: "female", 2: "unsure"}
RACE_LABELS: dict[int, str] = {0: "caucasian", 1: "african-american", 2: "asian"}
AGE_LABELS: dict[int, str] = {0: "0-3", 1: "4-19", 2: "20-39", 3: "40-69", 4: "70+"}

#: Per-class image counts from the official release (train + test = 15339).
OFFICIAL_COUNTS: dict[str, dict[int, int]] = {
    "train": {1: 1290, 2: 281, 3: 717, 4: 4772, 5: 1982, 6: 705, 7: 2524},
    "test": {1: 329, 2: 74, 3: 160, 4: 1185, 5: 478, 6: 162, 7: 680},
}

TOTAL_IMAGES = 15339
N_LANDMARKS_MANUAL = 5
N_LANDMARKS_AUTO = 37

#: Sub-directories of the official archive.
RAW_DIRS = {
    "original": "Image/original",
    "aligned": "Image/aligned",
    "manual": "Annotation/manual",
    "auto": "Annotation/auto",
    "bbox": "Annotation/boundingbox",
}
LABEL_FILE = "EmoLabel/list_patition_label.txt"

#: File-name suffixes used by the official release.
SUFFIXES = {
    "original": ".jpg",
    "aligned": "_aligned.jpg",
    "manual": "_manu_attri.txt",
    "auto": "_auto_attri.txt",
    "bbox": "_boundingbox.txt",
}
