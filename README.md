# RAF-DB Preprocessing Toolkit

[![CI](https://github.com/WuQiangJP/raf-db-preprocessing/actions/workflows/ci.yml/badge.svg)](https://github.com/WuQiangJP/raf-db-preprocessing/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)
[![Dataset: non-commercial](https://img.shields.io/badge/dataset-non--commercial%20research-orange.svg)](NOTICE.md)

Turn the **RAF-DB** facial expression archive into a validated metadata table and a
training-ready `ImageFolder` tree — with the label mapping pinned to the official release and
every count reconciled before anything is written.

**Official dataset source** — Real-world Affective Faces Database (RAF-DB), PRIS group,
Beijing University of Posts and Telecommunications, by Shan Li and Weihong Deng:
<http://www.whdeng.cn/RAF/model1.html>

![RAF-DB sample images, from the official dataset page](http://whdeng.cn/RAF/RAF-DB.png)

<sub>Sample images are hosted by the dataset authors on the
[official RAF-DB page](http://www.whdeng.cn/RAF/model1.html) and linked here for reference
only — this repository does not redistribute them. RAF-DB is released for non-commercial
research and education; read [NOTICE.md](NOTICE.md) before use.</sub>

![RAF-DB key facts](assets/dataset-facts.svg)

## Why this exists

RAF-DB ships six cross-referenced artefacts per image plus a label file with non-obvious
numbering. The usual notebook gets three things wrong, and none of them fail loudly:

1. **Labels inherited from folder names.** RAF-DB uses 1-based ids in a *non-alphabetical*
   order — `1 surprise, 2 fear, 3 disgust, 4 happiness, 5 sadness, 6 anger, 7 neutral`.
   Public repacks renumber to `0..6` in a different order. Inheriting a repack's folder
   ordering shuffles the classes and still produces a plausible-looking accuracy.
2. **Samples dropped silently.** A missing or undecodable annotation gets skipped inside a
   loop and the dataset quietly shrinks.
3. **Hidden resizing.** Chains that resize on load make a reported result impossible to
   reproduce.

This toolkit fixes all three: labels come from `EmoLabel/list_patition_label.txt` only,
failures land in `skipped.csv` with a reason, and images are copied byte-for-byte with a
sha256 recorded for both the original and the aligned file.

![RAF-DB preprocessing pipeline](assets/pipeline.svg)

## Install

```bash
git clone https://github.com/WuQiangJP/raf-db-preprocessing.git
cd raf-db-preprocessing
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .
```

Python 3.10+. The only runtime dependency is Pillow.

## Get the data, then preprocess

One command, from nothing to a trainable tree:

```bash
python scripts/download.py --dest data/raw --out data/processed
```

The script prints the dataset licence, asks for confirmation, downloads the archive
(1.56 GB, resumable), verifies its integrity, extracts it, reconciles the per-class counts
against the official totals, and then runs the preprocessing. Add `--yes` to skip the prompt
in automation.

Already have the archive? Skip the download:

```bash
python scripts/download.py --archive /path/to/raf-db-full.zip --dest data/raw --out data/processed
```

Or run the two steps separately:

```bash
# 1. inspect only -- writes nothing, prints counts vs. official and any missing artefact
rafdb-prep --raw data/raw --inspect

# 2. full preprocessing
rafdb-prep --raw data/raw --out data/processed
```

Expected output on an intact archive:

```
written : 15339
skipped : 0
  train: {1: 1290, 2: 281, 3: 717, 4: 4772, 5: 1982, 6: 705, 7: 2524}
  test: {1: 329, 2: 74, 3: 160, 4: 1185, 5: 478, 6: 162, 7: 680}
matches official counts: {'train': True, 'test': True}
issues  : 0
```

A full run over 15,339 images takes about 27 seconds, hashing and decoding included.

### Where the download comes from

The official page asks for a university-affiliated email and issues an archive password by
mail; as of this writing it no longer carries self-service download links. For research
convenience `scripts/download.py` defaults to a public mirror that preserves the official
layout. That copy was checked against an independent second mirror: one aligned image was
byte-identical, and its label file reproduces the official per-class counts exactly. Use
`--url` for another source or `--archive` for a local file.

A mirror's own licence label does **not** override the publisher's terms. Read
[NOTICE.md](NOTICE.md) before deciding how you may use the result.

## Output layout

```
<out>/
├── imagefolder/                        # torchvision / timm ready
│   ├── train/1_surprise/*.jpg          #  12,271 aligned 100x100 crops
│   └── test/1_surprise/*.jpg           #   3,068 aligned 100x100 crops
├── metadata/
│   ├── samples.csv                     # one row per image
│   ├── landmarks.csv                   # long format: image_id, source, idx, x, y, valid
│   ├── labels.json                     # official id->name maps + count reconciliation
│   └── skipped.csv                     # only present when something failed
└── reports/
    ├── validation.json                 # run summary
    └── duplicates.json                 # byte-identical images, cross-split flagged
```

`samples.csv` columns: `image_id, split, label_id, label_name, original_path, aligned_path,
width, height, aligned_width, aligned_height, bbox_x1..bbox_y2, bbox_valid, gender_id, gender,
race_id, race, age_id, age_range, manual_landmarks_valid, auto_landmarks_valid,
sha256_original, sha256_aligned`.

Paths are stored relative to the archive root, so the table carries no local filesystem
layout and can be regenerated on another machine.

## Load the result

```python
from torchvision import datasets, transforms

train = datasets.ImageFolder(
    "data/processed/imagefolder/train",
    transform=transforms.Compose([transforms.ToTensor()]),
)

# ImageFolder sorts folders alphabetically. The `1_`..`7_` prefixes make that order equal
# to the official label ids, so class index == label id - 1.
assert train.classes == [
    "1_surprise", "2_fear", "3_disgust", "4_happiness",
    "5_sadness", "6_anger", "7_neutral",
]
```

Join the metadata:

```python
import pandas as pd

meta = pd.read_csv("data/processed/metadata/samples.csv").set_index("image_id")
row = meta.loc["train_00001"]
print(row["label_name"], row["bbox_x1"], row["gender"], row["age_range"])
```

Landmarks are long-format, which works with pandas, DuckDB and plain CSV tooling without
parsing embedded lists:

```python
lm = pd.read_csv("data/processed/metadata/landmarks.csv")
five_point = lm.query("source == 'manual'").pivot(
    index="image_id", columns="idx", values=["x", "y"]
)
```

## Class distribution

![RAF-DB class distribution](assets/class-distribution.svg)

| id | class | train | test | total |
|---:|---|---:|---:|---:|
| 1 | surprise | 1,290 | 329 | 1,619 |
| 2 | fear | 281 | 74 | 355 |
| 3 | disgust | 717 | 160 | 877 |
| 4 | happiness | 4,772 | 1,185 | 5,957 |
| 5 | sadness | 1,982 | 478 | 2,460 |
| 6 | anger | 705 | 162 | 867 |
| 7 | neutral | 2,524 | 680 | 3,204 |
| | **total** | **12,271** | **3,068** | **15,339** |

Happiness outnumbers fear by 17:1 in the training split. Plan for class weighting,
resampling, or a metric that survives imbalance.

## Two things the data will tell you, if you look

**The published split contains leakage.** Because every file is hashed, duplicates become
visible: the originals contain 12 groups of byte-identical images (27 files), and **3 of those
groups straddle the train/test boundary** — for example `train_08006` and `test_1969`.
Reported in `reports/duplicates.json`, never silently removed: dropping one side is a research
decision that belongs in your paper, not in a preprocessing script.

**The gender/race/age annotations are about people.** They are useful for fairness audits and
sensitive otherwise. Aggregate them; do not publish per-image attribute tables joined to
identifiable faces.

## Annotation formats

| File | Format |
|---|---|
| `*_manu_attri.txt` | 8 lines: 5 × `x<TAB>y`, then gender, race, age ids |
| `*_auto_attri.txt` | 37 lines of `x<TAB>y` (Face++) |
| `*_boundingbox.txt` | one line: `x1 y1 x2 y2` in original-image pixels |
| `list_patition_label.txt` | `<image_name> <label_id>` (the misspelling is official) |

Attribute encodings: gender `0 male / 1 female / 2 unsure`; race `0 caucasian /
1 african-american / 2 asian`; age `0 (0-3) / 1 (4-19) / 2 (20-39) / 3 (40-69) / 4 (70+)`.
All transcribed from the archive's own `README.txt` into `src/rafdb_prep/constants.py`.

## Expected archive layout

```
rafdb_basic/
├── Image/
│   ├── original/{train,test}_XXXXX.jpg            15,339 files
│   └── aligned/{train,test}_XXXXX_aligned.jpg     15,339 files, 100x100
├── Annotation/
│   ├── manual/*_manu_attri.txt                    5 landmarks + gender/race/age
│   ├── auto/*_auto_attri.txt                      37 landmarks
│   └── boundingbox/*_boundingbox.txt              x1 y1 x2 y2
└── EmoLabel/list_patition_label.txt                "<name> <label>" x 15,339
```

Both `--raw data/raw` and `--raw data/raw/rafdb_basic` work; the wrapper directory is
detected automatically. Anything that does not match the layout — renamed files, extra
augmented copies, a re-cut split — is reported rather than silently accepted.

## CLI reference

```
rafdb-prep --raw DIR --out DIR [options]

  --raw DIR             extracted RAF-DB archive
  --out DIR             output directory
  --limit N             process only the first N samples (smoke test)
  --overwrite           replace existing output directories
  --link-originals      also symlink the full-size originals
  --no-imagefolder      skip the ImageFolder tree
  --no-verify           skip decoding and hashing (fast, unvalidated)
  --inspect             report layout and counts only, write nothing
  --json                print the report as JSON
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

No network access and no dataset required: synthetic mini-archives exercise layout discovery,
every parser (including the malformed annotation shapes found in the real files), count
reconciliation, duplicate detection, the download script's integrity checks and licence gate,
and each CLI path.

## Repository contents

| Path | Purpose |
|---|---|
| `src/rafdb_prep/constants.py` | Official label/attribute maps, per-class counts, file names |
| `src/rafdb_prep/names.py` | Normalises the five official file-name patterns to `(split, num)` |
| `src/rafdb_prep/annotations.py` | Parsers for 5-point, 37-point, bbox and label files |
| `src/rafdb_prep/layout.py` | Archive discovery, label/artefact cross-indexing, stray-file scan |
| `src/rafdb_prep/pipeline.py` | Main flow: metadata tables, ImageFolder tree, reports |
| `src/rafdb_prep/__main__.py` | CLI entry point |
| `scripts/download.py` | Fetch + verify + extract + preprocess in one command |
| `scripts/make_figures.py` | Regenerates the SVG figures in `assets/` |
| `tests/` | Synthetic test suite, no dataset needed |

## Data is not included

`data/`, `*.zip` and `.tmp/` are gitignored. RAF-DB images are third-party content that the
publisher itself may not redistribute.

**The generated `metadata/*.csv` are derived data and must not be committed either.** They
contain per-image labels, bounding boxes, landmarks and per-subject gender/race/age
annotations — redistributing that is exactly what the terms prohibit ("any portion of the
images **and any portion of derived data**"). Generate them locally from your own download.

## Citation

If you use RAF-DB, cite the dataset authors:

```bibtex
@inproceedings{li2017reliable,
  title     = {Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression
               Recognition in the Wild},
  author    = {Li, Shan and Deng, Weihong and Du, JunPing},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {2584--2593},
  year      = {2017}
}

@article{li2019reliable,
  title   = {Reliable Crowdsourcing and Deep Locality-Preserving Learning for Unconstrained
             Facial Expression Recognition},
  author  = {Li, Shan and Deng, Weihong},
  journal = {IEEE Transactions on Image Processing},
  volume  = {28},
  number  = {1},
  pages   = {356--370},
  year    = {2019}
}
```

## Licence

Code: [MIT](LICENSE). Dataset: publisher's non-commercial research terms
([NOTICE.md](NOTICE.md)). These are separate — the MIT licence on this repository grants
nothing with respect to the images or their annotations.

## Keywords

`raf-db` · `rafdb` · `facial-expression-recognition` · `fer` · `emotion-recognition` ·
`dataset-preprocessing` · `pytorch` · `imagefolder` · `computer-vision` · `deep-learning`
