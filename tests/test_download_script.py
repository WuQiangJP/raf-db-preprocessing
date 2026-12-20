"""Tests for scripts/download.py.

The network path is not exercised; extraction, integrity checks and the licence
gate are, using a synthetic archive shaped like the real one.
"""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download.py"


def load_module():
    spec = importlib.util.spec_from_file_location("rafdb_download", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["rafdb_download"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def download():
    return load_module()


def _make_archive(path: Path, entries: int = 76701) -> Path:
    """Build a zip with the official directory names and padding entries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dirs = [
        "rafdb_basic/Image/original/",
        "rafdb_basic/Image/aligned/",
        "rafdb_basic/Annotation/manual/",
        "rafdb_basic/Annotation/auto/",
        "rafdb_basic/Annotation/boundingbox/",
    ]
    with zipfile.ZipFile(path, "w") as archive:
        for directory in dirs:
            archive.writestr(directory, "")
        archive.writestr("rafdb_basic/EmoLabel/list_patition_label.txt", "train_00001.jpg 4\n")
        for index in range(entries - len(dirs) - 1):
            archive.writestr(f"rafdb_basic/padding/{index:06d}.bin", b"")
    return path


class TestVerifyZip:
    def test_accepts_intact_archive(self, download, tmp_path):
        archive = _make_archive(tmp_path / "ok.zip")
        download._verify_zip(archive)  # must not raise

    def test_rejects_non_zip(self, download, tmp_path):
        path = tmp_path / "broken.zip"
        path.write_bytes(b"not a zip")
        with pytest.raises(SystemExit, match="not a valid zip"):
            download._verify_zip(path)

    def test_rejects_truncated_entry_count(self, download, tmp_path):
        archive = _make_archive(tmp_path / "short.zip", entries=500)
        with pytest.raises(SystemExit, match="incomplete"):
            download._verify_zip(archive)


class TestExtract:
    def test_finds_wrapper_root(self, download, tmp_path):
        archive = _make_archive(tmp_path / "ok.zip", entries=20)
        root = download._extract(archive, tmp_path / "raw")
        assert root.name == "rafdb_basic"
        assert (root / "EmoLabel/list_patition_label.txt").is_file()

    def test_rejects_wrong_layout(self, download, tmp_path):
        path = tmp_path / "wrong.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("something/else.txt", "x")
        with pytest.raises(SystemExit, match="does not match"):
            download._extract(path, tmp_path / "raw")


class TestLicenceGate:
    def test_refuses_without_confirmation_when_not_a_tty(self, download, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(sys, "stdin", type("T", (), {"isatty": lambda self: False})())
        code = download.main(["--archive", str(tmp_path / "missing.zip"), "--dest", str(tmp_path / "raw")])
        assert code == 2
        assert "refusing" in capsys.readouterr().err

    def test_licence_notice_states_non_commercial(self, download):
        assert "NON-COMMERCIAL" in download.LICENCE_NOTICE
        assert "whdeng.cn" in download.LICENCE_NOTICE

    def test_missing_local_archive_is_an_error(self, download, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "stdin", type("T", (), {"isatty": lambda self: False})())
        code = download.main(["--archive", str(tmp_path / "nope.zip"), "--dest", str(tmp_path / "raw"), "--yes"])
        assert code == 2


class TestMirrors:
    def test_default_mirror_is_a_kaggle_download_api(self, download):
        assert download.DEFAULT_MIRROR in download.MIRRORS
        assert download.MIRRORS[download.DEFAULT_MIRROR].startswith("https://www.kaggle.com/api/v1/datasets/download/")
