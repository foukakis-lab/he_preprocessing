"""Unit tests for the save helpers in he_preprocessing.io (no reference run)."""

import logging

import numpy as np
from PIL import Image

from he_preprocessing.io import save_img, save_thumbnail

LOGGER = "he_preprocessing.io"


def _arr(h=20, w=40):
    return np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)


def test_save_img_ndarray(tmp_path):
    arr = _arr()
    path = tmp_path / "a.png"
    save_img(arr, str(path))
    assert np.array_equal(np.asarray(Image.open(path)), arr)


def test_save_img_pil_creates_directory(tmp_path):
    arr = _arr()
    path = tmp_path / "sub" / "dir" / "a.png"
    save_img(Image.fromarray(arr), str(path))
    assert np.array_equal(np.asarray(Image.open(path)), arr)


def test_save_img_folder_joined_to_bare_filename(tmp_path):
    save_img(_arr(), "a.png", folder=str(tmp_path / "out"))
    assert (tmp_path / "out" / "a.png").exists()


def test_save_img_folder_replaces_directory_of_filepath(tmp_path):
    save_img(_arr(), "ignored/dir/a.png", folder=str(tmp_path / "out"))
    assert (tmp_path / "out" / "a.png").exists()
    assert not (tmp_path / "out" / "ignored").exists()


def test_save_img_error_logs_and_returns_none(tmp_path, caplog):
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        result = save_img(_arr(), str(tmp_path / "a.unknownext"))
    assert result is None
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    assert "Error saving image." in caplog.records[0].getMessage()


def test_save_thumbnail_size_and_directory(tmp_path):
    path = tmp_path / "new" / "thumb.png"
    save_thumbnail(Image.fromarray(_arr(20, 40)), 10, str(path))
    with Image.open(path) as im:
        assert im.size == (10, 5)


def test_save_thumbnail_accepts_ndarray(tmp_path):
    path = tmp_path / "thumb.png"
    save_thumbnail(_arr(40, 20), 10, str(path))
    with Image.open(path) as im:
        assert im.size == (5, 10)


def test_save_thumbnail_display_path_logs_info(tmp_path, caplog):
    path = tmp_path / "thumb.png"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        save_thumbnail(_arr(), 10, str(path), display_path=True)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.INFO, f"Saving thumbnail to: {path}")
    ]


def test_save_thumbnail_no_log_by_default(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        save_thumbnail(_arr(), 10, str(tmp_path / "t.png"))
    assert caplog.records == []


def test_save_thumbnail_error_logs_and_returns_none(tmp_path, caplog):
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        result = save_thumbnail(_arr(), 10, str(tmp_path / "t.unknownext"))
    assert result is None
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    assert "Error saving thumbnail." in caplog.records[0].getMessage()
