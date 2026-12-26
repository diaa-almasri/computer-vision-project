"""Checks of the course requirements that are not covered by the other tests."""
import random
import cv2 as cv
import numpy as np
import pytest
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.synthetic import place_words, render_sheet, render_scene, motion_blur
from ar_wordsearch.video import VideoSource

WORDS = ["PYTHON", "VISION", "CAMERA", "MATRIX", "LEVEL", "PIXEL"]


@pytest.fixture(scope="module")
def pipe():
    return WordSearchPipeline(WORDS)


def test_square_page_picks_grid_not_paper_edge(pipe):
    """The page border is also a convex quad (larger than the grid): the grid must win by letter regularity."""
    grid, _ = place_words(WORDS, 12, 12, random.Random(1))
    sheet, sc = render_sheet(grid, extra_words=WORDS)
    h, w = sheet.shape[:2]
    S = w + 140
    paper = np.full((S, S, 3), 255, np.uint8)
    paper[100:100 + min(h, S - 100), :w] = sheet[:min(h, S - 100)]
    cv.putText(paper, "WORD SEARCH", (120, 60), cv.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    cv.rectangle(paper, (6, 6), (S - 7, S - 7), (0, 0, 0), 3)
    frame, _ = render_scene(paper, sc + np.array([0, 100], np.float32), width=360, center=(640, 360))
    fr = pipe.process(frame)
    assert fr.status == "READ" and (fr.grid.layout.rows, fr.grid.layout.cols) == (12, 12)
    assert (np.array(fr.oriented.reading.letters) == np.array(grid)).mean() > 0.9


def test_cells_are_square_after_second_warp(pipe):
    grid, _ = place_words(WORDS, 10, 13, random.Random(2))
    sheet, sc = render_sheet(grid, extra_words=WORDS)
    frame, _ = render_scene(sheet, sc, width=470, center=(640, 365))
    fr = pipe.detect(frame)
    lay = fr.grid.layout
    assert (lay.rows, lay.cols) == (10, 13)
    assert abs(lay.pitch_x / lay.pitch_y - 1.0) < 0.05          # square cells
    assert fr.grid.warped.shape[:2] == (10 * 64, 13 * 64)


@pytest.mark.parametrize("kind", ["text", "empty", "noise"])
def test_rejection(pipe, kind):
    if kind == "text":
        f = np.full((720, 1280, 3), 235, np.uint8)
        for i in range(18):
            cv.putText(f, "The quick brown fox jumps over the lazy dog %d" % i, (40, 40 + i * 38), cv.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv.LINE_AA)
    elif kind == "empty":
        f = np.full((720, 1280, 3), 200, np.uint8)
    else:
        f = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    assert pipe.detect(f).status == "NO_GRID"


def test_video_source_folder_and_image(tmp_path):
    for i in range(3):
        cv.imwrite(str(tmp_path / f"{i}.png"), np.full((50, 60, 3), i * 40, np.uint8))
    src = VideoSource(str(tmp_path))
    assert src.kind == "folder" and [src.read().shape[:2] for _ in range(3)] == [(50, 60)] * 3 and src.read() is None
    img = VideoSource(str(tmp_path / "1.png"))
    assert img.kind == "image" and img.read() is not None and img.read() is not None   # a single image repeats


def test_motion_blur_changes_image_but_keeps_brightness():
    img = np.zeros((60, 60), np.float32); img[30, 30] = 255
    out = motion_blur(img, 9, 0)
    assert out[30].sum() == pytest.approx(255, rel=0.05) and out[30, 26:35].min() > 0


def test_stage_timer_records_stages(pipe):
    grid, _ = place_words(WORDS, 12, 12, random.Random(3))
    sheet, sc = render_sheet(grid, extra_words=WORDS)
    frame, _ = render_scene(sheet, sc, width=470, center=(640, 365))
    pipe.detect(frame)
    assert {"resize+gray", "frame candidates", "warp", "blobs+layout"} <= set(pipe.timer.ms)
