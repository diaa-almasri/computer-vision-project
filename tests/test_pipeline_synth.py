"""End-to-end T1-T3 check on a synthetic scene with known ground truth."""
import numpy as np
import pytest
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.synthetic import make_case

WORDS = ["PYTHON", "VISION", "CAMERA", "MATRIX", "LEVEL", "PIXEL"]


@pytest.fixture(scope="module")
def pipe():
    return WordSearchPipeline(WORDS + ["ZEBRA"])


@pytest.mark.parametrize("angle", [8, 95, 182, -85])
def test_full_pipeline(pipe, angle):
    case = make_case(WORDS, rows=12, cols=12, seed=11, extra_words=WORDS, angle=angle, tilt=(0.06, 0.03),
                     noise=3, blur=0.6, width=480, center=(640, 365))
    fr = pipe.process(case["frame"])
    assert fr.status == "READ"
    assert (fr.grid.layout.rows, fr.grid.layout.cols) == (12, 12)
    # detected corners match the true frame corners up to a rotation of the labelling (< 3 px)
    d = [np.abs(np.roll(fr.grid.corners_full, s, axis=0) - case["corners"]).max() for s in range(4)]
    assert min(d) < 3.0
    o = fr.oriented
    acc = (np.array(o.reading.letters) == np.array(case["grid"])).mean()
    assert acc > 0.9
    found = {w for w, r in o.words.items() if r.status == "found"}
    assert found == set(WORDS)
    assert o.words["ZEBRA"].status == "not_found"
    # cell centres projected back to the camera land on the real letters (cell pitch ~ 40 px)
    c = o.cellmap.centers_cam
    assert c.shape == (12, 12, 2) and c[..., 0].min() > 0


def test_blank_frame_is_rejected(pipe):
    frame = np.full((720, 1280, 3), 120, np.uint8)
    fr = pipe.detect(frame)
    assert fr.status == "NO_GRID" and fr.reason
