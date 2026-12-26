import numpy as np
import cv2 as cv
from ar_wordsearch.grid_layout import (build_cell_map, build_neighbors, rotate_layout, rotation_matrix,
                                       GridLayout, DIRECTIONS)


def lay(rows=3, cols=5):
    return GridLayout(rows, cols, np.arange(cols) * 10 + 5.0, np.arange(rows) * 10 + 5.0, 10.0, 10.0)


def test_neighbors_corner_and_centre():
    nb = build_neighbors(4, 4)
    assert nb[(0, 0)].count(None) == 5
    assert all(n is not None for n in nb[(1, 1)])
    assert nb[(1, 1)][2] == (1, 2) and nb[(1, 1)][4] == (2, 1)       # E, S


def test_cell_map_identity_homography():
    cm = build_cell_map(lay(), np.eye(3))
    assert np.allclose(cm.centers_cam, cm.centers_warped)


def test_rotation_matrix_and_layout_match_cv_rotate():
    W, H = 50, 30
    for k, code in ((1, cv.ROTATE_90_CLOCKWISE), (2, cv.ROTATE_180), (3, cv.ROTATE_90_COUNTERCLOCKWISE)):
        img = np.zeros((H, W), np.uint8)
        img[7, 41] = 255                                             # marker at (x=41, y=7)
        rot = cv.rotate(img, code)
        y, x = np.argwhere(rot == 255)[0]
        p = rotation_matrix(k, (W, H)) @ np.array([41, 7, 1.0])
        assert np.allclose(p[:2], [x, y])
    L = lay(3, 5)
    L1 = rotate_layout(L, 1, (50, 30))
    assert (L1.rows, L1.cols) == (5, 3)
    L4 = rotate_layout(L, 4, (50, 30))
    assert np.allclose(L4.xs, L.xs) and np.allclose(L4.ys, L.ys)
