import numpy as np
import cv2 as cv
from ar_wordsearch.corners import order_corners


def test_upright_square_any_input_order():
    base = np.array([[10, 10], [110, 10], [110, 110], [10, 110]], np.float32)   # TL TR BR BL
    for perm in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        out = order_corners(base[perm])
        assert np.allclose(out, base)


def test_perspective_quad():
    q = np.array([[50, 40], [300, 70], [280, 320], [30, 290]], np.float32)
    out = order_corners(q[[2, 3, 0, 1]])
    assert np.allclose(out, q)


def test_rotated_quad_is_clockwise_and_consistent():
    base = np.array([[-50, -50], [50, -50], [50, 50], [-50, 50]], np.float32)
    for ang in (20, 45, 80, 130, 200, 300):
        a = np.radians(ang)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
        q = base @ R.T + 200
        out = order_corners(q)
        # clockwise on screen => positive signed area in image coordinates (y down)
        area = 0.5 * sum(out[i, 0] * out[(i + 1) % 4, 1] - out[(i + 1) % 4, 0] * out[i, 1] for i in range(4))
        assert area > 0
        assert set(map(tuple, out.round(3))) == set(map(tuple, q.round(3)))
