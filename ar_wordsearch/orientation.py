"""Step 15: choose the sheet orientation (0/90/180/270)."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np

from .grid_layout import rotate_layout, rotation_matrix, build_cell_map, build_neighbors
from .letters import read_grid, sampled_confidence
from .preprocess import denoise
from .search import search_words

_CODES = {0: None, 1: cv.ROTATE_90_CLOCKWISE, 2: cv.ROTATE_180, 3: cv.ROTATE_90_COUNTERCLOCKWISE}


@dataclass
class Oriented:
    k: int                 # number of clockwise quarter-turns applied to the warped image
    gray: np.ndarray       # rotated warped gray
    layout: object
    reading: object
    words: dict            # {word: WordResult}
    cellmap: object        # centres in rotated-warped AND camera coords + neighbours
    H: np.ndarray          # camera -> rotated warped
    H_inv: np.ndarray
    table: list            # per rotation: dict(k, mean_conf, n_found, n_uncertain)


def rotate_img(img, k):
    return img if k % 4 == 0 else cv.rotate(img, _CODES[k % 4])


def choose_orientation(grid, reader, words, cfg):
    """Step 15. (1) cheap pre-score of the 4 rotations on ~36 sampled cells; (2) full read + word search only for
    rotations whose score is within a margin of the best; (3) decide by words found (letters that look the same
    after 180 degrees make confidence alone ambiguous), then by confidence."""
    W, H = grid.size
    base = grid.warped_gray if cfg.read_denoise == "none" else denoise(grid.warped_gray, cfg.read_denoise, cfg)
    pre = []
    for k in range(4):
        g = rotate_img(base, k)
        lay = rotate_layout(grid.layout, k, (W, H))
        pre.append((k, g, lay, sampled_confidence(g, lay, reader, cfg, cfg.orient_sample_cells)))
    best_conf = max(p[3] for p in pre)
    table, scored = [], []
    for k, g, lay, pc in pre:
        near = pc >= best_conf - cfg.orient_conf_margin
        row = dict(k=k, pre_conf=round(pc, 3), searched=near, mean_conf=None, n_found=0, n_uncertain=0)
        if near:
            rd = read_grid(g, lay, reader, cfg)
            nb = build_neighbors(lay.rows, lay.cols)
            res = search_words(rd, nb, words, cfg) if words else {}
            nf = sum(1 for r in res.values() if r.status == "found")
            nu = sum(1 for r in res.values() if r.status == "uncertain")
            row.update(mean_conf=round(rd.mean_conf, 3), n_found=nf, n_uncertain=nu)
            scored.append(((nf, nu, rd.mean_conf), k, g, lay, rd, res))
        table.append(row)
    scored.sort(key=lambda s: s[0], reverse=True)
    _, k, g, lay, rd, res = scored[0]
    R = rotation_matrix(k, (W, H))
    Hk = R @ grid.H
    Hk_inv = np.linalg.inv(Hk)
    return Oriented(k, g, lay, rd, res, build_cell_map(lay, Hk_inv), Hk, Hk_inv, table)
