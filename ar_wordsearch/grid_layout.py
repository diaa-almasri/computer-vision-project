"""Steps 8-9: projection profile -> rows/cols, cell map and 8-neighbour map."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np

# 8 directions as (d_row, d_col): N, NE, E, SE, S, SW, W, NW
DIRECTIONS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
DIR_NAMES = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


@dataclass
class GridLayout:
    """Regular lattice of cell centres in the WARPED image."""
    rows: int
    cols: int
    xs: np.ndarray        # (cols,) x of column centres
    ys: np.ndarray        # (rows,) y of row centres
    pitch_x: float
    pitch_y: float
    score_x: float = 0.0
    score_y: float = 0.0
    prof_x: np.ndarray = None   # raw projection profiles (debug)
    prof_y: np.ndarray = None


@dataclass
class CellMap:
    layout: GridLayout
    centers_warped: np.ndarray   # (rows, cols, 2)
    centers_cam: np.ndarray      # (rows, cols, 2) in ORIGINAL camera-frame coordinates
    neighbors: dict              # (r,c) -> list of 8 entries, each (nr,nc) or None (order = DIRECTIONS)


def ink_binary(warped_gray, cfg):
    """Dark pixels = 255 (Otsu inverse); the printed frame line near the border is zeroed out."""
    blur = cv.GaussianBlur(warped_gray, (3, 3), 0)
    _, b = cv.threshold(blur, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    h, w = b.shape
    t = int(round(cfg.trim_ratio * max(h, w)))
    if t > 0:
        b[:t, :] = 0
        b[h - t:, :] = 0
        b[:, :t] = 0
        b[:, w - t:] = 0
    return b


def projection_profiles(ink):
    """Step 8: number of dark pixels per column and per row."""
    return (ink > 0).sum(axis=0).astype(np.float64), (ink > 0).sum(axis=1).astype(np.float64)


def _window_means(cs, centers, half, n):
    lo = np.clip(np.round(centers - half).astype(int), 0, n)
    hi = np.clip(np.round(centers + half).astype(int) + 1, 0, n)
    hi = np.maximum(hi, lo + 1)
    hi = np.minimum(hi, n)
    return (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)


def _best_count(profile, cfg):
    """Find the number of cells N (min..max) whose periodic comb best explains the profile.

    Letters like H or M have two strokes per cell, so counting raw peaks is unreliable. Instead, for each
    candidate N we place N expected letter centres over the inked extent and compare the mean ink at the
    centres (should be high = peaks) with the mean ink at the cell boundaries (should be ~0 = valleys).
    score = (centre - gap) / (centre + gap) in [-1, 1].
    Returns (N, score, a, pitch) where a = first ink index.
    """
    n = len(profile)
    sm = cv.GaussianBlur(profile.reshape(1, -1).astype(np.float32), (0, 0), max(1.0, n / 250.0)).ravel()
    mx = sm.max()
    if mx <= 0:
        return None
    idx = np.where(sm > 0.10 * mx)[0]
    a, b = int(idx[0]), int(idx[-1])
    extent = b - a + 1
    cs = np.concatenate([[0.0], np.cumsum(profile)])
    f = cfg.letter_fill
    res = []
    for N in range(cfg.min_cells, cfg.max_cells + 1):
        pitch = extent / (N - 1 + f)
        centers = a + 0.5 * f * pitch + np.arange(N) * pitch
        gaps = centers[:-1] + 0.5 * pitch
        c = _window_means(cs, centers, 0.15 * pitch, n).mean()
        g = _window_means(cs, gaps, 0.08 * pitch, n).mean()
        res.append((N, float((c - g) / (c + g + 1e-9)), a, pitch))
    top = max(r[1] for r in res)
    # Harmonic ambiguity: a true 16-cell grid also fits an 8-cell comb (pitch x2). A true 8-cell grid does NOT
    # fit the 16-cell comb, so among near-equal scores the LARGEST N is the right one.
    return [r for r in res if r[1] >= top - 0.03][-1]


def estimate_layout(warped_gray, cfg):
    """Steps 8 (+ lattice of centres). Returns (GridLayout|None, reason)."""
    ink = ink_binary(warped_gray, cfg)
    px, py = projection_profiles(ink)
    bx, by = _best_count(px, cfg), _best_count(py, cfg)
    if bx is None or by is None:
        return None, "no ink in the warped grid"
    (cols, sx, ax, pxl), (rows, sy, ay, pyl) = bx, by
    if min(sx, sy) < cfg.min_layout_score:
        return None, f"profile not periodic (scores {sx:.2f}/{sy:.2f})"
    f = cfg.letter_fill
    xs = ax + 0.5 * f * pxl + np.arange(cols) * pxl
    ys = ay + 0.5 * f * pyl + np.arange(rows) * pyl
    layout = GridLayout(rows, cols, xs, ys, pxl, pyl, sx, sy, px, py)
    return refine_layout(layout, ink, cfg), "ok"


def _robust_line_fit(idx, pos):
    """pos = a + b*idx with outliers rejected (median absolute deviation)."""
    A = np.vstack([np.ones_like(idx), idx]).T.astype(np.float64)
    keep = np.ones(len(idx), bool)
    coef = None
    for _ in range(3):
        if keep.sum() < 4 or len(np.unique(idx[keep])) < 3:
            return None
        coef = np.linalg.lstsq(A[keep], pos[keep], rcond=None)[0]
        r = pos - A @ coef
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
        keep = np.abs(r) < max(3.0 * 1.4826 * mad, 1.0)
    return coef


def refine_layout(layout, ink, cfg):
    """Fit the regular lattice to the LETTERS themselves.

    The comb estimate places the centres from the ink extent with an assumed letter width, so a narrow letter (I, J)
    in the first/last column shifts it by several pixels. Here every letter blob gives its bounding-box centre; the
    column/row index of each blob is taken from the first estimate and x = a + b*col, y = c + d*row is fitted
    robustly. The AR line then passes through the middle of the letters, and cells are cut around them."""
    n, _, st, _ = cv.connectedComponentsWithStats(ink, connectivity=8)
    S = max(ink.shape)
    pts = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if 0.015 * S <= h <= 0.14 * S and 0.004 * S <= w <= 0.14 * S and area >= 0.0002 * S * S:
            pts.append((x + w / 2.0, y + h / 2.0))
    if len(pts) < cfg.min_letter_blobs:
        return layout
    pts = np.array(pts)
    ci = np.round((pts[:, 0] - layout.xs[0]) / layout.pitch_x)
    ri = np.round((pts[:, 1] - layout.ys[0]) / layout.pitch_y)
    ok = (ci >= 0) & (ci < layout.cols) & (ri >= 0) & (ri < layout.rows)
    ok &= np.abs(pts[:, 0] - (layout.xs[0] + ci * layout.pitch_x)) < 0.45 * layout.pitch_x
    ok &= np.abs(pts[:, 1] - (layout.ys[0] + ri * layout.pitch_y)) < 0.45 * layout.pitch_y
    fx = _robust_line_fit(ci[ok], pts[ok, 0])
    fy = _robust_line_fit(ri[ok], pts[ok, 1])
    if fx is None or fy is None:
        return layout
    (a, b), (c, d) = fx, fy
    if abs(b - layout.pitch_x) > 0.2 * layout.pitch_x or abs(d - layout.pitch_y) > 0.2 * layout.pitch_y:
        return layout                                   # implausible: keep the comb estimate
    return GridLayout(layout.rows, layout.cols, a + b * np.arange(layout.cols), c + d * np.arange(layout.rows),
                      float(b), float(d), layout.score_x, layout.score_y, layout.prof_x, layout.prof_y)


def rotate_layout(layout, k, size_wh):
    """Layout after rotating the warped image by k*90 degrees clockwise (cv.rotate). size_wh=(W,H) before rotation."""
    xs, ys, px, py = layout.xs, layout.ys, layout.pitch_x, layout.pitch_y
    W, H = size_wh
    for _ in range(k % 4):
        # (x, y) -> (H-1-y, x)
        xs, ys = (H - 1 - ys)[::-1], xs
        px, py = py, px
        W, H = H, W
    return GridLayout(len(ys), len(xs), np.asarray(xs), np.asarray(ys), px, py)


def rotation_matrix(k, size_wh):
    """3x3 matrix R with p_rot = R @ p_warped for k clockwise quarter turns."""
    W, H = size_wh
    R = np.eye(3)
    for _ in range(k % 4):
        step = np.array([[0, -1, H - 1], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
        R = step @ R
        W, H = H, W
    return R


def build_neighbors(rows, cols):
    """Step 9: for every cell the 8 neighbours in DIRECTIONS order (None outside the grid)."""
    nb = {}
    for r in range(rows):
        for c in range(cols):
            lst = []
            for dr, dc in DIRECTIONS:
                rr, cc = r + dr, c + dc
                lst.append((rr, cc) if 0 <= rr < rows and 0 <= cc < cols else None)
            nb[(r, c)] = lst
    return nb


def build_cell_map(layout, H_inv):
    """Step 9: (row,col) per cell, centre in warped coords, centre in camera coords (via H_inv), neighbour map."""
    X, Y = np.meshgrid(layout.xs, layout.ys)                       # (rows, cols)
    cw = np.stack([X, Y], axis=-1).astype(np.float32)
    cam = cv.perspectiveTransform(cw.reshape(-1, 1, 2), np.asarray(H_inv, dtype=np.float64))
    return CellMap(layout, cw, cam.reshape(layout.rows, layout.cols, 2).astype(np.float32),
                   build_neighbors(layout.rows, layout.cols))
