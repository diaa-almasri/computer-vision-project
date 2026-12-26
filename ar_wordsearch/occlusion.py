"""Step 22/25: hand / pen detection.

The sheet is tracked, so the straightened grid is a *static background* seen through a moving camera: a hand over the
paper is the only thing that changes in grid coordinates. MOG2 background subtraction is therefore applied to the
small straightened canvas (not to the camera frame, where the moving sheet itself would be 'foreground').
Illumination is divided out first (background normalisation) so lighting changes and soft shadows are not foreground.
"""
import cv2 as cv
import numpy as np


def normalize_illumination(gray, sigma):
    """Divide by a heavily blurred copy: removes slow lighting gradients / shadows, keeps ink contrast.
    The blur is computed on a reduced copy (a huge Gaussian is very slow) and scaled back up."""
    f = max(1, int(sigma // 6))
    if f > 1:
        small = cv.resize(gray, (max(1, gray.shape[1] // f), max(1, gray.shape[0] // f)), interpolation=cv.INTER_AREA)
        bg = cv.resize(cv.GaussianBlur(small, (0, 0), sigma / f), (gray.shape[1], gray.shape[0]), interpolation=cv.INTER_LINEAR)
    else:
        bg = cv.GaussianBlur(gray, (0, 0), sigma)
    return cv.divide(gray, bg, scale=190)


class OcclusionDetector:
    """Hand / pen detector working in GRID coordinates (the sheet is tracked, so its straightened image is a static
    background seen through a moving camera).

    Frame differencing against a clean reference of the sheet (average of the first `mog_warmup` frames), with a
    robust photometric compensation: the log-ratio current/reference is explained by a smooth quadratic surface
    (global gain + lighting gradient + broad shadow) fitted with IRLS, so lighting changes are NOT foreground,
    while a hand/pen (a local, colour-changing difference) is. The three colour channels are used: skin on white
    paper differs mostly in blue/green. The reference slowly follows lighting in non-foreground areas only.
    """

    def __init__(self, cfg, rows, cols):
        self.cfg, self.rows, self.cols = cfg, rows, cols
        self.n = 0
        self.ref = None
        self.cells = np.zeros((rows, cols), bool)
        self.mask = None
        self.frac = 0.0
        self._basis = None

    def _design(self, h, w):
        if self._basis is None or self._basis[0] != (h, w):
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            xs, ys = xs / w - 0.5, ys / h - 0.5
            B = np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys], axis=-1)       # (h,w,6)
            self._basis = ((h, w), B)
        return self._basis[1]

    def _fit_surface(self, lum):
        """Robust quadratic surface through the log-ratio image (Huber-style IRLS on a sub-sampled grid)."""
        B = self._design(*lum.shape)
        Bs, ys = B[::3, ::3].reshape(-1, 6), lum[::3, ::3].reshape(-1)
        w = (np.abs(ys - np.median(ys)) < 0.3).astype(np.float32) + 1e-3
        coef = np.zeros(6, np.float32)
        for _ in range(4):
            sw = np.sqrt(w)[:, None]
            coef = np.linalg.lstsq(Bs * sw, ys * sw[:, 0], rcond=None)[0]
            r = ys - Bs @ coef
            w = 1.0 / (1.0 + (r / 0.06) ** 2)
        return B @ coef

    def update(self, small_bgr):
        """small_bgr: straightened grid at cfg.small_cell_px per cell (rows*px x cols*px), uint8 BGR."""
        cfg = self.cfg
        cur = cv.GaussianBlur(small_bgr, (0, 0), cfg.occ_blur).astype(np.float32) + 8.0
        if self.ref is None:
            self.ref = cur.copy()
        if self.n < cfg.mog_warmup:                       # learning the clean sheet: report nothing
            self.ref = (self.ref * self.n + cur) / (self.n + 1)
            self.n += 1
            self.mask = np.zeros(cur.shape[:2], np.uint8)
            self.cells[:] = False
            self.frac = 0.0
            return self.cells, self.mask, 0.0
        self.n += 1
        logr = np.log(cur / self.ref)                                    # (h,w,3)
        surf = self._fit_surface(logr.mean(axis=2))
        res = logr - surf[..., None]
        dist = np.sqrt((res ** 2).sum(axis=2))
        m = (dist > cfg.occ_thresh).astype(np.uint8) * 255
        m = cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        px = cfg.small_cell_px
        frac = m.reshape(self.rows, px, self.cols, px).mean(axis=(1, 3)) / 255.0
        self.cells = frac > cfg.occ_cell_frac
        self.mask = m
        self.frac = float(self.cells.mean())
        safe = cv.dilate(m, np.ones((15, 15), np.uint8)) == 0            # follow lighting only where nothing is covered
        if safe.any():
            canon = cur / np.exp(surf)[..., None]
            self.ref[safe] = (1 - cfg.occ_ref_lr) * self.ref[safe] + cfg.occ_ref_lr * canon[safe]
        return self.cells, self.mask, self.frac
