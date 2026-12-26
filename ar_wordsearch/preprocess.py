"""Steps 2-4: working copy, noise removal, thresholding."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np


@dataclass
class Working:
    small: np.ndarray      # BGR small copy (for fast processing)
    gray: np.ndarray       # gray small copy
    sx: float              # full_x = small_x * sx
    sy: float


def make_working_copy(frame, width=640):
    """Step 2. The ORIGINAL frame is kept by the caller for reading letters later."""
    h, w = frame.shape[:2]
    if w <= width:
        small = frame.copy()
    else:
        small = cv.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv.INTER_AREA)
    sh, sw = small.shape[:2]
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    return Working(small, gray, w / sw, h / sh)


def denoise(gray, method, cfg):
    """Step 3. gaussian: fast, blurs edges | median: kills salt&pepper, keeps edges | bilateral: edge-preserving, slow."""
    if method == "gaussian":
        return cv.GaussianBlur(gray, (cfg.gauss_ksize, cfg.gauss_ksize), 0)
    if method == "median":
        return cv.medianBlur(gray, cfg.median_ksize)
    if method == "bilateral":
        return cv.bilateralFilter(gray, cfg.bilateral_d, cfg.bilateral_sigma_color, cfg.bilateral_sigma_space)
    raise ValueError(method)


def psnr(reference, image):
    """PSNR in dB (higher = closer to the clean reference)."""
    return float(cv.PSNR(reference, image))


def otsu(gray, invert=True):
    """Step 4. Global threshold chosen automatically (assumes bimodal histogram)."""
    flag = cv.THRESH_BINARY_INV if invert else cv.THRESH_BINARY
    t, b = cv.threshold(gray, 0, 255, flag | cv.THRESH_OTSU)
    return t, b


def adaptive(gray, block=31, C=10, invert=True):
    """Step 4. Local threshold: mean (Gaussian-weighted) of the neighbourhood minus C. Robust to shadows."""
    flag = cv.THRESH_BINARY_INV if invert else cv.THRESH_BINARY
    return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, flag, block, C)
