"""Steps 5, 7, 10: grid frame detection, perspective warp, rejection."""
from contextlib import nullcontext
from dataclasses import dataclass
import cv2 as cv
import numpy as np

from .corners import order_corners, refine_corners
from .grid_layout import GridLayout, estimate_layout, ink_binary
from .preprocess import make_working_copy


@dataclass
class GridFrame:
    corners_full: np.ndarray   # (4,2) TL,TR,BR,BL in ORIGINAL frame coordinates
    H: np.ndarray              # camera -> warped (3x3)
    H_inv: np.ndarray          # warped -> camera
    warped: np.ndarray         # BGR, warp_size x warp_size
    warped_gray: np.ndarray
    size: tuple                # (W, H) of the warped image
    layout: object = None      # GridLayout (unrotated)


# ---------------------------------------------------------------- step 5
def _binary_edges(gray, cfg):
    k = cfg.blur_ksize
    blur = cv.GaussianBlur(gray, (k, k), 0)
    if cfg.edge_method == "canny":
        e = cv.Canny(blur, cfg.canny_low, cfg.canny_high)
    else:
        e = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV,
                                 cfg.adaptive_block, cfg.adaptive_C)
    kern = cv.getStructuringElement(cv.MORPH_RECT, (cfg.close_ksize, cfg.close_ksize))
    return cv.morphologyEx(e, cv.MORPH_CLOSE, kern)           # close small gaps in the frame line


def find_quad_candidates(gray_small, cfg):
    """Largest contours -> convex hull -> approxPolyDP -> convex 4-point polygons (small-image coords)."""
    closed = _binary_edges(gray_small, cfg)
    contours, _ = cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv.contourArea, reverse=True)[:cfg.max_candidates]
    quads = []
    for c in contours:
        hull = cv.convexHull(c)
        peri = cv.arcLength(hull, True)
        for eps in cfg.approx_eps_ratios:
            ap = cv.approxPolyDP(hull, eps * peri, True)
            if len(ap) == 4 and cv.isContourConvex(ap):
                quads.append(ap.reshape(4, 2).astype(np.float32))
                break
    return quads


# ---------------------------------------------------------------- step 10 (geometry part)
def quad_geometry_ok(quad, img_shape, cfg):
    h, w = img_shape[:2]
    area = cv.contourArea(quad.reshape(-1, 1, 2))
    ratio = area / float(w * h)
    if ratio < cfg.min_quad_area_ratio:
        return False, f"quad too small ({ratio:.2f})"
    if ratio > cfg.max_quad_area_ratio:
        return False, f"quad too large ({ratio:.2f})"
    q = order_corners(quad)
    top, right = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])
    bottom, left = np.linalg.norm(q[2] - q[3]), np.linalg.norm(q[3] - q[0])
    aspect = (top + bottom) / max(left + right, 1e-6)
    if not (cfg.aspect_range[0] <= aspect <= cfg.aspect_range[1]):
        return False, f"aspect {aspect:.2f} not square-like"
    for i in range(4):
        v1, v2 = q[(i - 1) % 4] - q[i], q[(i + 1) % 4] - q[i]
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        if not (cfg.angle_range[0] <= ang <= cfg.angle_range[1]):
            return False, f"corner angle {ang:.0f} deg"
    return True, "ok"


def count_letter_blobs(warped_gray, cfg):
    """Step 10: number of letter-sized dark blobs inside the warped frame."""
    ink = ink_binary(warped_gray, cfg)
    n, _, stats, _ = cv.connectedComponentsWithStats(ink, connectivity=8)
    S = max(warped_gray.shape)
    cnt = 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if 0.015 * S <= bh <= 0.14 * S and 0.004 * S <= bw <= 0.14 * S and area >= 0.0002 * S * S:
            cnt += 1
    return cnt


# ---------------------------------------------------------------- step 7
def warp_grid(frame, corners_full, size):
    W = H = size
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv.getPerspectiveTransform(corners_full.astype(np.float32), dst)
    M_inv = np.linalg.inv(M)
    warped = cv.warpPerspective(frame, M, (W, H), flags=cv.INTER_LINEAR)
    return M, M_inv, warped


# ---------------------------------------------------------------- steps 5-10 together
def _square_cell_warp(frame, H, layout, cfg):
    """Second warp (requirement: 'Warp with square cells'): same quad, but the output is cols*cp x rows*cp, so a
    cell is cp x cp pixels. Done by scaling the first homography; the layout is scaled with it."""
    cp = cfg.cell_px
    W2, H2 = layout.cols * cp, layout.rows * cp
    sx, sy = W2 / float(cfg.warp_size), H2 / float(cfg.warp_size)
    S = np.diag([sx, sy, 1.0])
    Hn = S @ H
    warped = cv.warpPerspective(frame, Hn, (W2, H2), flags=cv.INTER_LINEAR)
    lay = GridLayout(layout.rows, layout.cols, layout.xs * sx, layout.ys * sy, layout.pitch_x * sx,
                     layout.pitch_y * sy, layout.score_x, layout.score_y, layout.prof_x, layout.prof_y)
    return Hn, np.linalg.inv(Hn), warped, lay


def detect_grid(frame, cfg, timer=None):
    """Returns (GridFrame | None, reason). None => show 'No Grid' (step 10).

    The paper edge is also a convex quadrilateral (and larger than the grid), so the candidate is NOT chosen by
    area: every geometrically valid candidate is warped and scored by how regular its rows/columns of letters are
    (comb score of the projection profiles); the best one wins (near-ties -> the larger one: the OUTER edge of the printed frame line, not its inner edge).
    """
    T = timer if timer is not None else (lambda name: nullcontext())
    with T("resize+gray"):
        wk = make_working_copy(frame, cfg.proc_width)
    with T("frame candidates"):
        quads = find_quad_candidates(wk.gray, cfg)
    if not quads:
        return None, "no quadrilateral found"
    reasons, found = [], []
    full_gray = None
    for quad in quads:
        ok, why = quad_geometry_ok(quad, wk.gray.shape, cfg)
        if not ok:
            reasons.append(why)
            continue
        q = order_corners(quad)
        full = (q * np.array([wk.sx, wk.sy], dtype=np.float32)).astype(np.float32)   # back to full-res
        if cfg.refine_corners:                                                        # sub-pixel, on the full-res gray
            if full_gray is None:
                full_gray = frame if frame.ndim == 2 else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            with T("subpixel"):
                full, _ = refine_corners(full_gray, full, max_shift=cfg.refine_max_shift)
        with T("warp"):
            H, H_inv, warped = warp_grid(frame, full, cfg.warp_size)
            wg = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
        with T("blobs+layout"):
            blobs = count_letter_blobs(wg, cfg)
        if blobs < cfg.min_letter_blobs:
            reasons.append(f"only {blobs} letter-like blobs")
            continue
        with T("blobs+layout"):
            layout, why = estimate_layout(wg, cfg)
        if layout is None:
            reasons.append(why)
            continue
        area = cv.contourArea(q.reshape(-1, 1, 2))
        found.append((min(layout.score_x, layout.score_y), area, full, H, layout))
        if len(found) >= cfg.max_valid_candidates:
            break
    if not found:
        informative = [r for r in reasons if not r.startswith("quad too small")]   # tiny quads are just letters/noise
        return None, (informative or reasons or ["no valid candidate"])[0]
    top = max(f[0] for f in found)
    best = max((f for f in found if f[0] >= top - 0.03), key=lambda f: f[1])        # near-equal score -> outer edge of the frame line
    _, _, full, H, layout = best
    with T("square warp"):
        Hn, Hn_inv, warped, lay = _square_cell_warp(frame, H, layout, cfg)
    wg = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
    return GridFrame(full, Hn, Hn_inv, warped, wg, (warped.shape[1], warped.shape[0]), lay), "ok"
