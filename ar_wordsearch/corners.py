"""Step 6: corner ordering and sub-pixel refinement (line fitting on the frame lines)."""
import cv2 as cv
import numpy as np


def order_corners(pts):
    """Return corners as Top-Left, Top-Right, Bottom-Right, Bottom-Left (clockwise on screen).

    Sort the 4 points by angle around their centroid (works for ANY in-plane rotation), then start
    from the point with the smallest x+y. For an upright sheet this is exactly TL,TR,BR,BL.
    For a rotated sheet the 'top-left' is just a consistent starting corner: the true 0/90/180/270
    orientation is decided later (step 15).
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])   # image y points down => ascending = clockwise
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0).astype(np.float32)


def refine_corners(gray, quad, out_range=8.0, in_range=3.0, n_samples=60, trim=0.15,
                   sigma=0.8, min_depth=15.0, frac=0.35, max_shift=12.0):
    """Sub-pixel refinement by line fitting (cornerSubPix is unstable on a thick printed frame).

    For every side: 60 profiles perpendicular to the side (cv.remap), the centre of mass of the dark frame band in each
    profile, a robust cv.fitLine (DIST_HUBER) through those points, and each corner = intersection of two adjacent lines.
    gray: full-resolution gray image; quad: ordered (4,2) corners in the same coordinates.
    Returns (quad, ok); on any failure the input corners are returned with ok=False.
    """
    quad = np.asarray(quad, np.float32).reshape(4, 2)
    g = cv.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    center = quad.mean(axis=0)
    step = 0.25
    offs = np.arange(-out_range, in_range + 1e-6, step, dtype=np.float32)      #
    lines = []
    for i in range(4):
        p0, p1 = quad[i], quad[(i + 1) % 4]
        d = p1 - p0
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]], np.float32)
        if np.dot((p0 + p1) / 2 - center, n) > 0:                               #
            n = -n
        ts = np.linspace(trim, 1 - trim, n_samples, dtype=np.float32)          #
        pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        xs = (pts[:, 0:1] + n[0] * offs[None, :]).astype(np.float32)
        ys = (pts[:, 1:2] + n[1] * offs[None, :]).astype(np.float32)
        prof = cv.remap(g, xs, ys, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)   #
        depth = np.percentile(prof, 90, axis=1)[:, None] - prof                 #
        jmax = depth.argmax(axis=1)
        dmax = depth[np.arange(len(jmax)), jmax]
        pts_on_line = []
        for k in range(len(jmax)):
            if dmax[k] < min_depth:
                continue
            row, j, thr = depth[k], int(jmax[k]), frac * dmax[k]
            lo = hi = j
            while lo > 0 and row[lo - 1] > thr:
                lo -= 1
            while hi < len(row) - 1 and row[hi + 1] > thr:
                hi += 1
            wts = row[lo:hi + 1]
            tc = float((wts * offs[lo:hi + 1]).sum() / wts.sum())              #
            pts_on_line.append(pts[k] + tc * n)
        if len(pts_on_line) < 8:
            return quad, False
        vx, vy, x0, y0 = cv.fitLine(np.array(pts_on_line, np.float32), cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):                                                         #
        (a0, ad), (b0, bd) = lines[(i - 1) % 4], lines[i]
        A = np.array([ad, -bd]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return quad, False
        t = np.linalg.solve(A, b0 - a0)
        out.append(a0 + t[0] * ad)
    out = np.array(out, np.float32)
    if np.linalg.norm(out - quad, axis=1).max() > max_shift:                   #
        return quad, False
    return out, True


def refine_corners_subpix(gray, corners, win=5, max_shift=3.0):
    """(kept for comparison) cornerSubPix; a refined corner is only accepted if it moved less than max_shift pixels."""
    pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    crit = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        cv.cornerSubPix(gray, pts, (win, win), (-1, -1), crit)
    except cv.error:
        return corners
    out = pts.reshape(4, 2)
    ok = np.linalg.norm(out - corners, axis=1) <= max_shift
    return np.where(ok[:, None], out, corners).astype(np.float32)
