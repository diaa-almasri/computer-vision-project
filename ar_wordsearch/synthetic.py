"""Development utility: synthetic word-search sheets + camera-like scenes (no camera needed).

Used by tools/ and tests/ to check T1-T3 against KNOWN ground truth. Not part of the solver.
"""
import random
import string
import cv2 as cv
import numpy as np

from .grid_layout import DIRECTIONS

try:                                        # optional: real TTF fonts for a fairer test
    from PIL import Image, ImageDraw, ImageFont
except Exception:                           # pragma: no cover
    Image = None

DEFAULT_TTF = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def place_words(words, rows, cols, rng):
    grid = [[None] * cols for _ in range(rows)]
    placed = {}
    for w in words:
        for _ in range(500):
            d = rng.randrange(8)
            dr, dc = DIRECTIONS[d]
            r, c = rng.randrange(rows), rng.randrange(cols)
            cells = [(r + dr * i, c + dc * i) for i in range(len(w))]
            if not all(0 <= a < rows and 0 <= b < cols for a, b in cells):
                continue
            if all(grid[a][b] in (None, ch) for (a, b), ch in zip(cells, w)):
                for (a, b), ch in zip(cells, w):
                    grid[a][b] = ch
                placed[w] = (cells[0], d)
                break
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] is None:
                grid[r][c] = rng.choice(string.ascii_uppercase)
    return grid, placed


def render_sheet(grid, cell=56, margin=60, font="ttf", ttf=DEFAULT_TTF, extra_words=()):
    """Paper image with a printed square frame tightly around the letter cells + a word list below."""
    rows, cols = len(grid), len(grid[0])
    gw, gh = cols * cell, rows * cell
    list_h = 120 if extra_words else 0
    sheet = np.full((gh + 2 * margin + list_h, gw + 2 * margin, 3), 255, np.uint8)
    x0, y0 = margin, margin
    use_pil = font == "ttf" and Image is not None
    if use_pil:
        pil = Image.fromarray(sheet)
        dr = ImageDraw.Draw(pil)
        fnt = ImageFont.truetype(ttf, int(cell * 0.62))
        for r in range(rows):
            for c in range(cols):
                dr.text((x0 + c * cell + cell / 2, y0 + r * cell + cell / 2), grid[r][c], font=fnt, fill=(20, 20, 20), anchor="mm")
        sheet = np.array(pil)
    else:
        for r in range(rows):
            for c in range(cols):
                ch = grid[r][c]
                (tw, th), _ = cv.getTextSize(ch, cv.FONT_HERSHEY_DUPLEX, cell / 38.0, 2)
                cv.putText(sheet, ch, (x0 + c * cell + (cell - tw) // 2, y0 + r * cell + (cell + th) // 2),
                           cv.FONT_HERSHEY_DUPLEX, cell / 38.0, (20, 20, 20), 2, cv.LINE_AA)
    cv.rectangle(sheet, (x0 - 3, y0 - 3), (x0 + gw + 3, y0 + gh + 3), (0, 0, 0), 4)
    if extra_words:
        cv.putText(sheet, "  ".join(extra_words)[:70], (margin, gh + 2 * margin + 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv.LINE_AA)
    corners = np.array([[x0 - 3, y0 - 3], [x0 + gw + 3, y0 - 3], [x0 + gw + 3, y0 + gh + 3], [x0 - 3, y0 + gh + 3]], np.float32)
    return sheet, corners


def motion_blur(img, length=9, angle=0.0):
    """Synthetic motion blur: convolve with a line kernel of `length` px at `angle` degrees."""
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv.warpAffine(k, M, (length, length))
    return cv.filter2D(img, -1, k / max(k.sum(), 1e-6))


def render_scene(sheet, sheet_corners, out_size=(1280, 720), center=(640, 360), width=520, angle=0.0,
                 tilt=(0.0, 0.0), noise=0.0, blur=0.0, light_gradient=0.0, bg=70, seed=0, motion=None):
    """Put the sheet into a camera frame: scale, rotate (deg), perspective tilt (fraction of size), noise, blur, lighting."""
    rng = np.random.default_rng(seed)
    h, w = sheet.shape[:2]
    s = width / float(sheet_corners[1][0] - sheet_corners[0][0])
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    ctr = np.array([w / 2, h / 2], np.float32)
    a = np.radians(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    dst = ((src - ctr) * s) @ R.T
    tx, ty = tilt                                   # shrink the right edge (tx) / bottom edge (ty): fake perspective
    dst[:, 1] *= 1 - tx * (dst[:, 0] > 0) * 0.5
    dst[:, 0] *= 1 - ty * (dst[:, 1] > 0) * 0.5
    dst = (dst + np.array(center, np.float32)).astype(np.float32)
    M = cv.getPerspectiveTransform(src, dst)
    frame = cv.warpPerspective(sheet, M, out_size, borderMode=cv.BORDER_CONSTANT, borderValue=(bg, bg, bg))
    fc = cv.perspectiveTransform(sheet_corners.reshape(-1, 1, 2), M).reshape(4, 2)
    f = frame.astype(np.float32)
    if light_gradient:
        g = np.linspace(1 - light_gradient, 1 + light_gradient * 0.3, out_size[0], dtype=np.float32)[None, :, None]
        f = f * g
    if blur:
        f = cv.GaussianBlur(f, (0, 0), blur)
    if motion:                                      # (length_px, angle_deg)
        f = motion_blur(f, *motion)
    if noise:
        f = f + rng.normal(0, noise, f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8), fc.astype(np.float32)


def make_case(words, rows=12, cols=12, seed=0, extra_words=(), **scene):
    rng = random.Random(seed)
    grid, placed = place_words(words, rows, cols, rng)
    sheet, sc = render_sheet(grid, extra_words=extra_words)
    frame, fc = render_scene(sheet, sc, seed=seed, **scene)
    return dict(frame=frame, grid=grid, placed=placed, corners=fc, rows=rows, cols=cols)


# ======================================================================================
# Video-test helpers (T4/T5): true 3-D camera model, synthetic hand, lighting
# ======================================================================================
def homography_3d(sheet_wh, apparent_w, sheet_ref_w, f=1000.0, roll=0.0, pitch=0.0, yaw=0.0,
                  center=(640.0, 360.0), shift=(0.0, 0.0)):
    """Homography sheet-pixel -> camera-pixel for a pinhole camera looking at a plane.

    apparent_w : width in camera pixels of the part of the sheet that is `sheet_ref_w` sheet-pixels wide
                 (e.g. the grid frame) -> controls the distance.
    roll/pitch/yaw in degrees (roll = in-plane rotation, pitch = tilt about the horizontal axis).
    """
    w, h = sheet_wh
    d = f * sheet_ref_w / float(apparent_w)
    r, p, y = np.radians([roll, pitch, yaw])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    R = Rx @ Ry @ Rz
    t = np.array([shift[0], shift[1], d])
    A = np.array([[1, 0, -w / 2.0], [0, 1, -h / 2.0], [0, 0, 1]])           # sheet px -> plane (centred)
    K = np.array([[f, 0, center[0]], [0, f, center[1]], [0, 0, 1]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
    return H / H[2, 2]


def project_points(H, pts):
    return cv.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), np.asarray(H, np.float64)).reshape(-1, 2)


def render_from_H(sheet, H, out_size=(1280, 720), bg=70, noise=0.0, blur=0.0, gain=1.0, gradient=0.0,
                  motion=None, seed=0):
    rng = np.random.default_rng(seed)
    frame = cv.warpPerspective(sheet, H, out_size, flags=cv.INTER_AREA if False else cv.INTER_LINEAR,
                               borderMode=cv.BORDER_CONSTANT, borderValue=(bg, bg, bg))
    f = frame.astype(np.float32) * gain
    if gradient:
        g = np.linspace(1 - gradient, 1 + gradient * 0.3, out_size[0], dtype=np.float32)[None, :, None]
        f = f * g
    if blur:
        f = cv.GaussianBlur(f, (0, 0), blur)
    if motion:
        f = motion_blur(f, *motion)
    if noise:
        f = f + rng.normal(0, noise, f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)


def draw_hand(frame, center, size=150.0, angle=0.0):
    """Skin-coloured hand (palm + 4 fingers + thumb). Returns the binary hand mask (uint8 0/255)."""
    mask = np.zeros(frame.shape[:2], np.uint8)
    a = np.radians(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def P(x, y):
        v = R @ np.array([x, y]) * size / 150.0 + np.array(center)
        return int(v[0]), int(v[1])

    cv.ellipse(mask, P(0, 0), (int(size * 0.55), int(size * 0.62)), angle, 0, 360, 255, -1)
    for i, x in enumerate((-60, -20, 20, 60)):
        L = 120 + (10 if i in (1, 2) else 0)
        cv.line(mask, P(x, -40), P(x * 1.1, -40 - L), 255, int(size * 0.2), cv.LINE_AA)
    cv.line(mask, P(-70, 20), P(-140, -40), 255, int(size * 0.22), cv.LINE_AA)
    skin = np.array([150, 170, 215], np.float32)
    tex = cv.GaussianBlur(np.random.default_rng(1).normal(0, 6, frame.shape).astype(np.float32), (0, 0), 3)
    hand = np.clip(skin[None, None, :] + tex, 0, 255).astype(np.uint8)
    m = mask > 0
    frame[m] = hand[m]
    return mask
