"""T5: AR overlay (steps 23-26): coloured word lines drawn on the straightened grid and projected back with the
inverse homography, pose smoothing, status bar."""
import cv2 as cv
import numpy as np

from .tracker import proj, canvas_rect
from . import viz

PALETTE = [(255, 120, 0), (0, 200, 0), (0, 0, 255), (255, 0, 200), (0, 200, 255),
           (200, 200, 0), (120, 0, 255), (0, 120, 255), (160, 255, 0), (255, 160, 160)]
NOT_FOUND_COLOR = (90, 90, 255)


class PoseSmoother:
    """Temporal smoothing of the pose (step 24). The 4 projected canvas corners are smoothed (never the matrix
    elements). The smoothing strength adapts to the speed: strong when the sheet is still (removes jitter),
    none when it moves fast (no visible lag)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.prev = None

    def reset(self):
        self.prev = None

    def update(self, H_grid2cam, canvas_wh, speed):
        rect = canvas_rect(canvas_wh)
        pts = proj(H_grid2cam, rect)
        if self.prev is None:
            self.prev = pts
        else:
            a = self.cfg.smooth_min_alpha + (1 - self.cfg.smooth_min_alpha) * min(1.0, speed / self.cfg.smooth_speed)
            self.prev = a * pts + (1 - a) * self.prev
        return cv.getPerspectiveTransform(rect, self.prev.astype(np.float32))


class OverlayRenderer:
    """Layer with the word lines in grid coordinates (premultiplied BGR + coverage). It is rebuilt only when the
    search results change (step 23); every frame it is only warped with the inverse homography and blended."""

    def __init__(self, cfg, words):
        self.cfg, self.words = cfg, list(words)
        self._key, self.layer = None, None
        self.last_cov = None          # full-frame coverage of the last draw (for the evaluation tools)

    def color(self, word):
        return PALETTE[self.words.index(word) % len(PALETTE)] if word in self.words else PALETTE[0]

    @staticmethod
    def _signature(results, canvas_wh, layout):
        sig = [canvas_wh, layout.rows, layout.cols, round(float(layout.pitch_x), 1)]
        for w, r in results.items():
            if r.match is not None:
                sig.append((w, r.status, r.match.cells[0], r.match.cells[-1]))
        return tuple(sig)

    def build(self, results, layout, canvas_wh):
        key = self._signature(results, canvas_wh, layout)
        if key == self._key:
            return self.layer
        W, H = canvas_wh
        pm = np.zeros((H, W, 3), np.float32)       # premultiplied colour
        cov = np.zeros((H, W), np.float32)
        pitch = 0.5 * (layout.pitch_x + layout.pitch_y)
        for w, r in results.items():
            if r.match is None:
                continue
            (r0, c0), (r1, c1) = r.match.cells[0], r.match.cells[-1]
            p0 = (int(round(layout.xs[c0])), int(round(layout.ys[r0])))
            p1 = (int(round(layout.xs[c1])), int(round(layout.ys[r1])))
            uncertain = r.status == "uncertain"
            th = max(3, int(round(pitch * self.cfg.line_width_frac * (0.6 if uncertain else 1.0))))
            m = np.zeros((H, W), np.uint8)
            cv.line(m, p0, p1, 255, th, cv.LINE_AA)
            cv.circle(m, p0, th // 2, 255, -1, cv.LINE_AA)          # round ends
            cv.circle(m, p1, th // 2, 255, -1, cv.LINE_AA)
            a = m.astype(np.float32) / 255.0 * (0.6 if uncertain else 1.0)
            col = np.array(self.color(w), np.float32)
            pm = pm * (1 - a[..., None]) + col[None, None, :] * a[..., None]
            cov = a + cov * (1 - a)
        self.layer = np.dstack([pm, cov * 255.0]).astype(np.float32)
        self._key = key
        return self.layer

    def draw(self, frame, H_grid2cam, results, layout, canvas_wh, occ_canvas=None, keep_cov=False):
        """Project the layer onto `frame` (in place). occ_canvas: uint8 mask (255 = hand) in grid coordinates:
        nothing is drawn there (step 25)."""
        layer = self.build(results, layout, canvas_wh)
        if layer is None or not (layer[..., 3] > 0).any():
            self.last_cov = None
            return frame
        if occ_canvas is not None:
            keep = (1.0 - occ_canvas.astype(np.float32) / 255.0)[..., None]
            layer = layer * keep
        fh, fw = frame.shape[:2]
        quad = proj(H_grid2cam, canvas_rect(canvas_wh))
        x0, y0 = np.floor(quad.min(axis=0)).astype(int)
        x1, y1 = np.ceil(quad.max(axis=0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return frame
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        wl = cv.warpPerspective(layer, T @ H_grid2cam, (x1 - x0, y1 - y0), flags=cv.INTER_LINEAR,
                                borderMode=cv.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = self.cfg.line_alpha
        cov = (wl[..., 3:4] / 255.0)
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        out = roi * (1 - a * cov) + a * wl[..., :3]
        frame[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)
        if keep_cov:
            full = np.zeros((fh, fw), np.uint8)
            full[y0:y1, x0:x1] = (cov[..., 0] * 255).astype(np.uint8)
            self.last_cov = full
        return frame


def draw_status_bar(img, text, fps, words, results, palette_of):
    """Top bar: State + FPS, then the words: found = colour of their line, uncertain = colour + '?', not found = red 'x'."""
    h, w = img.shape[:2]
    chips = []
    for wd in words:
        r = results.get(wd) if results else None
        if r is None:
            chips.append((wd, viz.WHITE))
        elif r.status == "found":
            chips.append((wd, palette_of(wd)))
        elif r.status == "uncertain":
            chips.append((wd + " ?", palette_of(wd)))
        else:
            chips.append(("x " + wd, NOT_FOUND_COLOR))
    scale, lh, pad = 0.55, 24, 10
    rows, x, cur = [], pad, []
    for t, col in chips:
        tw = cv.getTextSize(t, cv.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        if x + tw > w - pad and cur:
            rows.append(cur); cur, x = [], pad
        cur.append((t, col, x)); x += tw + 18
    if cur:
        rows.append(cur)
    bar_h = 34 + lh * len(rows)
    roi = img[:bar_h]
    img[:bar_h] = (roi.astype(np.float32) * 0.35).astype(np.uint8)
    viz.text(img, f"{text}", (pad, 24), viz.GREEN if not text.startswith(("LOST", "SEARCH")) else viz.YELLOW, 0.7, 2)
    s = f"FPS {fps:4.1f}"
    tw = cv.getTextSize(s, cv.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
    viz.text(img, s, (w - tw - pad, 24), viz.WHITE, 0.7, 2)
    for i, row in enumerate(rows):
        for t, col, xx in row:
            viz.text(img, t, (xx, 34 + lh * (i + 1) - 6), col, scale, 1)
    return img
