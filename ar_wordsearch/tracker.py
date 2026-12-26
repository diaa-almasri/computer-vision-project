"""Step 19: tracking of the sheet pose with Lucas-Kanade optical flow + findHomography (RANSAC).

Pose = H_grid2cam: 3x3 matrix mapping a pixel of the straightened grid canvas to the camera frame.
The tracked points keep fixed *reference coordinates on the grid canvas*, so every frame the pose is
re-estimated directly from the reference (no frame-to-frame matrix products => no accumulated matrix error).
"""
from dataclasses import dataclass
import cv2 as cv
import numpy as np


@dataclass
class TrackStatus:
    ok: bool
    H: np.ndarray = None          # grid -> camera
    n_inliers: int = 0
    n_ref: int = 0
    ratio: float = 0.0            # inliers / reference points at (re)seeding
    reproj_err: float = 0.0       # mean reprojection error of the inliers (px, full resolution)
    reason: str = ""


def proj(H, pts):
    return cv.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), np.asarray(H, np.float64)).reshape(-1, 2)


def canvas_rect(size_wh):
    W, H = size_wh
    return np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)


class PaperTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.prev = None          # previous small gray image
        self.ref = None           # (N,2) reference points in grid-canvas coordinates
        self.pts = None           # (N,1,2) current points (small-image coordinates)
        self.n0 = 0
        self.scale = (1.0, 1.0)
        self.H = None

    # ---------------------------------------------------------------- helpers
    def _small(self, frame):
        h, w = frame.shape[:2]
        sw = self.cfg.proc_width
        if w > sw:
            small = cv.resize(frame, (sw, int(round(h * sw / w))), interpolation=cv.INTER_AREA)
        else:
            small = frame
        g = cv.cvtColor(small, cv.COLOR_BGR2GRAY) if small.ndim == 3 else small
        return g, (w / g.shape[1], h / g.shape[0])

    def seed(self, frame, H_grid2cam, canvas_wh, exclude_mask_canvas=None):
        """(Re)select Shi-Tomasi corners inside the projected grid and store their grid coordinates."""
        cfg = self.cfg
        gray, sc = self._small(frame)
        quad = proj(H_grid2cam, canvas_rect(canvas_wh)) / np.array(sc, np.float32)
        mask = np.zeros(gray.shape, np.uint8)
        cv.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
        mask = cv.erode(mask, np.ones((7, 7), np.uint8))
        pts = cv.goodFeaturesToTrack(gray, cfg.lk_max_points, cfg.lk_quality, cfg.lk_min_distance, mask=mask, blockSize=5)
        if pts is None or len(pts) < cfg.min_track_points:
            return False
        full = pts.reshape(-1, 2) * np.array(sc, np.float32)
        ref = proj(np.linalg.inv(H_grid2cam), full)
        if exclude_mask_canvas is not None:                      # do not seed on the hand
            hh, ww = exclude_mask_canvas.shape[:2]
            ix = np.clip(ref[:, 0].round().astype(int), 0, ww - 1)
            iy = np.clip(ref[:, 1].round().astype(int), 0, hh - 1)
            keep = exclude_mask_canvas[iy, ix] == 0
            pts, ref = pts[keep], ref[keep]
            if len(pts) < cfg.min_track_points:
                return False
        self.prev, self.scale = gray, sc
        self.pts = pts.astype(np.float32).reshape(-1, 1, 2)
        self.ref = ref.astype(np.float32)
        self.n0 = len(self.ref)
        self.H = np.asarray(H_grid2cam, np.float64)
        return True

    def transform_ref(self, M):
        """The grid canvas was rotated/changed by the 3x3 matrix M: express the reference points in the new canvas."""
        if self.ref is not None:
            self.ref = proj(M, self.ref).astype(np.float32)

    # ---------------------------------------------------------------- per frame
    def update(self, frame):
        cfg = self.cfg
        if self.prev is None or self.pts is None:
            return TrackStatus(False, reason="not seeded")
        gray, sc = self._small(frame)
        crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01)
        win = (cfg.lk_win, cfg.lk_win)
        p1, st, _ = cv.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, winSize=win, maxLevel=cfg.lk_levels, criteria=crit)
        if p1 is None:
            return TrackStatus(False, n_ref=self.n0, reason="flow failed")
        pb, st2, _ = cv.calcOpticalFlowPyrLK(gray, self.prev, p1, None, winSize=win, maxLevel=cfg.lk_levels, criteria=crit)
        fb = np.linalg.norm(self.pts.reshape(-1, 2) - pb.reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < cfg.lk_fb_thresh)
        h, w = gray.shape
        q = p1.reshape(-1, 2)
        good &= (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w) & (q[:, 1] < h)
        if good.sum() < max(cfg.min_track_points, 4):
            return TrackStatus(False, n_inliers=int(good.sum()), n_ref=self.n0, reason="too few tracked points")
        ref = self.ref[good]
        cur_full = q[good] * np.array(sc, np.float32)
        H, inl = cv.findHomography(ref, cur_full, cv.RANSAC, cfg.ransac_thresh)
        if H is None:
            return TrackStatus(False, n_ref=self.n0, reason="homography failed")
        inl = inl.ravel() == 1
        n_in = int(inl.sum())
        if n_in < cfg.min_track_points:
            return TrackStatus(False, n_inliers=n_in, n_ref=self.n0, reason="too few inliers")
        err = float(np.linalg.norm(proj(H, ref[inl]) - cur_full[inl], axis=1).mean())
        self.ref, self.pts = ref[inl], q[good][inl].reshape(-1, 1, 2).astype(np.float32)
        self.prev, self.H, self.scale = gray, H, sc
        return TrackStatus(True, H, n_in, self.n0, n_in / float(max(self.n0, 1)), err)

    def points_cam(self):
        """Current tracked points in camera (full-resolution) coordinates, for the debug view."""
        if self.pts is None:
            return np.zeros((0, 2), np.float32)
        return self.pts.reshape(-1, 2) * np.array(self.scale, np.float32)
