"""T4 + T5: the real-time application logic.

State machine (step 18):   SEARCH -> LOCK -> READ -> TRACK -> LOST -> SEARCH
  SEARCH  full grid detection on every frame until a valid grid is found
  LOCK    the sheet is followed by Lucas-Kanade tracking; wait until it is still and sharp (no motion blur)
  READ    orientation (once) + letters decided by VOTING over several sharp frames (time-budgeted per frame)
  TRACK   only tracking (+ AR overlay); letters are not read again except a light periodic check that detects
          a replaced sheet or a changed letter matrix
  LOST    the pose was lost: a few frames to recover the same sheet, otherwise back to SEARCH
"""
import random
import time
from collections import deque

import cv2 as cv
import numpy as np

from .config import Config
from .grid_detect import detect_grid, GridFrame
from .grid_layout import build_neighbors, rotation_matrix
from .letters import cell_image, extract_letter
from .occlusion import OcclusionDetector, normalize_illumination
from .orientation import choose_orientation
from .overlay import OverlayRenderer, PoseSmoother, draw_status_bar
from .pipeline import WordSearchPipeline
from .search import search_words
from .tracker import PaperTracker, proj, canvas_rect
from .voting import CellVotes
from . import viz

SEARCH, LOCK, READ, TRACK, LOST = "SEARCH", "LOCK", "READ", "TRACK", "LOST"


def _align_quad(new, pred):
    """Cyclic shift s of the detected corners that best matches the predicted ones. Returns (rolled, s, mean_err)."""
    best = None
    for s in range(4):
        rolled = np.roll(new, -s, axis=0)
        err = float(np.linalg.norm(rolled - pred, axis=1).mean())
        if best is None or err < best[2]:
            best = (rolled, s, err)
    return best


class ARSolver:
    def __init__(self, words, cfg=None):
        self.cfg = cfg or Config()
        self.words = list(words)
        self.pipe = WordSearchPipeline(self.words, self.cfg)
        self.timer = self.pipe.timer
        self.tracker = PaperTracker(self.cfg)
        self.overlay = OverlayRenderer(self.cfg, self.words)
        self.smoother = PoseSmoother(self.cfg)
        self.frame_no = 0
        self.stats = dict(full_detections=0, pose_adopted=0, cells_read=0, orientation_runs=0, replaced=0, lost=0,
                          recovered=0, rechecks=0, researches=0)
        self.rng = random.Random(0)
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self):
        """Key R / lost for too long / sheet replaced: everything back to SEARCH."""
        self.state = SEARCH
        self.tracker.reset()
        self.smoother.reset()
        self.H_g2c = None                 # pose: grid canvas -> camera (raw tracker output)
        self.H_disp = None                # smoothed pose used for drawing
        self.canvas, self.layout = None, None
        self.rows = self.cols = 0
        self.quad_grid = None             # the 4 frame corners in grid-canvas coordinates (clockwise cyclic order)
        self.oriented = False
        self.orient_retry = 0
        self.votes, self.attempts, self.neighbors = None, None, None
        self.reading, self.results = None, {}
        self.occ, self.occ_frac, self.occ_cells = None, 0.0, None
        self.stable_count, self.speed, self.sharp = 0, 0.0, True
        self.sharp_hist = deque(maxlen=self.cfg.sharp_history)
        self.prev_corners, self.last_quad_cam = None, None
        self.last_detect_frame = -999
        self.read_frames, self.cell_ptr = 0, 0
        self.check_bad, self.last_check_frame, self.fast_check = 0, 0, False
        self.lost_count, self.lost_prev = 0, None
        self.ts, self.corner_err, self.msg = None, None, ""
        self.gray_small, self.small_canvas = None, None

    # ------------------------------------------------------------------ public
    def step(self, frame):
        """Process one camera frame (updates state, pose and results)."""
        self.frame_no += 1
        if self.state == SEARCH:
            self._search(frame)
        elif self.state == LOST:
            self._lost(frame)
        else:
            self._tracked(frame)

    def render(self, frame, fps=0.0, debug=False, keep_cov=False):
        """Frame with the AR overlay + status bar (drawn on a copy)."""
        out = frame.copy()
        if self.state == TRACK and self.results and self.H_disp is not None:
            with self.timer("overlay"):
                self.overlay.draw(out, self.H_disp, self.results, self.layout, self.canvas,
                                  self._occ_canvas_mask(), keep_cov=keep_cov)
        if debug:
            self._draw_debug(out)
        draw_status_bar(out, self._status_text(), fps, self.words, self.results, self.overlay.color)
        if debug:
            self._draw_debug_text(out)
        return out

    # ------------------------------------------------------------------ SEARCH
    def _search(self, frame):
        fr = self.pipe.detect(frame)
        self.stats["full_detections"] += 1
        if fr.status != "GRID":
            self.msg = "No Grid"
            return
        g = fr.grid
        self.canvas, self.layout = g.size, g.layout
        self.rows, self.cols = g.layout.rows, g.layout.cols
        self.H_g2c = g.H_inv.copy()
        self.quad_grid = proj(g.H, g.corners_full)
        if not self.tracker.seed(frame, self.H_g2c, self.canvas):
            self.msg = "grid found but no features to track"
            return
        self.occ = OcclusionDetector(self.cfg, self.rows, self.cols)
        self.neighbors = build_neighbors(self.rows, self.cols)
        self.votes = CellVotes(self.rows, self.cols, self.cfg)
        self.attempts = np.zeros((self.rows, self.cols), np.int32)
        self.smoother.reset()
        self.prev_corners, self.sharp_hist = None, deque(maxlen=self.cfg.sharp_history)
        self.stable_count = 0
        self.last_detect_frame = self.frame_no
        self.state = LOCK
        self.msg = ""

    # ------------------------------------------------------------------ LOCK / READ / TRACK
    def _tracked(self, frame):
        cfg = self.cfg
        with self.timer("tracking"):
            ts = self.tracker.update(frame)
        if not ts.ok:
            self._to_lost(ts.reason)
            return
        self.ts, self.H_g2c = ts, ts.H
        quad_cam = proj(self.H_g2c, self.quad_grid)
        self.speed = 0.0 if self.prev_corners is None else float(np.linalg.norm(quad_cam - self.prev_corners, axis=1).mean())
        self.prev_corners = self.last_quad_cam = quad_cam
        self.H_disp = self.smoother.update(self.H_g2c, self.canvas, self.speed)
        with self.timer("sharpness+occlusion"):
            self._analyse_small(frame)
        self._maybe_redetect(frame, ts)
        stable = self.speed < cfg.stable_speed
        if self.state == LOCK:
            self.stable_count = self.stable_count + 1 if (stable and self.sharp) else 0
            if self.stable_count >= cfg.lock_frames and self.occ.n > cfg.mog_warmup:
                self.state, self.read_frames = READ, 0
        elif self.state == READ:
            self._read_step(frame, stable)
        elif self.state == TRACK:
            if (self.frame_no - self.last_check_frame >= cfg.check_every and stable and self.sharp
                    and self.occ_frac < 0.05):
                self._recheck(frame)

    def _analyse_small(self, frame):
        """Sharpness (motion blur) and hand mask, both on a small straightened canvas."""
        cfg = self.cfg
        h, w = frame.shape[:2]
        sw = cfg.proc_width
        small = cv.resize(frame, (sw, int(round(h * sw / w))), interpolation=cv.INTER_AREA) if w > sw else frame
        sx, sy = w / small.shape[1], h / small.shape[0]
        cp = cfg.small_cell_px
        Ws, Hs = self.cols * cp, self.rows * cp
        W, H = self.canvas
        S = np.diag([Ws / float(W), Hs / float(H), 1.0])
        M = S @ np.linalg.inv(self.H_g2c) @ np.diag([sx, sy, 1.0])      # small image -> small canvas
        self.small_canvas = cv.warpPerspective(small, M, (Ws, Hs), flags=cv.INTER_LINEAR)
        sharp_val = float(cv.Laplacian(cv.cvtColor(self.small_canvas, cv.COLOR_BGR2GRAY), cv.CV_64F).var())
        self.sharp_hist.append(sharp_val)
        self.sharp = sharp_val >= cfg.sharp_ratio * max(self.sharp_hist)
        if self.sharp and self.speed < 2.0 * cfg.stable_speed:   # blurred / fast frames differ from the clean reference
            self.occ_cells, _, self.occ_frac = self.occ.update(self.small_canvas)   # everywhere: keep the last hand mask

    def _occ_canvas_mask(self):
        """Hand mask in grid-canvas coordinates (255 = covered): foreground pixels + whole occluded cells."""
        if self.occ is None or self.occ.mask is None or self.occ.frac == 0.0 and not self.occ.mask.any():
            return None
        W, H = self.canvas
        m = cv.resize(self.occ.mask, (W, H), interpolation=cv.INTER_NEAREST)
        lay = self.layout
        for r, c in zip(*np.nonzero(self.occ_cells)):
            x0, x1 = int(lay.xs[c] - lay.pitch_x / 2), int(lay.xs[c] + lay.pitch_x / 2)
            y0, y1 = int(lay.ys[r] - lay.pitch_y / 2), int(lay.ys[r] + lay.pitch_y / 2)
            m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 255
        if not m.any():
            return None
        return cv.dilate(m, np.ones((9, 9), np.uint8))

    # ------------------------------------------------------------------ Full Detection (drift / lost points)
    def _maybe_redetect(self, frame, ts):
        cfg, n = self.cfg, self.frame_no
        since = n - self.last_detect_frame
        poor = ts.ratio < cfg.reseed_ratio or ts.reproj_err > cfg.reproj_err_max
        need = (poor and since >= cfg.redetect_cooldown) or (self.occ_frac < 0.05 and since >= cfg.verify_every)
        if not need or self.occ_frac > cfg.occ_stop_frac:
            return
        self.last_detect_frame = n
        grid, _ = detect_grid(frame, cfg, self.timer)
        self.stats["full_detections"] += 1
        if grid is None:
            if poor and self.occ_frac < 0.02:                       # lost points but nothing hides the sheet: refresh features
                self.tracker.seed(frame, self.H_g2c, self.canvas)
            return
        pred = proj(self.H_g2c, self.quad_grid)
        rolled, s, err = _align_quad(grid.corners_full, pred)
        diag = float(np.linalg.norm(pred[0] - pred[2]))
        dims = (self.rows, self.cols) if s % 2 == 0 else (self.cols, self.rows)
        if err > cfg.max_pose_jump * diag or (grid.layout.rows, grid.layout.cols) != dims:
            return                                                   # something else / another sheet: keep tracking
        self.corner_err = err
        if err > cfg.adopt_err or poor:
            Hc2g = cv.getPerspectiveTransform(rolled.astype(np.float32), self.quad_grid.astype(np.float32))
            Hn = np.linalg.inv(Hc2g)
            if self.tracker.seed(frame, Hn, self.canvas, exclude_mask_canvas=self._occ_canvas_mask()):
                self.H_g2c = Hn
                self.stats["pose_adopted"] += 1

    # ------------------------------------------------------------------ READ
    def _grid_gray(self, frame):
        """Current frame straightened with the current pose (full cell resolution), optionally illumination-normalised."""
        warped = cv.warpPerspective(frame, np.linalg.inv(self.H_g2c), self.canvas, flags=cv.INTER_LINEAR)
        g = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
        if self.cfg.read_normalize:
            g = normalize_illumination(g, 1.5 * 0.5 * (self.layout.pitch_x + self.layout.pitch_y))
        return g

    def _read_step(self, frame, stable):
        cfg = self.cfg
        self.read_frames += 1
        ok = stable and self.sharp
        if not self.oriented:
            if ok and self.occ_frac < 0.05:
                self._orient(frame)
            elif self.read_frames > cfg.read_timeout:
                self._to_lost("read timeout")
            return
        if ok and self.occ_frac <= cfg.occ_stop_frac:
            with self.timer("read votes"):
                self._vote(frame)
        done = (self.attempts >= 2 * cfg.votes_needed + 2) | (self.votes.n >= cfg.votes_needed)
        if done.all() or self.read_frames > cfg.read_timeout:
            self._finalize()

    def _orient(self, frame):
        """Step 15, once: read the 4 rotations, decide by words found, then express everything in that orientation."""
        cfg = self.cfg
        W, H = self.canvas
        Hc2g = np.linalg.inv(self.H_g2c)
        gray = self._grid_gray(frame)
        tmp = GridFrame(proj(self.H_g2c, canvas_rect(self.canvas)), Hc2g, self.H_g2c.copy(), None, gray, (W, H), self.layout)
        with self.timer("orientation (once)"):
            o = choose_orientation(tmp, self.pipe.reader, self.words, cfg)
        self.stats["orientation_runs"] += 1
        if o.k != 0:
            R = rotation_matrix(o.k, (W, H))
            self.tracker.transform_ref(R)
            self.quad_grid = proj(R, self.quad_grid)
        self.H_g2c = o.H_inv.copy()
        self.canvas = (o.gray.shape[1], o.gray.shape[0])
        self.layout = o.layout
        if (self.rows, self.cols) != (o.layout.rows, o.layout.cols) or o.k != 0:
            self.rows, self.cols = o.layout.rows, o.layout.cols
            self.occ = OcclusionDetector(cfg, self.rows, self.cols)      # canvas changed: relearn the clean sheet
            self.occ_cells, self.occ_frac = np.zeros((self.rows, self.cols), bool), 0.0
        self.neighbors = build_neighbors(self.rows, self.cols)
        self.votes = CellVotes(self.rows, self.cols, cfg)
        self.votes.add_reading(o.reading)
        self.votes.update_adopted()
        self.attempts = np.ones((self.rows, self.cols), np.int32)
        self.smoother.reset()
        self.prev_corners = None
        self.oriented = True
        self.cell_ptr = 0

    def _read_cells(self, gray, cells, budget_s=None):
        """Read the given (r,c) cells of the straightened grid and add the votes. Returns [(r,c,top3)]."""
        out, t0 = [], time.perf_counter()
        for r, c in cells:
            if budget_s is not None and time.perf_counter() - t0 > budget_s:
                break
            self.attempts[r, c] += 1
            if self.occ_cells is not None and self.occ_cells[r, c]:
                continue
            img = cell_image(gray, self.layout, r, c)
            patch = extract_letter(img, self.cfg) if img is not None else None
            if patch is None:
                continue
            top = self.pipe.reader.read_patch(patch, refine_top=self.cfg.vote_refine_top)
            out.append((r, c, top))
            self.stats["cells_read"] += 1
        return out

    def _vote(self, frame):
        """Read cells round-robin from the straightened current frame until the per-frame time budget is used."""
        cfg = self.cfg
        gray = self._grid_gray(frame)
        total, t0, scanned = self.rows * self.cols, time.perf_counter(), 0
        while scanned < total and time.perf_counter() - t0 < cfg.vote_budget_ms / 1000.0:
            idx = self.cell_ptr % total
            self.cell_ptr += 1
            scanned += 1
            r, c = divmod(idx, self.cols)
            if self.votes.n[r, c] >= cfg.votes_needed or self.attempts[r, c] >= 2 * cfg.votes_needed + 2:
                continue
            for rr, cc, top in self._read_cells(gray, [(r, c)]):
                self.votes.add(rr, cc, top)
        self.votes.update_adopted()

    def _finalize(self):
        cfg = self.cfg
        self.votes.update_adopted()
        self.reading = self.votes.reading()
        self.results = search_words(self.reading, self.neighbors, self.words, cfg)
        self.stats["researches"] += 1
        found = sum(r.status in ("found", "uncertain") for r in self.results.values())
        if found == 0 and self.words and self.orient_retry < 1:
            self.orient_retry += 1                      # nothing found: the orientation may have been decided on a bad frame
            self.oriented = False
            self.results = {}
            return
        self.state = TRACK
        self.last_check_frame = self.frame_no
        self.check_bad = 0

    # ------------------------------------------------------------------ TRACK: light check of the letters
    def _recheck(self, frame):
        """Re-read a few cells. Many disagreements => another sheet (go to SEARCH); small changes => update votes and
        search again only if an adopted letter really changed."""
        cfg = self.cfg
        self.last_check_frame = self.frame_no
        self.stats["rechecks"] += 1
        gray = self._grid_gray(frame)
        cells = [(r, c) for r in range(self.rows) for c in range(self.cols) if not self.occ_cells[r, c]]
        sample = self.rng.sample(cells, min(cfg.check_sample, len(cells)))
        with self.timer("re-check"):
            reads = self._read_cells(gray, sample, budget_s=0.06)
        judged = [(r, c, top) for r, c, top in reads if top[0][1] >= 0.55]
        if len(judged) < 5:
            return
        bad = sum(1 for r, c, top in judged if top[0][0] != self.votes.adopted[r][c]) / float(len(judged))
        need = 1 if self.fast_check else cfg.replace_checks
        if bad >= cfg.replace_mismatch:
            self.check_bad += 1
            if self.check_bad >= need:
                self.stats["replaced"] += 1
                self.reset()
                self.msg = "sheet replaced"
            return
        self.check_bad, self.fast_check = 0, False
        for r, c, top in reads:
            self.votes.add(r, c, top)
        if self.votes.update_adopted():                  # the letter matrix really changed: search again
            self.reading = self.votes.reading()
            self.results = search_words(self.reading, self.neighbors, self.words, cfg)
            self.stats["researches"] += 1

    # ------------------------------------------------------------------ LOST
    def _to_lost(self, reason):
        self.lost_prev = self.state
        self.state, self.lost_count, self.msg = LOST, 0, reason
        self.stats["lost"] += 1

    def _lost(self, frame):
        cfg = self.cfg
        self.lost_count += 1
        if self.last_quad_cam is not None:
            grid, _ = detect_grid(frame, cfg, self.timer)
            self.stats["full_detections"] += 1
            if grid is not None:
                rolled, s, err = _align_quad(grid.corners_full, self.last_quad_cam)
                diag = float(np.linalg.norm(self.last_quad_cam[0] - self.last_quad_cam[2]))
                dims = (self.rows, self.cols) if s % 2 == 0 else (self.cols, self.rows)
                if err < cfg.recover_tol * diag and (grid.layout.rows, grid.layout.cols) == dims:
                    Hc2g = cv.getPerspectiveTransform(rolled.astype(np.float32), self.quad_grid.astype(np.float32))
                    Hn = np.linalg.inv(Hc2g)
                    if self.tracker.seed(frame, Hn, self.canvas):
                        self.H_g2c = Hn
                        self.state = self.lost_prev or LOCK
                        self.stable_count, self.prev_corners = 0, None
                        self.smoother.reset()
                        self.H_disp = self.smoother.update(self.H_g2c, self.canvas, 0.0)    # never draw with the old pose
                        self.stats["recovered"] += 1
                        if self.state == TRACK:        # it may be ANOTHER sheet in the same place: check quickly
                            self.fast_check, self.check_bad = True, 0
                            self.last_check_frame = self.frame_no - cfg.check_every + 4
                        return
        if self.lost_count >= cfg.lost_grace:
            self.reset()

    # ------------------------------------------------------------------ display
    def _status_text(self):
        s = self.state
        if s == SEARCH:
            return "SEARCH  " + (self.msg or "looking for the grid")
        if s == LOCK:
            return f"LOCK  hold still {min(self.stable_count, self.cfg.lock_frames)}/{self.cfg.lock_frames}"
        if s == READ:
            return "READ  orientation" if not self.oriented else f"READ  {int(100 * min(1.0, self.votes.progress()))}%"
        if s == TRACK:
            f = sum(r.status in ("found", "uncertain") for r in self.results.values())
            occ = f"  hand {int(100 * self.occ_frac)}%" if self.occ_frac > 0 else ""
            return f"TRACK  {f}/{len(self.words)} words{occ}"
        return f"LOST  recovering {self.lost_count}/{self.cfg.lost_grace}"

    def _draw_debug(self, img):
        if self.H_g2c is None or self.state in (SEARCH, LOST):
            return
        cv.polylines(img, [np.round(proj(self.H_g2c, self.quad_grid)).astype(np.int32).reshape(-1, 1, 2)], True, viz.GREEN, 2, cv.LINE_AA)
        for p in self.tracker.points_cam()[:150]:
            cv.circle(img, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)
        if self.occ_cells is not None and self.layout is not None and self.H_disp is not None:
            lay = self.layout
            for r, c in zip(*np.nonzero(self.occ_cells)):
                box = np.array([[lay.xs[c] - lay.pitch_x / 2, lay.ys[r] - lay.pitch_y / 2], [lay.xs[c] + lay.pitch_x / 2, lay.ys[r] - lay.pitch_y / 2],
                                [lay.xs[c] + lay.pitch_x / 2, lay.ys[r] + lay.pitch_y / 2], [lay.xs[c] - lay.pitch_x / 2, lay.ys[r] + lay.pitch_y / 2]], np.float32)
                cv.polylines(img, [np.round(proj(self.H_g2c, box)).astype(np.int32).reshape(-1, 1, 2)], True, viz.RED, 1, cv.LINE_AA)

    def _draw_debug_text(self, img):
        h, w = img.shape[:2]
        lines = []
        if self.ts is not None and self.state in (LOCK, READ, TRACK):
            lines.append(f"inliers {self.ts.n_inliers}/{self.ts.n_ref} ({100 * self.ts.ratio:.0f}%)  reproj {self.ts.reproj_err:.2f}px")
            lines.append(f"speed {self.speed:.1f}px/f  sharp {'Y' if self.sharp else 'N (blur)'}  hand {100 * self.occ_frac:.0f}%")
            if self.corner_err is not None:
                lines.append(f"pose vs full detection: {self.corner_err:.2f}px")
            if self.votes is not None and self.state == READ and self.oriented:
                lines.append(f"votes {100 * self.votes.progress():.0f}%")
        lines.append("full detections " + str(self.stats["full_detections"]) + "  cells read " + str(self.stats["cells_read"]))
        for name, ms in self.timer.ms.items():
            lines.append(f"{name:<22}{ms:6.1f} ms")
        y = h - 14 - 20 * (len(lines) - 1)
        for t in lines:
            viz.text(img, t, (10, y), viz.WHITE, 0.5)
            y += 20
