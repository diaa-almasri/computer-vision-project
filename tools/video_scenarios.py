"""Synthetic test videos with exact ground truth (sheet corners, hand mask, expected words) for T4/T5.

Every scenario is a generator of (frame, truth) with truth = dict(quad=4x2 camera corners of the grid frame in the
order of the sheet (TL,TR,BR,BL of the PRINTED sheet), hand=mask or None, sheet_id=int).
"""
import random
import sys
from pathlib import Path
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.synthetic import (place_words, render_sheet, homography_3d, project_points, render_from_H, draw_hand)

TTF = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
WORDS = ["PYTHON", "VISION", "CAMERA", "MATRIX", "LEVEL", "PIXEL", "KERNEL", "BINARY"]


class Sheet:
    def __init__(self, seed=1, rows=12, cols=12, words=WORDS[:6], extra=("ZEBRA",)):
        self.grid, self.placed = place_words(words, rows, cols, random.Random(seed))
        self.img, self.corners = render_sheet(self.grid, ttf=TTF, extra_words=list(words) + list(extra))
        self.wh = (self.img.shape[1], self.img.shape[0])
        self.gw = float(self.corners[1][0] - self.corners[0][0])
        self.rows, self.cols, self.words = rows, cols, list(words)

    def H(self, apparent=520, roll=0.0, pitch=0.0, yaw=0.0, center=(640, 360), shift=(0, 0)):
        # put the GRID centre (not the sheet centre) at `center`
        H = homography_3d(self.wh, apparent, self.gw, roll=roll, pitch=pitch, yaw=yaw, center=center, shift=shift)
        gc = self.corners.mean(axis=0)
        p = project_points(H, [gc])[0]
        T = np.array([[1, 0, center[0] - p[0]], [0, 1, center[1] - p[1]], [0, 0, 1]], np.float64)
        return T @ H


def frame_of(sheet, H, hand=None, **kw):
    f = render_from_H(sheet.img, H, **kw)
    mask = None
    if hand is not None:
        mask = draw_hand(f, *hand)
    return f, dict(quad=project_points(H, sheet.corners), hand=mask, H=H)


def static(sheet, n=90, jitter=0.7, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        H = sheet.H(roll=8, pitch=10, center=(640 + rng.normal(0, jitter), 360 + rng.normal(0, jitter)))
        yield frame_of(sheet, H, noise=2, seed=i)


HOLD = 45


def rotate(sheet, n=285, deg_per_frame=1.5):
    """Still for HOLD frames (the sheet is read), then a full 360 degree turn while it is only tracked."""
    for i in range(n):
        yield frame_of(sheet, sheet.H(apparent=450, roll=max(0, i - HOLD) * deg_per_frame, pitch=12), noise=2, seed=i)


def zoom(sheet, n=225, a0=540, a1=190):
    """Still for HOLD frames, then apparent grid width a0 -> a1 -> a0 (cell 52 px ... 16 px)."""
    for i in range(n):
        t = max(0, i - HOLD) / float(n - 1 - HOLD)
        a = a0 + (a1 - a0) * (1 - abs(2 * t - 1))
        yield frame_of(sheet, sheet.H(apparent=a, roll=10, pitch=10), noise=2, seed=i)


def tilt(sheet, n=205, max_pitch=70):
    """Still for HOLD frames, then the sheet is tilted progressively up to max_pitch degrees."""
    for i in range(n):
        p = max_pitch * max(0, i - HOLD) / (n - 1 - HOLD)
        yield frame_of(sheet, sheet.H(apparent=500, roll=15, pitch=p), noise=2, seed=i)


def occlusion(sheet, n=200):
    """Still sheet; after the sheet has been read a hand enters, covers ~30% of the grid, rests, leaves."""
    for i in range(n):
        H = sheet.H(roll=5, pitch=8)
        hand = None
        if 90 <= i < 170:
            t = min(1.0, (i - 90) / 20.0) if i < 150 else max(0.0, 1 - (i - 150) / 20.0)
            c = np.array([1180, 330]) + (np.array([800, 330]) - np.array([1180, 330])) * t
            hand = (tuple(c), 190.0, 90.0)
        yield frame_of(sheet, H, hand=hand, noise=2, seed=i)


def hand_moving_sheet(sheet, n=220):
    """Sheet drifting slowly while a hand rests on it from frame 110."""
    for i in range(n):
        H = sheet.H(roll=5 + 0.2 * i, pitch=8, center=(640 + 80 * np.sin(i / 40.0), 360))
        hand = None
        if i >= 110:
            pts = project_points(H, [sheet.corners.mean(axis=0) + np.array([200, 0])])[0]
            hand = (tuple(pts), 190.0, 90.0)
        yield frame_of(sheet, H, hand=hand, noise=2, seed=i)


def lighting(sheet, n=220):
    for i in range(n):
        t = i / (n - 1)
        gain = 1.0 - 0.55 * np.sin(np.pi * t)                 # dims to 45 % and back
        grad = 0.5 * np.sin(np.pi * t) ** 2                   # strong left-to-right shadow in the middle
        yield frame_of(sheet, sheet.H(roll=6, pitch=10), gain=gain, gradient=grad, noise=3, seed=i)


def replace(sheet, other, n=100):
    """Sheet A, an empty desk for a moment, then another sheet B (same size, other letters)."""
    for i in range(n):
        yield frame_of(sheet, sheet.H(roll=4, pitch=8), noise=2, seed=i)
    for i in range(12):
        f, tr = frame_of(sheet, sheet.H(roll=4, pitch=8, shift=(4000, 0)), noise=2, seed=i)       # off screen
        yield f, dict(quad=None, hand=None, H=None)
    for i in range(n):
        yield frame_of(other, other.H(roll=4, pitch=8), noise=2, seed=i)


def fast_motion(sheet, n=200):
    """Hand-held motion: bursts of fast movement with motion blur, calm periods in between."""
    for i in range(n):
        phase = (i // 40) % 2
        if phase == 1 and i >= 40:                # fast burst
            dx = 25 * np.sin(i * 0.9)
            H = sheet.H(roll=5 + 0.8 * (i % 40), pitch=10, center=(640 + 150 * np.sin(i / 6.0), 360))
            f, tr = frame_of(sheet, H, motion=(17, 15), noise=2, seed=i)
        else:
            H = sheet.H(roll=5, pitch=10, center=(640 + 60 * np.cos(0.0), 360))
            f, tr = frame_of(sheet, H, noise=2, seed=i)
        yield f, tr


def pen(sheet, n=180):
    """Still sheet; from frame 90 a pen (thin dark blue bar, 16 px) lies across the grid for 60 frames."""
    for i in range(n):
        f, tr = frame_of(sheet, sheet.H(roll=5, pitch=8), noise=2, seed=i)
        if 90 <= i < 150:
            m = np.zeros(f.shape[:2], np.uint8)
            a = np.array([880 - 0.5 * (i - 90), 230]); b = np.array([690 - 0.5 * (i - 90), 520])
            cv.line(m, tuple(a.astype(int)), tuple(b.astype(int)), 255, 16, cv.LINE_AA)
            cv.circle(m, tuple(a.astype(int)), 9, 255, -1, cv.LINE_AA)
            f[m > 0] = (110, 50, 25)
            tr["hand"] = m
        yield f, tr


SCENARIOS = dict(pen=pen, static=static, rotate=rotate, zoom=zoom, tilt=tilt, occlusion=occlusion,
                 hand_moving=hand_moving_sheet, lighting=lighting, fast_motion=fast_motion)
