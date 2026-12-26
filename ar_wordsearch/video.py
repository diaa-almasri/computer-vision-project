"""Step 1: camera / video capture and FPS meter."""
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
import cv2 as cv
import numpy as np


def parse_source(s):
    """'0' -> camera index 0, otherwise a video file path."""
    return int(s) if str(s).isdigit() else str(s)


class StageTimer:
    """Time of every processing stage (ms, smoothed). Use: `with timer('warp'): ...`; `timer.ms` -> {stage: ms}."""

    def __init__(self, alpha=0.2):
        self.alpha, self.ms = alpha, {}

    @contextmanager
    def __call__(self, name):
        t = time.perf_counter()
        try:
            yield
        finally:
            v = (time.perf_counter() - t) * 1000.0
            self.ms[name] = v if name not in self.ms else (1 - self.alpha) * self.ms[name] + self.alpha * v


class FpsMeter:
    """Exponentially smoothed FPS for the on-screen counter; also keeps every instantaneous value so the
    median (the value the project requires to be >= 15 FPS) and the mean can be reported at the end."""

    def __init__(self, alpha=0.1):
        self.alpha, self.fps, self._t = alpha, 0.0, None
        self.samples = []                               # instantaneous FPS of every frame

    def tick(self):
        now = time.perf_counter()
        if self._t is not None:
            inst = 1.0 / max(now - self._t, 1e-6)
            self.samples.append(inst)
            self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._t = now
        return self.fps

    def median(self):
        return float(np.median(self.samples)) if self.samples else 0.0

    def mean(self):
        return float(np.mean(self.samples)) if self.samples else 0.0

    def summary(self):
        return (f"FPS over {len(self.samples)} frames: median {self.median():.1f} (required >= 15), "
                f"mean {self.mean():.1f}")


IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


class VideoSource:
    """ONE interface for: camera index ('0'), video file, folder of images, or a single image file.
    read() returns the next BGR frame or None when the source is exhausted (a single image is repeated)."""

    def __init__(self, source, width=1280, height=720, loop_images=False):
        self.source = parse_source(source)
        self.cap, self.files, self._i, self.kind = None, [], 0, "camera/video"
        self.loop_images = loop_images
        if isinstance(self.source, str) and Path(self.source).is_dir():
            self.kind = "folder"
            self.files = sorted(f for f in Path(self.source).iterdir() if f.suffix.lower() in IMAGE_EXT)
            if not self.files:
                raise RuntimeError(f"No images in folder: {source!r}")
        elif isinstance(self.source, str) and Path(self.source).suffix.lower() in IMAGE_EXT:
            self.kind = "image"
            if not Path(self.source).exists():
                raise RuntimeError(f"Cannot open image: {source!r}")
            self.files = [Path(self.source)]
            self.loop_images = True                # keep showing the same picture until the user quits
        else:
            if isinstance(self.source, str) and not Path(self.source).exists():
                raise FileNotFoundError(
                    f"File not found: {self.source!r}\n"
                    f"Current folder: {Path.cwd()}\n"
                    "Put the video in this folder or give its full path (in quotes), or use --source 0 for the camera.")
            if isinstance(self.source, int) and sys.platform.startswith("win"):
                self.cap = cv.VideoCapture(self.source, cv.CAP_DSHOW)   # faster start on Windows
                if not self.cap.isOpened():
                    self.cap = cv.VideoCapture(self.source)
            else:
                self.cap = cv.VideoCapture(self.source)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open video source: {source!r}")
            if isinstance(self.source, int):                            # only meaningful for cameras
                self.cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            return frame if ok else None
        if self._i >= len(self.files):
            if not self.loop_images:
                return None
            self._i = 0
        frame = cv.imread(str(self.files[self._i]))
        self._i += 1
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
