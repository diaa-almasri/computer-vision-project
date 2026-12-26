"""T1-T3 integration: frame -> grid -> cells -> letters -> words."""
from dataclasses import dataclass
import time

from .config import Config
from .grid_detect import detect_grid
from .grid_layout import build_cell_map
from .letters import build_templates, LetterReader
from .orientation import choose_orientation
from .video import StageTimer


@dataclass
class FrameResult:
    status: str                 # "NO_GRID" | "GRID" | "READ"
    reason: str = ""
    grid: object = None         # GridFrame
    cellmap: object = None      # unrotated cell map (available right after detection)
    oriented: object = None     # Oriented (after read)
    timings: dict = None


class WordSearchPipeline:
    def __init__(self, words, cfg=None):
        self.cfg = cfg or Config()
        self.words = list(words)
        t = time.perf_counter()
        self.templates = build_templates(self.cfg)
        self.reader = LetterReader(self.templates, self.cfg)
        self.init_time = time.perf_counter() - t
        self.timer = StageTimer()          # per-stage times (ms) shown by the live loop

    def detect(self, frame):
        """Steps 2-10. Cheap enough to run on every frame."""
        t = time.perf_counter()
        grid, why = detect_grid(frame, self.cfg, self.timer)
        dt = time.perf_counter() - t
        if grid is None:
            return FrameResult("NO_GRID", why, timings={"detect": dt})
        return FrameResult("GRID", "ok", grid, build_cell_map(grid.layout, grid.H_inv), timings={"detect": dt})

    def read(self, fr):
        """Steps 11-17 on a frame that already has a grid (slow: ~ a second; will run only once per lock in T4)."""
        if fr.status == "NO_GRID":
            return fr
        t = time.perf_counter()
        with self.timer("read letters+search"):
            fr.oriented = choose_orientation(fr.grid, self.reader, self.words, self.cfg)
        fr.timings["read"] = time.perf_counter() - t
        fr.status = "READ"
        return fr

    def process(self, frame):
        return self.read(self.detect(frame))
