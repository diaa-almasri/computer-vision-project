"""Real-Time AR Word Search Solver (T1-T5).

    python -m ar_wordsearch --source 0 --words words.txt

Keys:  Q / Esc quit | Space pause | S snapshot | D debug mode | R reset (back to SEARCH) | M mirror on/off
Other options:  --mirror (camera delivers a mirrored image), --out demo.mp4 (record the annotated video),
                --headless (no window), --image file.png (one-shot read of a still image, T3 style)
"""
import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from . import viz
from .config import Config
from .pipeline import WordSearchPipeline
from .solver import ARSolver, TRACK
from .video import FpsMeter, VideoSource
from .words import load_words


# ---------------------------------------------------------------------------------------------- still image mode
def print_result(fr, words, cfg):
    o = fr.oriented
    print(f"\nGrid {o.layout.rows}x{o.layout.cols}, orientation k={o.k} (x90 deg clockwise), "
          f"mean confidence {o.reading.mean_conf:.2f}, unreadable cells {o.reading.unreadable}, "
          f"read time {fr.timings['read']:.2f}s")
    cell_px = float(np.linalg.norm(o.cellmap.centers_cam[0, 1] - o.cellmap.centers_cam[0, 0]))
    print(f"Cell size in the camera frame: about {cell_px:.0f} px", end="")
    print("   <-- TOO SMALL: move the sheet closer (aim for 30+ px)" if cell_px < 28 else "")
    for row in o.reading.letters:
        print(" ".join(row))
    for w in words:
        r = o.words[w]
        if r.match is None:
            print(f"  {w:<12} NOT FOUND")
        else:
            m = r.match
            extra = "" if not m.tolerant else f"  uncertain, substitutions={m.substitutions}"
            print(f"  {w:<12} {r.status.upper():<9} start(row,col)={m.start} dir={m.direction_name}{extra}")
    low = viz.low_conf_cells(o, cfg.low_conf_thresh)
    print(f"\nLow-confidence cells (< {cfg.low_conf_thresh}): {len(low)}   [row, col are counted from 1]")
    for conf, r, c in low[:20]:
        cand = o.reading.candidates[r][c]
        top3 = "  ".join(f"{l}={v:.2f}" for l, v in cand) if cand else "unreadable"
        print(f"  row {r + 1:>2}, col {c + 1:>2}:  {top3}")
    if len(low) > 20:
        print(f"  ... and {len(low) - 20} more")


def run_image(path, words, cfg, snap_dir):
    img = cv.imread(path)
    if img is None:
        print("Could not read the image:", path)
        return
    pipe = WordSearchPipeline(words, cfg)
    fr = pipe.detect(img)
    if fr.status != "GRID":
        print("No Grid:", fr.reason)
        return
    res = pipe.read(fr)
    print_result(res, words, cfg)
    Path(snap_dir).mkdir(exist_ok=True)
    out = Path(snap_dir) / "last_read.png"
    cv.imwrite(str(out), viz.render_reading(res.oriented, cfg.low_conf_thresh))
    print(f"saved {out}  (red boxes = low-confidence cells)")


# ---------------------------------------------------------------------------------------------- video / camera
def summary(solver):
    st = solver.stats
    print("\n==== summary ====")
    print(f"final state: {solver.state}")
    for w in solver.words:
        r = solver.results.get(w)
        if r is None:
            print(f"  {w:<12} -")
        elif r.match is None:
            print(f"  {w:<12} NOT FOUND")
        else:
            m = r.match
            print(f"  {w:<12} {r.status.upper():<9} start(row,col)={m.start} dir={m.direction_name}")
    print(f"full detections {st['full_detections']} | cells read {st['cells_read']} | orientation runs {st['orientation_runs']} | "
          f"searches {st['researches']} | lost {st['lost']} (recovered {st['recovered']}) | sheets replaced {st['replaced']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ar_wordsearch")
    ap.add_argument("--source", default="0", help="camera index, video file, or a folder of images")
    ap.add_argument("--image", help="read one still image and print the result (no tracking)")
    ap.add_argument("--words", default="words.txt")
    ap.add_argument("--mirror", action="store_true", help="the camera image is mirrored: flip it before processing")
    ap.add_argument("--debug", action="store_true", help="start in Debug mode")
    ap.add_argument("--headless", action="store_true", help="no window (use with --max-frames and/or --out)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until the source ends)")
    ap.add_argument("--out", help="write the annotated video here (e.g. demo.mp4)")
    ap.add_argument("--snapshots", default="snapshots")
    a = ap.parse_args(argv)

    cfg = Config()
    words = load_words(a.words)
    print(f"{len(words)} words loaded from {a.words}: {', '.join(words)}")
    if a.image:
        run_image(a.image, words, cfg, a.snapshots)
        return

    src = VideoSource(a.source, cfg.request_width, cfg.request_height)
    print(f"source: {src.kind}")
    solver = ARSolver(words, cfg)
    fps_meter, debug, paused, mirror = FpsMeter(), a.debug, False, a.mirror
    writer, frame, fps, last_state, n = None, None, 0.0, None, 0
    Path(a.snapshots).mkdir(exist_ok=True)
    if a.headless and not a.max_frames and src.kind == "camera/video" and a.source.isdigit():
        a.max_frames = 300
    try:
        while True:
            if not paused or frame is None:
                frame = src.read()
                if frame is None:
                    break
                if mirror:
                    frame = cv.flip(frame, 1)
                solver.step(frame)
                fps = fps_meter.tick()
                n += 1
            if solver.state != last_state:
                print(f"[frame {n:>5}] {last_state or '-'} -> {solver.state}")
                last_state = solver.state
            view = solver.render(frame, fps, debug)
            if a.out:
                if writer is None:
                    h, w = view.shape[:2]
                    writer = cv.VideoWriter(a.out, cv.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
                writer.write(view)
            if not a.headless:
                cv.imshow("AR Word Search", view)
                k = cv.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                elif k == ord(" "):
                    paused = not paused
                elif k == ord("d"):
                    debug = not debug
                elif k == ord("m"):
                    mirror = not mirror
                elif k == ord("r"):
                    solver.reset()
                    print("reset -> SEARCH")
                elif k == ord("s"):
                    p = Path(a.snapshots) / f"snap_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    cv.imwrite(str(p), view)
                    print("saved", p)
            if a.max_frames and n >= a.max_frames:
                break
    finally:
        src.release()
        if writer is not None:
            writer.release()
        if fps_meter.samples:
            print(fps_meter.summary())
            print("video saved:", a.out)
        if not a.headless:
            cv.destroyAllWindows()
    summary(solver)


if __name__ == "__main__":
    main()
