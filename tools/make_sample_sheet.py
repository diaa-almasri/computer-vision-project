"""Generate a printable word-search sheet + a test image/video so you can try the program without a camera.

    python tools/make_sample_sheet.py [--rows 12 --cols 12 --words words.txt]
Outputs (folder `samples/`): sheet.png (PRINT THIS), sheet_answers.txt, scene.png (camera-like frame),
scene.avi (short clip with the sheet rotating slowly).
"""
import argparse, random, sys
from pathlib import Path
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.synthetic import place_words, render_sheet, render_scene
from ar_wordsearch.grid_layout import DIR_NAMES
from ar_wordsearch.words import load_words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--cols", type=int, default=12)
    ap.add_argument("--words", default="words.txt")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    words = load_words(a.words)
    grid, placed = place_words(words, a.rows, a.cols, random.Random(a.seed))
    sheet, sc = render_sheet(grid, extra_words=words)
    out = Path("samples"); out.mkdir(exist_ok=True)
    cv.imwrite(str(out / "sheet.png"), sheet)
    with open(out / "sheet_answers.txt", "w") as f:
        for w, (s, d) in placed.items():
            f.write(f"{w}: start(row,col)={s} dir={DIR_NAMES[d]}\n")
        for row in grid:
            f.write(" ".join(row) + "\n")
    frame, _ = render_scene(sheet, sc, width=480, angle=12, tilt=(0.08, 0.04), noise=3, blur=0.7, center=(640, 365))
    cv.imwrite(str(out / "scene.png"), frame)
    # video: the sheet is still for 45 frames (it gets read), then rotates, moves and zooms slowly (it is only tracked)
    vw = cv.VideoWriter(str(out / "scene.avi"), cv.VideoWriter_fourcc(*"MJPG"), 15, (1280, 720))
    for i in range(240):
        t = max(0, i - 45)
        fr, _ = render_scene(sheet, sc, width=470 + 40 * np.sin(t / 40.0), angle=10 + 0.9 * t,
                             tilt=(0.06, 0.03), noise=3, blur=0.7, center=(640 + 70 * np.sin(t / 55.0), 365), seed=i)
        vw.write(fr)
    vw.release()
    print("written to", out.resolve(), "\nanswers:", {w: (s, DIR_NAMES[d]) for w, (s, d) in placed.items()})


if __name__ == "__main__":
    main()
