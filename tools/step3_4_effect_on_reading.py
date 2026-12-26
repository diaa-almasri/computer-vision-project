"""T1 requirement: effect of the filters (Gaussian / Median / Bilateral) and of the binarisation (Otsu / Adaptive)
on LETTER READING, including uneven lighting and synthetic motion blur.

    python tools/step3_4_effect_on_reading.py [--seeds 4]

For every condition the grid is detected once; then the same warped grid is read with each setting and the
character accuracy against the known ground truth is printed (plus the filter time on the warped image).
"""
import argparse, random, sys, time
from pathlib import Path
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.config import Config
from ar_wordsearch.grid_detect import detect_grid
from ar_wordsearch.letters import LetterReader, build_templates, read_grid
from ar_wordsearch.preprocess import denoise
from ar_wordsearch.synthetic import place_words, render_sheet, render_scene
from ar_wordsearch.words import load_words

TTF = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
CONDS = {
    "clean": {},
    "gaussian noise s=14": dict(noise=14),
    "uneven light (gradient .5)": dict(light_gradient=0.5),
    "gradient + noise 8": dict(light_gradient=0.45, noise=8),
    "motion blur 9px": dict(motion=(9, 20)),
    "motion blur 15px": dict(motion=(15, 20)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    words = load_words(Path(__file__).resolve().parents[1] / "words.txt")
    base = Config()
    reader = LetterReader(build_templates(base), base)
    settings = [("none/otsu", "none", "otsu"), ("gaussian/otsu", "gaussian", "otsu"), ("median/otsu", "median", "otsu"),
                ("bilateral/otsu", "bilateral", "otsu"), ("none/adaptive", "none", "adaptive"), ("median/adaptive", "median", "adaptive")]
    print(f"{'condition':<28}" + "".join(f"{n:>17}" for n, _, _ in settings))
    for cname, kw in CONDS.items():
        acc = {n: [] for n, _, _ in settings}
        for sd in range(a.seeds):
            grid, _ = place_words(words[:6], 12, 12, random.Random(sd))
            sheet, sc = render_sheet(grid, ttf=TTF, extra_words=words[:6])
            frame, _ = render_scene(sheet, sc, width=480, angle=random.Random(sd).uniform(-10, 10), center=(640, 365), seed=sd, **kw)
            g, _ = detect_grid(frame, base)
            if g is None:
                continue
            for n, den, thr in settings:
                cfg = Config(); cfg.cell_threshold = thr
                gray = g.warped_gray if den == "none" else denoise(g.warped_gray, den, cfg)
                rd = read_grid(gray, g.layout, reader, cfg).letters
                if len(rd) == 12 and len(rd[0]) == 12:
                    acc[n].append(np.mean([rd[r][c] == grid[r][c] for r in range(12) for c in range(12)]))
        print(f"{cname:<28}" + "".join(f"{np.mean(acc[n]) if acc[n] else float('nan'):>17.3f}" for n, _, _ in settings))
    g_img = np.random.default_rng(0).integers(0, 255, (800, 800), dtype=np.uint8)
    print("\nfilter time on a 800x800 gray image:", end=" ")
    for m in ("gaussian", "median", "bilateral"):
        t = time.perf_counter(); [denoise(g_img, m, base) for _ in range(10)]
        print(f"{m} {(time.perf_counter() - t) * 100:.1f} ms", end="  ")
    print()


if __name__ == "__main__":
    main()
