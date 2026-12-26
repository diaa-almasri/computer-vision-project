"""Step 4: Otsu vs Adaptive threshold under uneven lighting / shadow.

    python tools/step4_threshold_compare.py [image]    (no image -> synthetic scene with a lighting gradient)
Saves results/step4_threshold.png (gray | Otsu | Adaptive) for a uniform and a shaded version.
"""
import sys
from pathlib import Path
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.config import Config
from ar_wordsearch.preprocess import adaptive, make_working_copy, otsu
from ar_wordsearch.synthetic import make_case


def main():
    cfg = Config()
    if len(sys.argv) > 1:
        imgs = [("image", cv.imread(sys.argv[1]))]
    else:
        w = ["PYTHON", "VISION"]
        imgs = [("uniform light", make_case(w, seed=1, width=480)["frame"]),
                ("strong shadow", make_case(w, seed=1, width=480, light_gradient=0.6)["frame"])]
    rows = []
    for name, f in imgs:
        g = cv.GaussianBlur(make_working_copy(f, cfg.proc_width).gray, (5, 5), 0)
        t, bo = otsu(g)
        ba = adaptive(g, cfg.adaptive_block, cfg.adaptive_C)
        print(f"{name:<14} Otsu t={t:5.1f}  ink%={100 * (bo > 0).mean():5.1f}   Adaptive ink%={100 * (ba > 0).mean():5.1f}")
        rows.append(np.hstack([g, bo, ba]))
    Path("results").mkdir(exist_ok=True)
    cv.imwrite("results/step4_threshold.png", np.vstack(rows))
    print("saved results/step4_threshold.png  (columns: gray | Otsu | Adaptive)")


if __name__ == "__main__":
    main()
