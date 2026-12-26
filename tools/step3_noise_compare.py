"""Step 3: compare GaussianBlur / medianBlur / bilateralFilter with PSNR.

    python tools/step3_noise_compare.py [image]     (no image -> synthetic scene)
Adds Gaussian and salt&pepper noise to a clean grayscale image, denoises, and prints PSNR vs the clean image.
Saves a side-by-side picture to results/step3_noise.png. PSNR: higher = closer to the clean image.
"""
import sys
from pathlib import Path
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.config import Config
from ar_wordsearch.preprocess import denoise, psnr, make_working_copy
from ar_wordsearch.synthetic import make_case


def main():
    cfg = Config()
    frame = cv.imread(sys.argv[1]) if len(sys.argv) > 1 else make_case(["PYTHON", "VISION"], seed=1, width=480)["frame"]
    clean = make_working_copy(frame, cfg.proc_width).gray
    rng = np.random.default_rng(0)
    gauss = np.clip(clean + rng.normal(0, 15, clean.shape), 0, 255).astype(np.uint8)
    sp = clean.copy(); m = rng.random(clean.shape)
    sp[m < 0.02] = 0; sp[m > 0.98] = 255
    rows = []
    for name, noisy in (("gaussian noise", gauss), ("salt&pepper", sp)):
        print(f"\n{name}:  PSNR(noisy) = {psnr(clean, noisy):.2f} dB")
        tiles = [noisy]
        for m_ in ("gaussian", "median", "bilateral"):
            t0 = cv.getTickCount(); out = denoise(noisy, m_, cfg)
            ms = (cv.getTickCount() - t0) / cv.getTickFrequency() * 1000
            print(f"   {m_:<10} PSNR = {psnr(clean, out):6.2f} dB   time = {ms:5.2f} ms")
            tiles.append(out)
        rows.append(np.hstack(tiles))
    Path("results").mkdir(exist_ok=True)
    cv.imwrite("results/step3_noise.png", np.vstack(rows))
    print("\nsaved results/step3_noise.png  (columns: noisy | gaussian | median | bilateral)")


if __name__ == "__main__":
    main()
