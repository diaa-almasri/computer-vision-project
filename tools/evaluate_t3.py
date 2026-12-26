"""Evaluate T1-T3 on synthetic scenes with known ground truth (no camera needed).

    python tools/evaluate_t3.py [--n 30] [--font ttf|cv]

Reports: grid detection rate, layout (rows x cols) correctness, orientation correctness,
character accuracy, word detection rate, false-positive words, and read time.
"""
import argparse, random, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.synthetic import place_words, render_sheet, render_scene
from ar_wordsearch.words import load_words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--font", default="ttf", choices=["ttf", "cv"])
    ap.add_argument("--words", default=str(Path(__file__).resolve().parents[1] / "words.txt"))
    a = ap.parse_args()
    words = load_words(a.words)
    pl = WordSearchPipeline(words + ["ZEBRA", "QUARTZ"])       # two words that are never placed
    R = random.Random(1)
    tot = dict(n=0, grid=0, layout=0, orient=0, chars=0, cells=0, placed=0, found=0, false=0, tol=0)
    times = []
    for i in range(a.n):
        rows = R.randint(8, 16)
        cols = rows if R.random() < 0.6 else min(16, max(8, rows + R.choice([-2, -1, 1, 2])))   # near-square sheets
        rng = random.Random(100 + i)
        pick = R.sample(words, min(len(words), 8))
        grid, placed = place_words(pick, rows, cols, rng)
        sheet, sc = render_sheet(grid, font=a.font, extra_words=pick)
        ang = R.choice([R.uniform(-20, 20), R.uniform(70, 110), R.uniform(160, 200), R.uniform(250, 290)])
        size = int(min(rows, cols) * 0 + 480)
        frame, _ = render_scene(sheet, sc, width=size, angle=ang, tilt=(R.uniform(0, .1), R.uniform(0, .08)),
                                noise=R.uniform(0, 6), blur=R.uniform(0, 1.2), light_gradient=R.uniform(0, .3),
                                center=(640, 365), seed=i)
        tot["n"] += 1
        fr = pl.detect(frame)
        if fr.status != "GRID":
            print(f"[{i:02d}] {rows}x{cols} ang={ang:6.1f} NO GRID: {fr.reason}")
            continue
        tot["grid"] += 1
        tot["layout"] += (fr.grid.layout.rows, fr.grid.layout.cols) in ((rows, cols), (cols, rows))
        fr = pl.read(fr)
        times.append(fr.timings["read"])
        o = fr.oriented
        t, rd = np.array(grid), np.array(o.reading.letters)
        ok_shape = t.shape == rd.shape
        tot["orient"] += ok_shape and (t == rd).mean() > 0.5
        if ok_shape:
            tot["chars"] += int((t == rd).sum()); tot["cells"] += t.size
        got = {w for w, r in o.words.items() if r.status in ("found", "uncertain")}
        exact = {w for w, r in o.words.items() if r.status == "found"}
        tot["placed"] += len(placed); tot["found"] += len(got & set(placed)); tot["false"] += len(got - set(placed))
        tot["tol"] += len(got - exact)
        print(f"[{i:02d}] {rows}x{cols} ang={ang:6.1f} k={o.k} char_acc={(t == rd).mean() if ok_shape else float('nan'):.3f} "
              f"words {len(got & set(placed))}/{len(placed)} false={sorted(got - set(placed))} read={times[-1]:.2f}s")
    n = tot["n"]
    print("\n==== SUMMARY ====")
    print(f"grid detected   : {tot['grid']}/{n}")
    print(f"layout correct  : {tot['layout']}/{tot['grid']}")
    print(f"orientation ok  : {tot['orient']}/{tot['grid']}")
    print(f"character acc.  : {tot['chars'] / max(tot['cells'], 1):.3f}")
    print(f"word detection  : {tot['found']}/{tot['placed']} = {tot['found'] / max(tot['placed'], 1):.3f}  (of which tolerant: {tot['tol']})")
    print(f"false positives : {tot['false']}")
    if times:
        print(f"read time       : mean {np.mean(times):.2f}s  max {np.max(times):.2f}s")


if __name__ == "__main__":
    main()
