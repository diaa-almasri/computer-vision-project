"""T4 requirement: measure the operating limits of the reader on synthetic scenes with known truth.

    python tools/measure_limits.py

 1. smallest cell size (camera pixels) with which reading stays correct
 2. largest tilt angle that is tolerated
 3. rotation: any in-plane angle
A reading is 'correct' if character accuracy >= 95 % and every word placed in the sheet is found.
(Static scenes through the T1-T3 pipeline: detection + reading; noise/blur added to be realistic.)
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_scenarios import Sheet, WORDS, frame_of
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.synthetic import project_points

SH = Sheet(seed=3)
PIPE = WordSearchPipeline(WORDS[:6] + ["ZEBRA"])
N_SEEDS = 3


def cell_px(H):
    """Smallest distance (camera px) between neighbouring cell centres around the middle of the grid."""
    c = lambda r, k: np.array([60 + (k + 0.5) * 56, 60 + (r + 0.5) * 56], np.float32)
    P = project_points(H, [c(6, 6), c(6, 7), c(7, 6)])
    return float(min(np.linalg.norm(P[1] - P[0]), np.linalg.norm(P[2] - P[0])))


def trial(apparent=500, roll=10, pitch=10, blur=0.8, noise=3, seed=0):
    H = SH.H(apparent=apparent, roll=roll, pitch=pitch)
    frame, _ = frame_of(SH, H, noise=noise, blur=blur, seed=seed)
    fr = PIPE.process(frame)
    if fr.status != "READ":
        return cell_px(H), None, 0
    o = fr.oriented
    lt, tr = np.array(o.reading.letters), np.array(SH.grid)
    acc = float((lt == tr).mean()) if lt.shape == tr.shape else 0.0
    found = {w for w, r in o.words.items() if r.status in ("found", "uncertain")}
    return cell_px(H), acc, len(found & set(SH.placed))


def ok(acc, nf):
    return acc is not None and acc >= 0.95 and nf == len(SH.placed)


def sweep(title, values, **fixed):
    print(f"\n--- {title}")
    last_ok = None
    for key, vals in values.items():
        for v in vals:
            res = [trial(**{key: v}, **fixed, seed=s) for s in range(N_SEEDS)]
            cp = np.mean([r[0] for r in res])
            good = sum(ok(r[1], r[2]) for r in res)
            accs = [r[1] for r in res if r[1] is not None]
            print(f"  {key}={v:<6}  cell {cp:5.1f} px   correct {good}/{N_SEEDS}   char acc {np.mean(accs) if accs else float('nan'):.3f}")
            if good == N_SEEDS:
                last_ok = (v, cp)
    return last_ok


def main():
    a = sweep("1. distance: apparent grid width in the 1280x720 frame", dict(apparent=[560, 450, 360, 300, 260, 230, 200, 180, 160, 140, 120]), roll=10, pitch=10)
    b = sweep("2. tilt (pitch, degrees), grid width 500 px", dict(pitch=[0, 15, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80]), apparent=500, roll=10)
    c = sweep("3. in-plane rotation (degrees), grid width 450 px", dict(roll=list(range(0, 360, 30)) + [45, 135, 225, 315]), apparent=450, pitch=10)
    print("\n==== SUMMARY (all", N_SEEDS, "noisy trials correct) ====")
    print(f"smallest cell size that still reads correctly : about {a[1]:.0f} px (grid width {a[0]} px)")
    print(f"largest tilt tolerated                        : {b[0]} degrees")


if __name__ == "__main__":
    main()
