"""T4/T5 evaluation on synthetic videos with exact ground truth (no camera needed).

    python tools/evaluate_t4_t5.py [scenario ...] [--save-video DIR]

For every scenario it reports: states visited, frames to reach TRACK, words found vs truth, how many full
detections / letter reads were needed (a good tracker needs few), reprojection error of the drawn pose at the
4 grid corners (px), time per frame, and for hand scenarios how much of the overlay would fall on the hand
with and without the occlusion mask.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_scenarios import SCENARIOS, Sheet, WORDS, replace
from ar_wordsearch.config import Config

# the synthetic sheets are drawn with OpenCV Hershey fonts: read them with Hershey templates (+ aux features)
SYN_CFG = Config(template_source="hershey", use_aux_features=True)
from ar_wordsearch.solver import ARSolver, TRACK, _align_quad
from ar_wordsearch.tracker import proj


def endpoint_errors(sol, sheet, H):
    """Distance (camera px) between the two ends of every drawn word line and the true centres of the first/last
    letter. Only valid when the solver's orientation is the sheet's (letters identical to the printed grid)."""
    from ar_wordsearch.grid_layout import DIRECTIONS
    from ar_wordsearch.synthetic import project_points
    out = []
    for w, ((r0, c0), d) in sheet.placed.items():
        res = sol.results.get(w)
        if res is None or res.match is None:
            continue
        dr, dc = DIRECTIONS[d]
        r1, c1 = r0 + dr * (len(w) - 1), c0 + dc * (len(w) - 1)
        c = lambda r, k: (60 + (k + 0.5) * 56, 60 + (r + 0.5) * 56)
        truth = project_points(H, [c(r0, c0), c(r1, c1)])
        m = res.match
        got = proj(sol.H_disp, [(sol.layout.xs[k], sol.layout.ys[r]) for r, k in (m.cells[0], m.cells[-1])])
        out.append(min(np.linalg.norm(got - truth, axis=1).max(), np.linalg.norm(got[::-1] - truth, axis=1).max()))
    return out


def run(name, gen, sheet, words, cfg=None, save=None, expected=None):
    sol = ARSolver(words, cfg or SYN_CFG)
    states, tms, errs, leak_on, leak_off, hand_frames = [], [], [], [], [], 0
    false_occ, no_hand_frames, missed_hand = 0, 0, 0
    ends, same_orientation = [], None
    first_track, vw = None, None
    for i, (frame, tr) in enumerate(gen):
        t0 = time.perf_counter()
        sol.step(frame)
        out = sol.render(frame, fps=0, keep_cov=True)
        tms.append((time.perf_counter() - t0, sol.state))
        states.append(sol.state)
        if sol.state == TRACK and tr["hand"] is None and tr["quad"] is not None:
            no_hand_frames += 1
            false_occ += sol.occ_frac > 0
        if sol.state == TRACK and tr["hand"] is not None and sol.occ_frac == 0:
            missed_hand += 1
        if sol.state == TRACK and first_track is None:
            first_track = i
        if sol.state == TRACK and tr["quad"] is not None and sol.H_disp is not None:
            pred = proj(sol.H_disp, sol.quad_grid)
            _, _, e = _align_quad(tr["quad"].astype(np.float32), pred)
            errs.append(e)
            if same_orientation is None and sol.reading is not None:
                same_orientation = bool((np.array(sol.reading.letters) == np.array(sheet.grid)).all()) if np.array(sol.reading.letters).shape == np.array(sheet.grid).shape else False
            if same_orientation and tr.get("H") is not None:
                ends += endpoint_errors(sol, sheet, tr["H"])
            if tr["hand"] is not None and sol.overlay.last_cov is not None:
                hm = tr["hand"] > 0
                cov = sol.overlay.last_cov > 25
                tot = max(int(cov.sum()), 1)
                leak_on.append(float((cov & hm).sum()) / tot)
                # same frame without the occlusion mask
                tmp = frame.copy()
                sol.overlay.draw(tmp, sol.H_disp, sol.results, sol.layout, sol.canvas, None, keep_cov=True)
                c2 = sol.overlay.last_cov > 25
                leak_off.append(float((c2 & hm).sum()) / max(int(c2.sum()), 1))
                hand_frames += 1
        if save:
            if vw is None:
                vw = cv.VideoWriter(str(Path(save) / f"{name}.avi"), cv.VideoWriter_fourcc(*"MJPG"), 15, (out.shape[1], out.shape[0]))
            vw.write(out)
    if vw:
        vw.release()
    seq = [s for k, s in enumerate(states) if k == 0 or s != states[k - 1]]
    got = {w for w, r in sol.results.items() if r.status in ("found", "uncertain")}
    exp = set(expected if expected is not None else sheet.placed)
    by_state = {}
    for t, s in tms:
        by_state.setdefault(s, []).append(t)
    print(f"\n=== {name}  ({len(states)} frames)")
    print("  states      :", " > ".join(seq[:14]) + (" ..." if len(seq) > 14 else ""), f"  | frames in TRACK: {states.count(TRACK)}")
    print(f"  first TRACK : frame {first_track}")
    print(f"  words       : found {len(got & exp)}/{len(exp)}   wrong: {sorted(got - exp)}   missing: {sorted(exp - got)}")
    st = sol.stats
    print(f"  effort      : full detections {st['full_detections']}, cells read {st['cells_read']}, orientation runs {st['orientation_runs']}, "
          f"searches {st['researches']}, lost {st['lost']}, recovered {st['recovered']}, replaced {st['replaced']}")
    if errs:
        print(f"  corner error: mean {np.mean(errs):.2f} px   p95 {np.percentile(errs, 95):.2f} px   max {np.max(errs):.2f} px   ({len(errs)} frames)")
    if ends:
        print(f"  AR line ends: error vs the true first/last letter centre: mean {np.mean(ends):.2f} px   p95 {np.percentile(ends, 95):.2f} px   max {np.max(ends):.2f} px")
    track_t = [t for t, s in tms if s == TRACK]
    if track_t:
        print(f"  TRACK frame : mean {1000 * np.mean(track_t):.1f} ms ({1 / np.mean(track_t):.0f} FPS)   p95 {1000 * np.percentile(track_t, 95):.1f} ms   max {1000 * np.max(track_t):.1f} ms")
    for s in ("SEARCH", "LOCK", "READ"):
        if s in by_state:
            print(f"  {s:<6} frame: mean {1000 * np.mean(by_state[s]):.1f} ms   max {1000 * np.max(by_state[s]):.1f} ms")
    if no_hand_frames:
        print(f"  hand detector: false alarms on {false_occ}/{no_hand_frames} hand-free TRACK frames; hand present but not detected on {missed_hand} frames")
    if leak_on:
        print(f"  hand        : {hand_frames} frames; overlay pixels on the hand: {100 * np.mean(leak_on):.2f}% with mask vs {100 * np.mean(leak_off):.1f}% without")
    return sol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="*")
    ap.add_argument("--save-video", default=None)
    a = ap.parse_args()
    names = a.scenarios or list(SCENARIOS) + ["replace"]
    if a.save_video:
        Path(a.save_video).mkdir(exist_ok=True)
    sheet = Sheet(seed=1)
    words = WORDS[:6] + ["ZEBRA"]
    for n in names:
        if n == "replace":
            other = Sheet(seed=2, words=WORDS[2:8])
            run("replace (sheet A, empty desk, sheet B)", replace(sheet, other), other, WORDS[:8] + ["ZEBRA"], save=a.save_video,
                expected=other.placed)
        else:
            run(n, SCENARIOS[n](sheet), sheet, words, save=a.save_video)


if __name__ == "__main__":
    main()
