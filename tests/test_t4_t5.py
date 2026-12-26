"""T4 (state machine, tracking, voting, occlusion) and T5 (AR overlay) on synthetic videos with exact truth."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from video_scenarios import SCENARIOS, Sheet, WORDS, replace, rotate, static, frame_of   # noqa: E402
from ar_wordsearch.config import Config                                                  # noqa: E402
from ar_wordsearch.overlay import OverlayRenderer, PoseSmoother                          # noqa: E402
from ar_wordsearch.search import WordMatch, WordResult                                   # noqa: E402
from ar_wordsearch.solver import ARSolver, LOCK, READ, SEARCH, TRACK, _align_quad        # noqa: E402
from ar_wordsearch.synthetic import project_points                                       # noqa: E402
from ar_wordsearch.tracker import proj                                                   # noqa: E402
from ar_wordsearch.voting import CellVotes                                               # noqa: E402

SHEET = Sheet(seed=1)
# the synthetic sheets are drawn with OpenCV Hershey fonts, so these tests read them with Hershey templates + aux features
SYN_CFG = Config(template_source="hershey", use_aux_features=True)
WL = WORDS[:6] + ["ZEBRA"]


def drive(gen, solver=None, words=WL, render=False):
    sol = solver or ARSolver(words, SYN_CFG)
    states, errs = [], []
    last = None
    for frame, tr in gen:
        sol.step(frame)
        if render:
            sol.render(frame, 20.0)
        states.append(sol.state)
        if sol.state == TRACK and tr["quad"] is not None and sol.H_disp is not None:
            errs.append(_align_quad(tr["quad"].astype(np.float32), proj(sol.H_disp, sol.quad_grid))[2])
        last = tr
    return sol, states, errs, last


def order(states):
    return [s for k, s in enumerate(states) if k == 0 or s != states[k - 1]]


def test_state_machine_static_sequence_and_words():
    sol, states, errs, _ = drive(static(SHEET, n=70))
    assert order(states) == [LOCK, READ, TRACK]                       # SEARCH -> LOCK -> READ -> TRACK, nothing else
    assert states.index(TRACK) < 45
    assert {w for w, r in sol.results.items() if r.status == "found"} == set(SHEET.placed)
    assert sol.results["ZEBRA"].status == "not_found"
    assert np.mean(errs) < 2.0                                         # reprojection error at the grid corners (px)


def test_does_not_read_while_the_sheet_moves():
    moving = ((f, t) for f, t in (frame_of(SHEET, SHEET.H(apparent=450, roll=2.0 * i, pitch=12), noise=2, seed=i) for i in range(60)))
    sol, states, _, _ = drive(moving)
    assert READ not in states and TRACK not in states
    assert sol.stats["cells_read"] == 0 and sol.stats["orientation_runs"] == 0


def test_tracks_a_full_turn_without_rereading():
    sol, states, errs, _ = drive(rotate(SHEET), render=True)
    assert states[-1] == TRACK and sol.stats["lost"] == 0
    assert sol.stats["orientation_runs"] == 1 and sol.stats["researches"] == 1     # letters were NOT read again
    assert {w for w, r in sol.results.items() if r.status == "found"} == set(SHEET.placed)
    assert np.mean(errs) < 2.5 and np.max(errs) < 6.0


def test_overlay_matches_the_truth_in_the_camera_frame():
    sol, states, _, last = drive(static(SHEET, n=70))
    assert (np.array(sol.reading.letters) == np.array(SHEET.grid)).all()
    assert sol.layout.rows == sol.layout.cols == 12
    from ar_wordsearch.grid_layout import DIRECTIONS
    sc = lambda r, c: (60 + (c + 0.5) * 56, 60 + (r + 0.5) * 56)
    worst = 0.0
    for w, ((r0, c0), d) in SHEET.placed.items():
        dr, dc = DIRECTIONS[d]
        r1, c1 = r0 + dr * (len(w) - 1), c0 + dc * (len(w) - 1)
        truth = project_points(last["H"], [sc(r0, c0), sc(r1, c1)])
        m = sol.results[w].match
        ends = [m.cells[0], m.cells[-1]]
        got = proj(sol.H_disp, [(sol.layout.xs[c], sol.layout.ys[r]) for r, c in ends])
        d_fwd = np.linalg.norm(got - truth, axis=1).max()
        d_bwd = np.linalg.norm(got[::-1] - truth, axis=1).max()        # palindromes may be found from the other end
        worst = max(worst, min(d_fwd, d_bwd))
    assert worst < 3.0


def test_hand_is_not_painted_over_and_no_false_alarms():
    sol = ARSolver(WL, SYN_CFG)
    leak, false_alarm, free = [], 0, 0
    for frame, tr in SCENARIOS["occlusion"](SHEET):
        sol.step(frame)
        out = sol.render(frame, 20.0, keep_cov=True)
        if sol.state != TRACK:
            continue
        if tr["hand"] is None:
            free += 1
            false_alarm += sol.occ_frac > 0
        elif sol.overlay.last_cov is not None:
            cov = sol.overlay.last_cov > 25
            leak.append(float((cov & (tr["hand"] > 0)).sum()) / max(int(cov.sum()), 1))
    assert free > 50 and false_alarm == 0
    assert leak and np.mean(leak) < 0.01                                # <1 % of the overlay lands on the hand
    assert {w for w, r in sol.results.items() if r.status == "found"} == set(SHEET.placed)   # letters unchanged by the hand


def test_lighting_change_is_not_a_hand():
    sol = ARSolver(WL, SYN_CFG)
    bad = 0
    for frame, tr in SCENARIOS["lighting"](SHEET):
        sol.step(frame)
        bad += sol.state == TRACK and sol.occ_frac > 0
    assert bad == 0 and sol.state == TRACK and sol.stats["lost"] == 0


def test_replaced_sheet_is_detected_and_read_again():
    other = Sheet(seed=2, words=WORDS[2:8])
    sol, states, _, _ = drive(replace(SHEET, other), words=WORDS[:8] + ["ZEBRA"])
    assert sol.stats["replaced"] == 1 and SEARCH in states[40:]
    assert states[-1] == TRACK
    assert {w for w, r in sol.results.items() if r.status == "found"} == set(other.placed)


def test_reset_returns_to_search_and_recovers():
    sol, _, _, _ = drive(static(SHEET, n=45))
    assert sol.state == TRACK
    sol.reset()
    assert sol.state == SEARCH and not sol.results
    sol, states, _, _ = drive(static(SHEET, n=70), solver=sol)
    assert states[-1] == TRACK and len(sol.results) == len(WL)


def test_voting_needs_several_frames_to_change_a_letter():
    v = CellVotes(1, 1, Config())
    for _ in range(3):
        v.add(0, 0, [("E", 0.9), ("F", 0.5), ("L", 0.4)])
    v.update_adopted()
    assert v.adopted[0][0] == "E"
    v.add(0, 0, [("F", 0.8), ("E", 0.7), ("L", 0.3)])                  # one bad frame
    v.update_adopted()
    assert v.adopted[0][0] == "E"
    for _ in range(4):
        v.add(0, 0, [("F", 0.8), ("E", 0.7), ("L", 0.3)])
    assert v.update_adopted() and v.adopted[0][0] == "F"               # only a clear majority switches it


def test_overlay_is_cached_until_results_change():
    cfg = Config()
    from ar_wordsearch.grid_layout import GridLayout
    lay = GridLayout(4, 4, np.arange(4) * 64 + 32.0, np.arange(4) * 64 + 32.0, 64.0, 64.0)
    m = WordMatch("AB", (0, 0), 2, [(0, 0), (0, 1), (0, 2)])
    res = {"AB": WordResult("AB", "found", m, 1)}
    ov = OverlayRenderer(cfg, ["AB"])
    a = ov.build(res, lay, (256, 256))
    assert ov.build(res, lay, (256, 256)) is a                         # not redrawn
    res2 = {"AB": WordResult("AB", "found", WordMatch("AB", (1, 0), 2, [(1, 0), (1, 1), (1, 2)]), 1)}
    assert ov.build(res2, lay, (256, 256)) is not a                    # results changed -> redrawn
    assert a[..., 3].max() > 0


def test_pose_smoothing_removes_jitter_but_not_fast_motion():
    cfg = Config()
    sm = PoseSmoother(cfg)
    H = np.eye(3)
    sm.update(H, (100, 100), 0.0)
    jit = np.array([[1, 0, 1.0], [0, 1, 0], [0, 0, 1]])
    out = sm.update(jit, (100, 100), 0.5)                              # 1 px jitter while still
    assert abs(proj(out, [(50, 50)])[0, 0] - 50) < 0.6                 # mostly suppressed
    move = np.array([[1, 0, 30.0], [0, 1, 0], [0, 0, 1]])
    out = sm.update(move, (100, 100), 30.0)                            # fast motion: no lag
    assert abs(proj(out, [(50, 50)])[0, 0] - 80) < 0.5
