"""Drawing helpers (debug overlays). The real AR projection with H^-1 comes in T5."""
import cv2 as cv
import numpy as np

GREEN, RED, YELLOW, WHITE, BLACK = (0, 200, 0), (0, 0, 220), (0, 220, 220), (255, 255, 255), (0, 0, 0)
PALETTE = [(255, 120, 0), (0, 200, 0), (0, 0, 255), (255, 0, 200), (0, 200, 255), (200, 200, 0), (120, 0, 255), (0, 120, 255)]


def text(img, s, org, color=WHITE, scale=0.6, thick=1):
    """Readable text on any background: a black outline made of the SAME text shifted by 1 px (same thickness, so the
    letter spacing is identical to the coloured text), then the coloured text."""
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0)):
        cv.putText(img, s, (x + dx, y + dy), cv.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick, cv.LINE_AA)
    cv.putText(img, s, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv.LINE_AA)


def draw_detection(img, fr, debug=False):
    """Quad + corner labels (+ cell centres in debug mode) or the 'No Grid' message."""
    if fr.status == "NO_GRID":
        text(img, "No Grid", (10, 60), RED, 0.9, 2)
        if debug:
            text(img, fr.reason, (10, 90), YELLOW, 0.5)
        return img
    g = fr.grid
    cv.polylines(img, [g.corners_full.astype(np.int32).reshape(-1, 1, 2)], True, GREEN, 2, cv.LINE_AA)
    if debug:
        for name, p in zip(("TL", "TR", "BR", "BL"), g.corners_full):
            text(img, name, (int(p[0]) + 5, int(p[1]) + 15), YELLOW, 0.5)
        cm = fr.oriented.cellmap if fr.oriented is not None else fr.cellmap
        for p in cm.centers_cam.reshape(-1, 2):
            cv.circle(img, (int(p[0]), int(p[1])), 2, YELLOW, -1)
    return img


def draw_found_words_debug(img, oriented):
    """Debug only: straight lines between first and last letter centres in camera coordinates."""
    cm = oriented.cellmap
    for i, (w, r) in enumerate(oriented.words.items()):
        if r.match is None:
            continue
        a, b = r.match.cells[0], r.match.cells[-1]
        col = PALETTE[i % len(PALETTE)]
        cv.line(img, tuple(int(v) for v in cm.centers_cam[a]), tuple(int(v) for v in cm.centers_cam[b]), col, 4 if r.status == "found" else 2, cv.LINE_AA)
    return img


def draw_words_panel(img, oriented, words):
    y = 90
    for i, w in enumerate(words):
        r = oriented.words.get(w) if oriented else None
        if r is None:
            col, tag = WHITE, ""
        elif r.status == "found":
            col, tag = PALETTE[i % len(PALETTE)], ""
        elif r.status == "uncertain":
            col, tag = YELLOW, " (?)"
        else:
            col, tag = RED, " x"
        text(img, w + tag, (10, y), col, 0.55)
        y += 22
    return img


def low_conf_cells(oriented, thr):
    """[(conf, row, col)] of cells whose best candidate is below thr (or unreadable), worst first."""
    rd = oriented.reading
    out = []
    for r in range(len(rd.letters)):
        for c in range(len(rd.letters[0])):
            cand = rd.candidates[r][c]
            conf = cand[0][1] if cand else -1.0
            if conf < thr:
                out.append((conf, r, c))
    return sorted(out)


def render_reading(oriented, thr):
    """The straightened grid (already rotated to the chosen orientation) with the read letter on every cell;
    low-confidence cells are boxed in red and show their 3 candidates."""
    img = cv.cvtColor(oriented.gray, cv.COLOR_GRAY2BGR)
    lay = oriented.layout
    rd = oriented.reading
    bad = {(r, c) for _, r, c in low_conf_cells(oriented, thr)}
    for r in range(lay.rows):
        for c in range(lay.cols):
            x0, x1 = int(lay.xs[c] - lay.pitch_x / 2), int(lay.xs[c] + lay.pitch_x / 2)
            y0, y1 = int(lay.ys[r] - lay.pitch_y / 2), int(lay.ys[r] + lay.pitch_y / 2)
            if (r, c) in bad:
                cv.rectangle(img, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), RED, 2)
                cand = rd.candidates[r][c]
                label = " ".join(f"{l}{int(v * 100)}" for l, v in cand) if cand else "?"
                cv.putText(img, label, (x0 + 3, y1 - 5), cv.FONT_HERSHEY_SIMPLEX, 0.38, RED, 1, cv.LINE_AA)
            cv.putText(img, rd.letters[r][c], (x0 + 3, y0 + 14), cv.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1, cv.LINE_AA)
    return img


def draw_low_conf_markers(img, oriented, thr):
    """Debug: red circles on the low-confidence cells in the camera view."""
    cm = oriented.cellmap
    for _, r, c in low_conf_cells(oriented, thr):
        p = cm.centers_cam[r, c]
        cv.circle(img, (int(p[0]), int(p[1])), 14, RED, 2, cv.LINE_AA)
    return img
