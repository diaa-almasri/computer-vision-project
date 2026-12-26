"""Steps 11-14: cell extraction, A-Z templates, template-matching reader, auxiliary features."""
from dataclasses import dataclass, field
import string
from pathlib import Path
import cv2 as cv
import numpy as np

LETTERS = list(string.ascii_uppercase)


@dataclass
class LetterPatch:
    img: np.ndarray      # patch_size x patch_size uint8, letter = bright on black
    aspect: float        # bounding-box width / height (before resizing)
    holes: int           # number of holes (A,B,D,O,P,Q,R have them)


# ---------------------------------------------------------------- step 11
def _binarize_cell(roi, cfg):
    """Letter = 255. 'otsu' (global, per cell) or 'adaptive' (local mean, robust to shading inside the cell)."""
    if cfg.cell_threshold == "adaptive":
        block = max(15, (min(roi.shape[:2]) // 2) | 1)
        return cv.adaptiveThreshold(roi, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block, cfg.cell_adaptive_C)
    return cv.threshold(roi, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]


def _count_holes(comp_mask):
    """Holes of a letter = background connected components that do not touch the border of its bounding box."""
    m = cv.copyMakeBorder(comp_mask, 1, 1, 1, 1, cv.BORDER_CONSTANT, value=0)
    n, lab, st, _ = cv.connectedComponentsWithStats((m == 0).astype(np.uint8), connectivity=4)
    H, W = m.shape
    min_area = max(4.0, 0.01 * comp_mask.size)
    holes = 0
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if x > 0 and y > 0 and x + w < W and y + h < H and area >= min_area:
            holes += 1
    return holes


def extract_letter(cell_gray, cfg):
    """Crop inset -> threshold -> open/close -> Connected Components -> best component -> crop -> 32x32. None if no letter."""
    h, w = cell_gray.shape[:2]
    ins = int(round(cfg.cell_inset * min(h, w)))
    roi = cell_gray[ins:h - ins, ins:w - ins] if h > 2 * ins + 4 and w > 2 * ins + 4 else cell_gray
    if roi.size == 0:
        return None
    roi = cv.GaussianBlur(roi, (3, 3), 0)
    b = _binarize_cell(roi, cfg)
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    b = cv.morphologyEx(b, cv.MORPH_OPEN, k)        # remove specks
    b = cv.morphologyEx(b, cv.MORPH_CLOSE, k)       # close tiny gaps in strokes
    n, labels, stats, _ = cv.connectedComponentsWithStats(b, connectivity=8)
    H, W = b.shape
    min_area = cfg.min_letter_area_ratio * H * W
    cands = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        touches = x <= 0 or y <= 0 or x + bw >= W or y + bh >= H
        cands.append((touches, -int(area), i))
    if not cands:
        return None
    cands.sort()                                    # prefer components not touching the crop border, then the largest
    i = cands[0][2]
    x, y, bw, bh = (int(v) for v in stats[i][:4])
    comp = ((labels[y:y + bh, x:x + bw] == i) * 255).astype(np.uint8)   # this component only; holes stay empty
    holes = _count_holes(comp)
    P, box = cfg.patch_size, cfg.patch_box
    if cfg.keep_aspect:                              # fit inside the box, padding the short side
        s = box / max(bw, bh)
        nw, nh = max(1, int(round(bw * s))), max(1, int(round(bh * s)))
    else:                                            # stretch to the full box (font-width invariant)
        nw = nh = box
    res = cv.resize(comp, (nw, nh), interpolation=cv.INTER_AREA)
    patch = np.zeros((P, P), np.uint8)
    oy, ox = (P - nh) // 2, (P - nw) // 2
    patch[oy:oy + nh, ox:ox + nw] = res
    return LetterPatch(patch, bw / float(bh), holes)


# ---------------------------------------------------------------- step 12
_FONTS = {"SIMPLEX": cv.FONT_HERSHEY_SIMPLEX, "DUPLEX": cv.FONT_HERSHEY_DUPLEX,
          "TRIPLEX": cv.FONT_HERSHEY_TRIPLEX, "COMPLEX": cv.FONT_HERSHEY_COMPLEX}


@dataclass
class TemplateSet:
    templates: dict = field(default_factory=dict)   # letter -> list[np.ndarray 32x32]
    holes: dict = field(default_factory=dict)       # letter -> expected number of holes
    aspect: dict = field(default_factory=dict)      # letter -> median bbox aspect


TTF_FILE = Path(__file__).with_name("templates_ttf.npz")


def _hershey_samples(cfg):
    """Render A-Z with cv.putText (several fonts, thicknesses and horizontal widths); yields (letter, patch, holes, aspect)."""
    S = 160
    for ch in LETTERS:
        for fname in cfg.template_fonts:
            font = _FONTS[fname]
            for th in cfg.template_thicknesses:
                canvas = np.full((S, S), 255, np.uint8)
                (tw, thh), base = cv.getTextSize(ch, font, 3.0, th)
                cv.putText(canvas, ch, ((S - tw) // 2, (S + thh) // 2), font, 3.0, 0, th, cv.LINE_AA)
                for ws in cfg.template_width_scales:
                    c2 = canvas if ws == 1.0 else cv.resize(canvas, (int(round(S * ws)), S), interpolation=cv.INTER_AREA)
                    p = extract_letter(c2, cfg)
                    if p is not None:
                        yield ch, p.img, p.holes, p.aspect


def _ttf_samples():
    """Templates rendered once from TrueType fonts by tools/make_ttf_templates.py (stored in templates_ttf.npz)."""
    d = np.load(TTF_FILE)
    for ch, img, h, a in zip(d["letter"], d["img"], d["holes"], d["aspect"]):
        yield str(ch), img, int(h), float(a)


def build_templates(cfg):
    """A-Z templates. cfg.template_source: 'ttf' (TrueType fonts, from the .npz), 'hershey' (cv.putText) or 'both'.
    Every template went through the SAME extraction as real cells (extract_letter)."""
    src = cfg.template_source
    if src in ("ttf", "both") and not TTF_FILE.exists():
        print("templates_ttf.npz not found (run tools/make_ttf_templates.py): using Hershey templates")
        src = "hershey"
    samples = []
    if src in ("ttf", "both"):
        samples += list(_ttf_samples())
    if src in ("hershey", "both"):
        samples += list(_hershey_samples(cfg))
    ts = TemplateSet()
    for ch in LETTERS:
        mine = [x for x in samples if x[0] == ch]
        ts.templates[ch] = [x[1] for x in mine]
        ts.holes[ch] = int(np.bincount([x[2] for x in mine]).argmax())
        ts.aspect[ch] = float(np.median([x[3] for x in mine]))
    return ts


# ---------------------------------------------------------------- step 13 (+14 features)
def _ncc(img, tmpl):
    """cv.matchTemplate with TM_CCOEFF_NORMED; best value over the sliding positions (NaN-safe)."""
    v = float(cv.matchTemplate(img, tmpl, cv.TM_CCOEFF_NORMED).max())
    return v if v > -1.0 else -1.0          # also maps NaN (flat image) to -1


class LetterReader:
    """Template matching against A-Z templates.

    Two stages for speed: (1) one mid-weight template per letter for all 26 letters,
    (2) all templates (fonts x thicknesses) only for the best `refine_top` letters.
    """

    def __init__(self, templates, cfg):
        self.ts, self.cfg = templates, cfg
        P, box = cfg.patch_size, cfg.patch_box
        o = (P - box) // 2
        # the inner 28x28 part of each template slides over the 32x32 patch (+-2 px shift tolerance)
        self.inner = {ch: [t[o:o + box, o:o + box].copy() for t in lst] for ch, lst in templates.templates.items()}
        self.coarse = {}
        for ch, lst in self.inner.items():
            order = np.argsort([int(t.sum()) for t in lst])      # median ink mass = "typical" stroke weight
            self.coarse[ch] = lst[order[len(lst) // 2]]

    def _aux_penalty(self, patch, ch):
        """Step 14 auxiliary features: number of holes and width/height ratio."""
        cfg, pen = self.cfg, 0.0
        if patch.holes != self.ts.holes[ch]:
            pen += cfg.hole_penalty
        ratio = max(patch.aspect, 1e-3) / max(self.ts.aspect[ch], 1e-3)
        if max(ratio, 1.0 / ratio) > cfg.aspect_tolerance:
            pen += cfg.aspect_penalty
        return pen

    def coarse_scores(self, patch, use_aux=None):
        use_aux = self.cfg.use_aux_features if use_aux is None else use_aux
        return {ch: _ncc(patch.img, self.coarse[ch]) - (self._aux_penalty(patch, ch) if use_aux else 0.0)
                for ch in LETTERS}

    def full_scores(self, patch, use_aux=None, letters=None):
        """Best confidence over ALL templates of each letter (minus aux penalties)."""
        use_aux = self.cfg.use_aux_features if use_aux is None else use_aux
        out = {}
        for ch in (letters or LETTERS):
            best = max(_ncc(patch.img, t) for t in self.inner[ch])
            out[ch] = best - (self._aux_penalty(patch, ch) if use_aux else 0.0)
        return out

    def read_patch(self, patch, use_aux=None, k=3, two_stage=True, refine_top=None):
        """Top-k candidates [(letter, confidence), ...], best first."""
        if two_stage:
            cs = self.coarse_scores(patch, use_aux)
            top = sorted(cs, key=cs.get, reverse=True)[:(self.cfg.refine_top if refine_top is None else refine_top)]
            sc = self.full_scores(patch, use_aux, top)
        else:
            sc = self.full_scores(patch, use_aux)
        return sorted(sc.items(), key=lambda t: -t[1])[:k]


@dataclass
class GridReading:
    letters: list          # rows x cols of 'A'..'Z' or '?'
    candidates: list       # rows x cols of [(letter, conf) x3] (empty list if unreadable)
    conf: np.ndarray       # rows x cols top-1 confidence (0 if unreadable)
    mean_conf: float
    unreadable: int


def cell_image(warped_gray, layout, r, c):
    """Cut one cell out of the warped image. The warp is square but the sheet may not be (e.g. 10x13 cells),
    so the crop is rescaled vertically by pitch_x/pitch_y to make the cell square again (assumes square cells)."""
    H, W = warped_gray.shape[:2]
    x0 = int(round(layout.xs[c] - layout.pitch_x / 2)); x1 = int(round(layout.xs[c] + layout.pitch_x / 2))
    y0 = int(round(layout.ys[r] - layout.pitch_y / 2)); y1 = int(round(layout.ys[r] + layout.pitch_y / 2))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 <= 8 or y1 - y0 <= 8:
        return None
    img = warped_gray[y0:y1, x0:x1]
    ratio = layout.pitch_x / layout.pitch_y
    if abs(ratio - 1.0) > 0.05:
        img = cv.resize(img, (img.shape[1], max(9, int(round(img.shape[0] * ratio)))), interpolation=cv.INTER_LINEAR)
    return img


def read_grid(warped_gray, layout, reader, cfg):
    """Read every cell: extraction (step 11) + template matching (step 13)."""
    letters, cands = [], []
    conf = np.zeros((layout.rows, layout.cols), np.float32)
    bad = 0
    for r in range(layout.rows):
        lrow, crow = [], []
        for c in range(layout.cols):
            img = cell_image(warped_gray, layout, r, c)
            patch = extract_letter(img, cfg) if img is not None else None
            if patch is None:
                lrow.append("?"); crow.append([]); bad += 1
                continue
            top = reader.read_patch(patch)
            lrow.append(top[0][0]); crow.append(top); conf[r, c] = top[0][1]
        letters.append(lrow); cands.append(crow)
    valid = conf[conf > 0]
    return GridReading(letters, cands, conf, float(valid.mean()) if valid.size else 0.0, bad)


def sampled_confidence(warped_gray, layout, reader, cfg, max_cells=36):
    """Cheap orientation score: mean coarse top-1 confidence over ~max_cells evenly spread cells."""
    cells = [(r, c) for r in range(layout.rows) for c in range(layout.cols)]
    step = max(1, len(cells) // max_cells)
    vals = []
    for r, c in cells[::step]:
        img = cell_image(warped_gray, layout, r, c)
        patch = extract_letter(img, cfg) if img is not None else None
        vals.append(max(reader.coarse_scores(patch).values()) if patch is not None else 0.0)
    return float(np.mean(vals))
