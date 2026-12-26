"""Step 14: confusion matrix of the letter reader (and effect of the auxiliary features).

    python tools/step14_confusion.py [--per-letter 40] [--ttf /path/font.ttf] [--out results]

Letters are rendered with TTF fonts that are NOT the Hershey fonts used for the templates, then degraded
(rotation +-6deg, blur, noise, contrast) and read by the same extraction + LetterReader used for real cells.
"""
import argparse, sys
from pathlib import Path
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.config import Config
from ar_wordsearch.letters import LETTERS, LetterReader, build_templates, extract_letter

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None

TTFS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/verdana.ttf"]


def render(ch, font, rng):
    S = 64
    img = Image.new("L", (S, S), 255)
    ImageDraw.Draw(img).text((S / 2, S / 2), ch, font=font, fill=0, anchor="mm")
    a = np.array(img)
    M = cv.getRotationMatrix2D((S / 2, S / 2), rng.uniform(-6, 6), 1.0)
    a = cv.warpAffine(a, M, (S, S), borderValue=255)
    a = cv.GaussianBlur(a, (0, 0), rng.uniform(0.3, 1.1)).astype(np.float32)
    lo, hi = rng.uniform(0, 50), rng.uniform(190, 255)
    a = lo + a / 255.0 * (hi - lo) + rng.normal(0, rng.uniform(1, 8), a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def run(reader, cfg, fonts, n, use_aux, seed=0, errors=None):
    rng = np.random.default_rng(seed)
    cm = np.zeros((26, 26), int)
    for i, ch in enumerate(LETTERS):
        for _ in range(n):
            fi = int(rng.integers(len(fonts)))
            p = extract_letter(render(ch, fonts[fi], rng), cfg)
            top = reader.read_patch(p, use_aux=use_aux) if p is not None else None
            if top is not None:
                cm[i, LETTERS.index(top[0][0])] += 1
                if errors is not None and top[0][0] != ch:
                    errors.append(dict(true=ch, pred=top[0][0], top3=top, patch=p, font=fi))
    return cm


def analyse_errors(errors, reader, out, k=5):
    """Pick k errors (different true->pred pairs first), print their evidence and save a picture.
    Evidence for the written analysis: top-3 scores, margin to the true letter, holes / aspect observed vs expected."""
    seen, pick = set(), []
    for e in sorted(errors, key=lambda e: -(e["top3"][0][1] - e["top3"][1][1])):      # most "confident" mistakes first
        if (e["true"], e["pred"]) not in seen:
            seen.add((e["true"], e["pred"])); pick.append(e)
        if len(pick) == k:
            break
    for e in errors:                                   # not enough different pairs -> fill with other errors
        if len(pick) >= k:
            break
        if all(e is not q for q in pick):
            pick.append(e)
    tiles = []
    print(f"\n--- {len(pick)} error cases to analyse ---")
    for n, e in enumerate(pick, 1):
        full = reader.full_scores(e["patch"], use_aux=False)
        ts = reader.ts
        t, pdl = e["true"], e["pred"]
        print(f"#{n} true={t} read={pdl} font#{e['font']} top3={[(l, round(c, 2)) for l, c in e['top3']]} "
              f"score(true, no aux)={full[t]:.2f}  holes obs={e['patch'].holes} exp(true)={ts.holes[t]} exp(read)={ts.holes[pdl]}  "
              f"aspect obs={e['patch'].aspect:.2f} exp(true)={ts.aspect[t]:.2f} exp(read)={ts.aspect[pdl]:.2f}")
        tile = cv.resize(e["patch"].img, (96, 96), interpolation=cv.INTER_NEAREST)
        tile = cv.cvtColor(tile, cv.COLOR_GRAY2BGR)
        cv.putText(tile, f"{t}->{pdl}", (4, 14), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv.LINE_AA)
        tiles.append(tile)
    if tiles:
        cv.imwrite(str(out / "step14_errors.png"), np.hstack(tiles))
        print(f"picture of the extracted patches: {out / 'step14_errors.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-letter", type=int, default=40)
    ap.add_argument("--ttf", nargs="*", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--keep-aspect", action="store_true", help="pad instead of stretching the letter to 28x28")
    a = ap.parse_args()
    if Image is None:
        sys.exit("Pillow is needed for this dev tool: pip install pillow")
    paths = [p for p in (a.ttf or TTFS) if Path(p).exists()]
    if not paths:
        sys.exit("No TTF font found; pass --ttf path/to/font.ttf")
    fonts = [ImageFont.truetype(p, 44) for p in paths]
    cfg = Config()
    if a.keep_aspect:
        cfg.keep_aspect = True
    reader = LetterReader(build_templates(cfg), cfg)
    out = Path(a.out); out.mkdir(exist_ok=True)
    for use_aux in (False, True):
        errors = [] if use_aux else None
        cm = run(reader, cfg, fonts, a.per_letter, use_aux, errors=errors)
        acc = np.trace(cm) / cm.sum()
        print(f"\n=== auxiliary features {'ON ' if use_aux else 'OFF'}: character accuracy = {acc:.3f}  ({len(paths)} fonts, {cm.sum()} samples)")
        off = [(cm[i, j], LETTERS[i], LETTERS[j]) for i in range(26) for j in range(26) if i != j and cm[i, j]]
        off.sort(reverse=True)
        print("most confused (count, true -> predicted):", ", ".join(f"{c}x {t}->{p}" for c, t, p in off[:10]) or "none")
        np.savetxt(out / f"confusion_aux_{'on' if use_aux else 'off'}.csv", cm, fmt="%d", delimiter=",",
                   header=",".join(LETTERS), comments="")
        if use_aux:
            analyse_errors(errors, reader, out)
    print(f"\nCSV files written to {out}/ (rows = true letter, columns = predicted letter)")


if __name__ == "__main__":
    main()
