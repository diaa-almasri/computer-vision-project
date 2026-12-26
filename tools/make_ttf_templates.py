"""Builds ar_wordsearch/templates_ttf.npz: A-Z templates rendered from TrueType fonts (needs Pillow, dev only).

    python tools/make_ttf_templates.py

The solver itself only loads the .npz (NumPy), so Pillow is not needed at run time.
Every template goes through the SAME extract_letter() used for real cells (Connected Components, 32x32 patch).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw, ImageFont
from ar_wordsearch.config import Config
from ar_wordsearch.letters import LETTERS, extract_letter

OUT = Path(__file__).resolve().parents[1] / "ar_wordsearch" / "templates_ttf.npz"
NAMES = ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSansMono-Bold.ttf",
         "LiberationSans-Bold.ttf", "LiberationSans-Regular.ttf", "arialbd.ttf", "arial.ttf"]
DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/liberation2",
        "C:/Windows/Fonts", "/System/Library/Fonts/Supplemental"]
try:
    import matplotlib
    DIRS.insert(0, str(Path(matplotlib.get_data_path()) / "fonts" / "ttf"))
except Exception:
    pass


def find_fonts():
    found = {}
    for n in NAMES:
        for d in DIRS:
            p = Path(d) / n
            if p.exists():
                found.setdefault(n.lower().replace("-bold", "bold").split(".")[0], p)
    return list(found.values())


def main():
    cfg = Config()
    fonts = find_fonts()
    print("fonts used:", [f.name for f in fonts])
    imgs, letters, holes, aspects = [], [], [], []
    for f in fonts:
        font = ImageFont.truetype(str(f), 120)
        for ch in LETTERS:
            canvas = Image.new("L", (240, 240), 255)
            ImageDraw.Draw(canvas).text((120, 120), ch, font=font, fill=0, anchor="mm")
            p = extract_letter(np.array(canvas), cfg)
            if p is None:
                continue
            imgs.append(p.img); letters.append(ch); holes.append(p.holes); aspects.append(p.aspect)
    np.savez_compressed(OUT, img=np.array(imgs), letter=np.array(letters), holes=np.array(holes),
                        aspect=np.array(aspects), fonts=np.array([f.name for f in fonts]))
    print("saved", OUT, len(imgs), "templates")


if __name__ == "__main__":
    main()
