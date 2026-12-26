"""Step 0: reading words.txt."""
from pathlib import Path


def load_words(path):
    """Read words (one per line), upper-case them, drop blanks/comments/non A-Z, keep order, no duplicates."""
    words, seen = [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        w = "".join(ch for ch in line.upper() if "A" <= ch <= "Z")
        if w and w not in seen:
            seen.add(w)
            words.append(w)
    return words
