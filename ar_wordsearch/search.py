"""Steps 16-17: 8-direction word search (exact + tolerant)."""
from dataclasses import dataclass, field
from .grid_layout import DIR_NAMES


@dataclass
class WordMatch:
    word: str
    start: tuple
    direction: int                  # index into DIRECTIONS
    cells: list                     # [(r,c), ...] in word order
    tolerant: bool = False
    substitutions: list = field(default_factory=list)   # [(r, c, read_letter, used_letter)]
    score: float = 0.0

    @property
    def direction_name(self):
        return DIR_NAMES[self.direction]


@dataclass
class WordResult:
    word: str
    status: str                     # "found" | "uncertain" | "not_found"
    match: WordMatch = None
    count: int = 0                  # number of distinct exact occurrences


def _walk(start, d, length, neighbors):
    cells, cur = [start], start
    for _ in range(length - 1):
        cur = neighbors[cur][d]
        if cur is None:
            return None
        cells.append(cur)
    return cells


def find_word_exact(letters, word, neighbors):
    """All distinct exact occurrences (palindromes / reversed duplicates of the same cells are merged)."""
    rows, cols = len(letters), len(letters[0])
    found, seen = [], set()
    for r in range(rows):
        for c in range(cols):
            if letters[r][c] != word[0]:
                continue
            for d in range(8):
                cells = _walk((r, c), d, len(word), neighbors)
                if cells is None or any(letters[a][b] != ch for (a, b), ch in zip(cells, word)):
                    continue
                key = frozenset(cells)
                if key in seen:
                    continue
                seen.add(key)
                found.append(WordMatch(word, (r, c), d, cells, False, [], float(len(word))))
    return found


def find_word_tolerant(reading, word, neighbors, cfg):
    """Allow the 2nd/3rd candidate on low-confidence cells, at most min(max_subs, len//3) substitutions."""
    max_subs = min(cfg.max_subs, len(word) // 3)
    if max_subs <= 0:
        return None
    rows, cols = len(reading.letters), len(reading.letters[0])
    best, best_key = None, None
    for r in range(rows):
        for c in range(cols):
            for d in range(8):
                cells = _walk((r, c), d, len(word), neighbors)
                if cells is None:
                    continue
                subs, score, ok = [], 0.0, True
                for (a, b), ch in zip(cells, word):
                    cands = reading.candidates[a][b]
                    if not cands:
                        ok = False; break
                    if cands[0][0] == ch:
                        score += cands[0][1]
                        continue
                    conf = dict(cands).get(ch)
                    if conf is None or cands[0][1] >= cfg.low_conf_thresh or len(subs) >= max_subs:
                        ok = False; break
                    subs.append((a, b, cands[0][0], ch)); score += conf
                if ok and subs:
                    key = (len(subs), -score)
                    if best_key is None or key < best_key:
                        best_key = key
                        best = WordMatch(word, (r, c), d, cells, True, subs, score)
    return best


def search_words(reading, neighbors, words, cfg):
    """Step 16 then 17 for every word. Returns {word: WordResult}."""
    out = {}
    for w in words:
        if len(w) < cfg.min_word_len:
            out[w] = WordResult(w, "not_found")
            continue
        ex = find_word_exact(reading.letters, w, neighbors)
        if ex:
            out[w] = WordResult(w, "found", ex[0], len(ex))
            continue
        tol = find_word_tolerant(reading, w, neighbors, cfg)
        out[w] = WordResult(w, "uncertain", tol, 0) if tol else WordResult(w, "not_found")
    return out
