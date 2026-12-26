from types import SimpleNamespace
from ar_wordsearch.config import Config
from ar_wordsearch.grid_layout import build_neighbors
from ar_wordsearch.search import find_word_exact, find_word_tolerant, search_words

GRID = [list(r) for r in [
    "PYTHONXQ",
    "ZAEBCDFG",
    "LVLHIJKL",
    "MNEOPQRS",
    "TUVLWXYZ",
    "ABCDEFGH",
    "IJKLMNOP",
    "QRSTUVWX"]]
NB = build_neighbors(8, 8)


def fake_reading(grid, conf=0.95):
    cands = [[[(ch, conf), ("?", 0.1), ("?", 0.05)] for ch in row] for row in grid]
    return SimpleNamespace(letters=grid, candidates=cands)


def test_horizontal():
    m = find_word_exact(GRID, "PYTHON", NB)
    assert len(m) == 1 and m[0].start == (0, 0) and m[0].direction_name == "E"


def test_reverse():
    g = [row[:] for row in GRID]
    m = find_word_exact(g, "NOHTYP", NB)       # PYTHON read backwards
    assert m and m[0].start == (0, 5) and m[0].direction_name == "W"


def test_vertical_and_diagonal():
    assert find_word_exact(GRID, "PZLMTAIQ", NB)[0].direction_name == "S"          # column 0
    d = find_word_exact(GRID, "PAL", NB)                                           # P(0,0) A(1,1) L(2,2)
    assert d and d[0].direction_name == "SE"
    assert find_word_exact(GRID, "LEV", NB) is not None


def test_anti_diagonal_and_up():
    # G(1,7)... use cells (3,3)=O,(2,4)=I? just assert direction naming on a built word
    g = [list("ABCDEFGH") for _ in range(8)]
    g[5][1], g[4][2], g[3][3] = "X", "Y", "Z"
    m = find_word_exact(g, "XYZ", NB)
    assert m and m[0].direction_name == "NE"


def test_palindrome_counted_once():
    g = [list("ABCDEFGH") for _ in range(8)]
    for i, ch in enumerate("LEVEL"):
        g[2][i] = ch
    m = find_word_exact(g, "LEVEL", NB)
    assert len(m) == 1


def test_not_found():
    assert find_word_exact(GRID, "ZEBRA", NB) == []
    res = search_words(fake_reading(GRID), NB, ["ZEBRA"], Config())
    assert res["ZEBRA"].status == "not_found"


def test_crossing_words_both_found():
    g = [list("........") for _ in range(8)]
    for i, ch in enumerate("CAMERA"):
        g[0][i] = ch                   # horizontal, shares C with the vertical word
    for i, ch in enumerate("CODE"):
        g[i][0] = ch
    res = search_words(fake_reading(g), NB, ["CAMERA", "CODE"], Config())
    assert res["CAMERA"].status == "found" and res["CODE"].status == "found"


def test_tolerant_search_uses_second_candidate_on_low_confidence_cell():
    g = [list("ABCDEFGH") for _ in range(8)]
    for i, ch in enumerate("PYTHON"):
        g[3][i] = ch
    rd = fake_reading(g)
    rd.letters[3][2] = "I"                                    # T misread as I ...
    rd.candidates[3][2] = [("I", 0.55), ("T", 0.50), ("L", 0.2)]   # ... with low confidence, T is 2nd best
    assert find_word_exact(rd.letters, "PYTHON", NB) == []
    res = search_words(rd, NB, ["PYTHON"], Config())["PYTHON"]
    assert res.status == "uncertain" and res.match.tolerant
    assert res.match.substitutions == [(3, 2, "I", "T")]


def test_tolerant_search_refuses_confident_cells():
    g = [list("ABCDEFGH") for _ in range(8)]
    for i, ch in enumerate("PYTHON"):
        g[3][i] = ch
    rd = fake_reading(g)
    rd.letters[3][2] = "I"
    rd.candidates[3][2] = [("I", 0.95), ("T", 0.90), ("L", 0.2)]   # confident wrong read: no substitution allowed
    assert search_words(rd, NB, ["PYTHON"], Config())["PYTHON"].status == "not_found"
