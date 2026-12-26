"""Step 20: temporal stability - letters are decided by voting over several frames."""
import numpy as np
from .letters import LETTERS, GridReading

L_IDX = {c: i for i, c in enumerate(LETTERS)}


class CellVotes:
    def __init__(self, rows, cols, cfg):
        self.rows, self.cols, self.cfg = rows, cols, cfg
        self.top1 = np.zeros((rows, cols, 26), np.float32)    # how many times a letter was the best candidate
        self.soft = np.zeros((rows, cols, 26), np.float32)    # sum of confidences while in the top-3
        self.n = np.zeros((rows, cols), np.int32)
        self.adopted = [[None] * cols for _ in range(rows)]

    def add(self, r, c, top3):
        if not top3:
            return
        for i, (letter, conf) in enumerate(top3):
            k = L_IDX[letter]
            self.soft[r, c, k] += max(conf, 0.0)
            if i == 0:
                self.top1[r, c, k] += 1
        self.n[r, c] += 1
        if self.n[r, c] > self.cfg.vote_cap:                  # forget old evidence slowly (lighting may have changed)
            self.top1[r, c] *= 0.5
            self.soft[r, c] *= 0.5
            self.n[r, c] = int(self.n[r, c] * 0.5)

    def add_reading(self, reading):
        for r in range(self.rows):
            for c in range(self.cols):
                self.add(r, c, reading.candidates[r][c])

    def update_adopted(self):
        """Adopt the leading letter; an already adopted letter is only replaced if another one leads by switch_margin votes.
        Returns True if any adopted letter changed (=> the word search must be redone)."""
        changed = False
        for r in range(self.rows):
            for c in range(self.cols):
                if self.n[r, c] == 0:
                    continue
                key = self.top1[r, c] * 1000.0 + self.soft[r, c]          # votes first, confidence as tie-break
                best = int(np.argmax(key))
                cur = self.adopted[r][c]
                if cur is None:
                    self.adopted[r][c] = LETTERS[best]
                    changed = True
                elif LETTERS[best] != cur and self.top1[r, c, best] >= self.top1[r, c, L_IDX[cur]] + self.cfg.switch_margin:
                    self.adopted[r][c] = LETTERS[best]
                    changed = True
        return changed

    def min_votes(self):
        return int(self.n.min())

    def progress(self):
        return float(np.minimum(self.n, self.cfg.votes_needed).sum()) / (self.cfg.votes_needed * self.rows * self.cols)

    def reading(self):
        """GridReading built from the adopted letters; candidates/confidences come from the accumulated votes."""
        letters, cands = [], []
        conf = np.zeros((self.rows, self.cols), np.float32)
        bad = 0
        for r in range(self.rows):
            lrow, crow = [], []
            for c in range(self.cols):
                a = self.adopted[r][c]
                if a is None:
                    lrow.append("?"); crow.append([]); bad += 1
                    continue
                n = max(int(self.n[r, c]), 1)
                score = self.soft[r, c] / n
                order = [k for k in np.argsort(-score) if LETTERS[k] != a][:2]
                lst = [(a, float(score[L_IDX[a]]))] + [(LETTERS[k], float(score[k])) for k in order]
                lrow.append(a); crow.append(lst); conf[r, c] = lst[0][1]
            letters.append(lrow); cands.append(crow)
        valid = conf[conf > 0]
        return GridReading(letters, cands, conf, float(valid.mean()) if valid.size else 0.0, bad)
