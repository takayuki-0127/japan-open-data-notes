"""架空のホール（企画62 の共通の場）の指定席の売り出しを、くり返しをまとめて動かす"""
import numpy as np

ROWS, SEATS = 20, 30
SIZES = np.array([1, 2, 3, 4])
PROBS = np.array([0.25, 0.45, 0.10, 0.20])
MEAN_GROUP = float((SIZES * PROBS).sum())            # 2.25人
BASE_PERSONS = 660.0                                  # 席の数600の1.1倍


def seat_scores(rows=ROWS, seats=SEATS):
    r = np.repeat(np.arange(1, rows + 1), seats)
    s = np.tile(np.arange(1, seats + 1), rows)
    return -r - 0.3 * np.abs(s - (seats + 1) / 2)


def windows(g, sections=(8, 14, 8), rows=ROWS):
    """g 人の並びの候補（始まりの席の番号）を、並びの点の平均の高い順に並べる（同点は前の列・左の席から）"""
    seats = sum(sections)
    sc = seat_scores(rows, seats)
    starts = []
    for r in range(rows):
        left = 0
        for w in sections:
            for a in range(left, left + w - g + 1):
                starts.append(r * seats + a)
            left += w
    starts = np.array(starts, dtype=np.int64)
    mean = np.array([sc[a:a + g].mean() for a in starts])
    order = np.lexsort((starts, -np.round(mean, 9)))
    return starts[order], mean[order]


class Hall:
    """R 回分のホールを同時に持つ。free[r, i]=1 なら空き。並びの候補ごとに、埋まっている席の数も持つ"""

    def __init__(self, R, sections=(8, 14, 8), rows=ROWS, maxg=4):
        self.R, self.sections, self.rows, self.maxg = R, tuple(sections), rows, maxg
        self.nseat = rows * sum(sections)
        self.free = np.ones((R, self.nseat), dtype=np.int8)
        self.score = seat_scores(rows, sum(sections))
        self.win, self.occ, self.s2w = {}, {}, {}
        for g in range(1, maxg + 1):
            starts, mean = windows(g, sections, rows)
            self.win[g] = (starts, mean)
            self.occ[g] = np.zeros((R, len(starts)), dtype=np.int8)
            lst = [[] for _ in range(self.nseat)]
            for j, a in enumerate(starts):
                for i in range(a, a + g):
                    lst[i].append(j)
            m = np.full((self.nseat, g), -1, dtype=np.int64)
            for i, l in enumerate(lst):
                m[i, :len(l)] = l
            self.s2w[g] = m

    def best(self, reps, g):
        """reps の各回で g 人の並びのいちばん良い所。返り値：座れるか・始まりの席・並びの点"""
        starts, mean = self.win[g]
        if len(reps) == 0 or len(starts) == 0:
            return np.zeros(len(reps), bool), np.zeros(len(reps), np.int64), np.zeros(len(reps))
        ok = self.occ[g][reps] == 0
        j = ok.argmax(axis=1)
        has = ok[np.arange(len(reps)), j]
        return has, starts[j], mean[j]

    def _mark(self, reps, idx, d):
        """idx（回ごとの席の番号の並び、-1 は無視）を埋める（d=1）か空ける（d=-1）"""
        for p in range(idx.shape[1]):
            v = idx[:, p] >= 0
            rr, ii = reps[v], idx[v, p]
            if len(rr) == 0:
                continue
            self.free[rr, ii] = 0 if d == 1 else 1
            for g in range(1, self.maxg + 1):
                w = self.s2w[g][ii]
                for q in range(w.shape[1]):
                    vv = w[:, q] >= 0
                    self.occ[g][rr[vv], w[vv, q]] += d

    def take(self, reps, start, g):
        if len(reps) == 0:
            return
        self._mark(reps, start[:, None] + np.arange(g)[None, :], 1)

    def give_back(self, reps, start, g):
        if len(reps) == 0:
            return
        self._mark(reps, start[:, None] + np.arange(g)[None, :], -1)

    def take_seats(self, reps, idx):
        self._mark(reps, idx, 1)

    def give_back_seats(self, reps, idx):
        self._mark(reps, idx, -1)


def draw_arrivals(rng, R, persons=BASE_PERSONS, probs=PROBS, sizes=SIZES):
    """1公演に来る組の数（平均のまわりででたらめに振れる数）と、来た順の組の人数"""
    lam = persons / float((sizes * probs).sum())
    n = rng.poisson(lam, size=R)
    nmax = int(n.max())
    g = rng.choice(sizes, size=(R, nmax), p=probs)
    active = np.arange(nmax)[None, :] < n[:, None]
    return n, np.where(active, g, 0)
