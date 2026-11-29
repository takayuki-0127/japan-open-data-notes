"""共通：架空のホールの指定席の売り出し（企画62 の共通の場）

ホール：20列×30席＝600席。各列は通路で左8席・中14席・右8席の3区画に分かれる。
1組は、同じ列の同じ区画で、人数分の席が隣り合って空いていなければ座らない。
席の良さの点＝−列の番号−0.3×その席の列の中央からの席の数。
組は、座れる並びのうち、並びの点の平均がいちばん高い並びを選ぶ（同点はでたらめに1つ）。
"""
import numpy as np
from numba import njit

ROWS, COLS = 20, 30
BLOCKS = np.array([[0, 8], [8, 22], [22, 30]], dtype=np.int64)
SIZES = np.array([1, 2, 3, 4], dtype=np.int64)
PROBS = np.array([0.25, 0.45, 0.10, 0.20])
MEAN_SIZE = float((SIZES * PROBS).sum())          # 2.25人
PEOPLE = 660.0                                    # 席の数の1.1倍
CENTER_W = 0.3


def dist_prefix():
    """列の中の席ごとの、中央からの席の数の累積（並びの点の平均を速く出すため）"""
    d = np.abs(np.arange(COLS) - (COLS - 1) / 2.0)
    return np.concatenate([[0.0], np.cumsum(d)])


DPRE = dist_prefix()


def make_groups(rng, n_rep, people=PEOPLE, sizes=SIZES, probs=PROBS):
    """公演ごとの組の人数の列（来る順はでたらめ）。戻り値：人数の連結・公演ごとの区切り"""
    lam = people / float((sizes * probs).sum())
    n = rng.poisson(lam, n_rep)
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    g = rng.choice(sizes, size=int(off[-1]), p=probs).astype(np.int64)
    return g, off


@njit(cache=False)
def run_score(r, c, k, dpre, cw):
    return -(r + 1.0) - cw * (dpre[c + k] - dpre[c]) / k


@njit(cache=False)
def best_run(occ, k, u, blocks, dpre, cw):
    """いちばん点の高い並び（同点は u で1つ選ぶ）。戻り値 r*COLS+開始の席、なければ −1"""
    R, C = occ.shape
    best = -1e18
    nt = 0
    for r in range(R):
        for b in range(blocks.shape[0]):
            lo, hi = blocks[b, 0], blocks[b, 1]
            run = 0
            for c in range(lo, hi):
                if occ[r, c] == 0:
                    run += 1
                else:
                    run = 0
                if run >= k:
                    s = run_score(r, c - k + 1, k, dpre, cw)
                    if s > best + 1e-9:
                        best = s
                        nt = 1
                    elif s > best - 1e-9:
                        nt += 1
    if nt == 0:
        return -1
    pick = int(u * nt)
    if pick >= nt:
        pick = nt - 1
    j = 0
    for r in range(R):
        for b in range(blocks.shape[0]):
            lo, hi = blocks[b, 0], blocks[b, 1]
            run = 0
            for c in range(lo, hi):
                if occ[r, c] == 0:
                    run += 1
                else:
                    run = 0
                if run >= k:
                    s = run_score(r, c - k + 1, k, dpre, cw)
                    if s > best - 1e-9:
                        if j == pick:
                            return r * C + c - k + 1
                        j += 1
    return -1


@njit(cache=False)
def place(occ, pos, k, val):
    C = occ.shape[1]
    r = pos // C
    c = pos % C
    for i in range(k):
        occ[r, c + i] = val


@njit(cache=False)
def empty_seats(occ):
    n = 0
    for r in range(occ.shape[0]):
        for c in range(occ.shape[1]):
            if occ[r, c] == 0:
                n += 1
    return n
