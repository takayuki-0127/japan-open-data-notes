"""企画62 共通の場の座席の模型（架空のホール・指定席）。
席の良さの点は、整数にそろえるため20倍して持つ：点×20 = −20×列の番号 − 3×|2×席の位置−31|（席の位置は左から1〜30）。
組は、同じ列・同じ区画で人数分が隣り合って空いている並びのうち、点の合計（＝平均×人数）がいちばん高い並びを選ぶ。
同じ点の並びがあるときは、前の列・左の区画・左の並びを先に取る。座れる並びがなければ帰る。
"""
import numpy as np
from numba import njit

SEATS = 30
SECTIONS = (8, 14, 8)
SIZES = np.array([1, 2, 3, 4])
PROBS = np.array([0.25, 0.45, 0.10, 0.20])


def seat_score(n_rows):
    pos = np.arange(1, SEATS + 1)
    rows = np.arange(1, n_rows + 1)
    return (-20 * rows[:, None] - 3 * np.abs(2 * pos[None, :] - 31)).astype(np.int64)


def section_arrays(widths=SECTIONS):
    st = np.cumsum([0] + list(widths[:-1])).astype(np.int64)
    return st, np.array(widths, dtype=np.int64)


def make_groups(rng, R, persons_mean, probs=PROBS, sizes=SIZES):
    """公演 R 回分の組。組の数はでたらめに来るときの振れ方（平均＝人数の平均÷組の平均の人数）、来る順はでたらめ"""
    probs = np.asarray(probs, float)
    lam = persons_mean / float((sizes * probs).sum())
    n = rng.poisson(lam, R)
    offs = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    g = rng.choice(sizes, size=offs[-1], p=probs).astype(np.int64)
    return g, offs


def make_days(rng, total, days=30, first=0.2):
    """売り出しの日（1〜30）。初日に2割、残りの8割が2〜30日に同じ割合"""
    u = rng.uniform(size=total)
    d = np.where(u < first, 1, 2 + rng.integers(0, days - 1, size=total))
    return d.astype(np.int64)


@njit(cache=False)
def _maxrun(occ, r, s0, w):
    best = 0; cur = 0
    for j in range(s0, s0 + w):
        if occ[r, j] == 0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


@njit(cache=False)
def run_one(g, a, b, score, st, wd, occ, release_at, release_mask, ub, out_r, out_j):
    """1公演。occ は 0 空き・1 売れた・2 押さえ（release_at 番目の組の前に release_mask の席を空きに戻す）。
    返り値：売れた席（組に）、帰った組の数（人数別4つ）、来た組の数（人数別4つ）、
    戻す前に帰った組のうち、押さえた席（戻す分）が空いていれば座れた組の数。out_r・out_j に組ごとの列・左端の席（帰った組は−1）"""
    n_rows = occ.shape[0]; ns = st.shape[0]
    mr = np.zeros((n_rows, ns), dtype=np.int64)
    for r in range(n_rows):
        for s in range(ns):
            mr[r, s] = _maxrun(occ, r, st[s], wd[s])
    sold = 0
    balk = np.zeros(4, dtype=np.int64); came = np.zeros(4, dtype=np.int64)
    could = 0
    for i in range(a, b):
        if i - a == release_at:
            for r in range(n_rows):
                for j in range(SEATS):
                    if release_mask[r, j]:
                        occ[r, j] = 0
                for s in range(ns):
                    mr[r, s] = _maxrun(occ, r, st[s], wd[s])
        k = g[i]
        came[k - 1] += 1
        best = -(1 << 60); br = -1; bj = -1; bs = -1
        for r in range(n_rows):
            if -20 * (r + 1) * k + ub[k] <= best:
                break
            for s in range(ns):
                if mr[r, s] < k:
                    continue
                s0 = st[s]; w = wd[s]
                for j in range(s0, s0 + w - k + 1):
                    ok = True
                    tot = 0
                    for t in range(j, j + k):
                        if occ[r, t] != 0:
                            ok = False
                            break
                        tot += score[r, t]
                    if ok and tot > best:
                        best = tot; br = r; bj = j; bs = s
        out_r[i - a] = br; out_j[i - a] = bj
        if br < 0:
            balk[k - 1] += 1
            if i - a < release_at:
                found = False
                for r in range(n_rows):
                    for s in range(ns):
                        s0 = st[s]; w = wd[s]
                        for j in range(s0, s0 + w - k + 1):
                            ok = True; anyrel = False
                            for t in range(j, j + k):
                                if not (occ[r, t] == 0 or (occ[r, t] == 2 and release_mask[r, t])):
                                    ok = False
                                    break
                                if release_mask[r, t]:
                                    anyrel = True
                            if ok and anyrel:
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    could += 1
            continue
        for t in range(bj, bj + k):
            occ[br, t] = 1
        sold += k
        mr[br, bs] = _maxrun(occ, br, st[bs], wd[bs])
    return sold, balk, came, could


def upper_bounds(maxk=6):
    """人数 k の並びで、列の分を除いた点の合計のいちばん高い値（打ち切りに使う。列1の点＋20k）"""
    sc = seat_score(1)[0] + 20
    ub = np.full(maxk + 1, -(1 << 40), dtype=np.int64)
    for k in range(1, maxk + 1):
        ub[k] = max(sc[j:j + k].sum() for j in range(SEATS - k + 1))
    return ub


@njit(cache=False)
def _run_many(g, offs, score, st, wd, init_occ, release_at, release_mask, ub, rel_count_mask):
    R = offs.shape[0] - 1
    n_rows = init_occ.shape[0]
    sold = np.zeros(R, dtype=np.int64)
    balk = np.zeros((R, 4), dtype=np.int64); came = np.zeros((R, 4), dtype=np.int64)
    rel_unsold = np.zeros(R, dtype=np.int64)
    row_unsold = np.zeros((R, n_rows), dtype=np.int64)
    iso = np.zeros(R, dtype=np.int64); couldv = np.zeros(R, dtype=np.int64)
    out_r = np.full(g.shape[0], -1, dtype=np.int64); out_j = np.full(g.shape[0], -1, dtype=np.int64)
    ns = st.shape[0]
    for q in range(R):
        occ = init_occ.copy()
        a = offs[q]; b = offs[q + 1]
        s, bk, cm, cd = run_one(g, a, b, score, st, wd, occ, release_at[q], release_mask, ub, out_r[a:b], out_j[a:b])
        couldv[q] = cd
        if release_at[q] >= offs[q + 1] - offs[q]:  # 戻す前に売り出しが終わった
            for r in range(n_rows):
                for j in range(SEATS):
                    if release_mask[r, j]:
                        occ[r, j] = 0
        sold[q] = s; balk[q] = bk; came[q] = cm
        c = 0
        for r in range(n_rows):
            u = 0
            for j in range(SEATS):
                if occ[r, j] == 0:
                    u += 1
                    if rel_count_mask[r, j]:
                        c += 1
            row_unsold[q, r] = u
        rel_unsold[q] = c
        # 1席だけ取り残された空き（区画の中で両どなりが埋まった席・区画の端の1席）
        for r in range(n_rows):
            for si in range(ns):
                s0 = st[si]; w = wd[si]
                for j in range(s0, s0 + w):
                    if occ[r, j] == 0 and (j == s0 or occ[r, j - 1] != 0) and (j == s0 + w - 1 or occ[r, j + 1] != 0):
                        iso[q] += 1
    return (sold, balk, came, rel_unsold, row_unsold, iso, couldv, out_r, out_j)


def simulate(n_rows, g, offs, init_occ=None, release_at=None, release_mask=None, widths=SECTIONS):
    R = len(offs) - 1
    score = seat_score(n_rows); st, wd = section_arrays(widths)
    if init_occ is None:
        init_occ = np.zeros((n_rows, SEATS), dtype=np.int64)
    if release_mask is None:
        release_mask = np.zeros((n_rows, SEATS), dtype=np.bool_)
    if release_at is None:
        release_at = np.full(R, 1 << 40, dtype=np.int64)
    ub = upper_bounds(int(g.max()) if len(g) else 4)
    k = ("sold", "balk", "came", "rel_unsold", "row_unsold", "iso", "could", "out_r", "out_j")
    return dict(zip(k, _run_many(g, offs, score, st, wd, init_occ.astype(np.int64), release_at.astype(np.int64),
                    release_mask.astype(np.bool_), ub, release_mask.astype(np.bool_))))
