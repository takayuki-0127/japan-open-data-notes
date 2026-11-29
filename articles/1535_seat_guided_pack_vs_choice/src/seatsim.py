"""企画62 共通の場：架空のホール（20列×30席、各列 左8・中14・右8）での指定席の売り出し"""
import numpy as np

ROWS, COLS = 20, 30
SECTIONS = [(0, 8), (8, 22), (22, 30)]          # 各列の区画（席の位置 0始まり、終わりは含まない）
SIZES = np.array([1, 2, 3, 4])
SHARE = np.array([0.25, 0.45, 0.10, 0.20])
SEATS = ROWS * COLS
DEMAND_RATIO = 1.1                                # 来る人数の合計の平均＝席の数×1.1


def seat_score(w=0.3):
    r = np.arange(1, ROWS + 1)[:, None]
    j = np.arange(1, COLS + 1)[None, :]
    return -r - w * np.abs(j - 15.5)


def blocks(k, w=0.3):
    """大きさ k の並び（同じ列・同じ区画で隣り合う k 席）の一覧と、良い順の並べ方（左を先・右を先）"""
    sc = seat_score(w)
    rr, ss, val = [], [], []
    for r in range(ROWS):
        for a, b in SECTIONS:
            for s in range(a, b - k + 1):
                rr.append(r); ss.append(s); val.append(round(float(sc[r, s:s + k].mean()), 9))
    rr, ss, val = np.array(rr), np.array(ss), np.array(val)
    ordL = np.lexsort((ss, rr, -val))
    ordR = np.lexsort((-ss, rr, -val))
    return rr, ss, ordL, ordR, val


def make_groups(rng, P, share=SHARE, demand=DEMAND_RATIO, sizes=SIZES):
    mean_size = float((sizes * share).sum())
    n = rng.poisson(SEATS * demand / mean_size, P)
    nmax = int(n.max())
    k = rng.choice(sizes, size=(P, nmax), p=share)
    k[np.arange(nmax)[None, :] >= n[:, None]] = 0     # 0 = 来ない
    coin = rng.random((P, nmax)) < 0.5                # 同じ良さの並びが左右にあるとき、どちらを先に見るか
    return k, coin


def run_lengths(empty):
    """区画ごとの空きのつながりの長さ（P, 列, 区画の席）を数える。返り値：長さごとの数 (P, 31)"""
    P = empty.shape[0]
    cnt = np.zeros((P, COLS + 1), dtype=np.int32)
    for a, b in SECTIONS:
        cur = np.zeros((P, ROWS), dtype=np.int32)
        for j in range(a, b + 1):
            if j < b:
                e = empty[:, :, j]
            else:
                e = np.zeros((P, ROWS), dtype=bool)
            ended = (~e) & (cur > 0)
            if ended.any():
                pi, ri = np.nonzero(ended)
                np.add.at(cnt, (pi, cur[pi, ri]), 1)
            cur = np.where(e, cur + 1, 0)
    return cnt


def simulate_choice(k, coin, w=0.3, rule="best", rng=None, snap=None, snap_fn=None, sigma=0.0):
    """客が好きな並びを選ぶ（rule="best"：並びの点の平均がいちばん高い並び、
    "noisy"：組ごと・並びごとに、点に標準偏差 sigma（列の数で表す）の振れを足していちばん高い並び、
    "random"：座れる並びからでたらめに）。
    snap：残りの席の数の線のリスト。売れて残りが線以下になった最初の時点で snap_fn(empty の部分, 線) を呼ぶ"""
    P, T = k.shape
    empty = np.ones((P, ROWS, COLS), dtype=bool)
    sold = np.zeros(P, dtype=np.int32)
    turned = np.zeros((P, 5), dtype=np.int32)         # 大きさごとの座れずに帰った組
    frag = np.zeros((P, 5), dtype=np.int32)           # そのうち、空いた席の数は足りていたのに並びがなかった組
    came = np.zeros((P, 5), dtype=np.int32)
    B = {kk: blocks(kk, w) for kk in (1, 2, 3, 4)}
    snap = sorted(snap or [], reverse=True)
    done = {s: np.zeros(P, dtype=bool) for s in snap}
    for t in range(T):
        kt = k[:, t]
        for kk in (1, 2, 3, 4):
            idx = np.nonzero(kt == kk)[0]
            if idx.size == 0:
                continue
            came[idx, kk] += 1
            rr, ss, ordL, ordR, val = B[kk]
            e = empty[idx].astype(np.int16)
            cs = np.concatenate([np.zeros((idx.size, ROWS, 1), np.int16), np.cumsum(e, axis=2, dtype=np.int16)], axis=2)
            feas = (cs[:, rr, ss + kk] - cs[:, rr, ss]) == kk
            ok = feas.any(axis=1)
            if rule == "best":
                cl = coin[idx, t]
                pick = np.empty(idx.size, dtype=np.int64)
                if (~cl).any():
                    f = feas[~cl][:, ordL]
                    pick[~cl] = ordL[np.argmax(f, axis=1)]
                if cl.any():
                    f = feas[cl][:, ordR]
                    pick[cl] = ordR[np.argmax(f, axis=1)]
            elif rule == "noisy":
                u = val[None, :] + sigma * rng.standard_normal(feas.shape, dtype=np.float32)
                pick = np.argmax(np.where(feas, u, -np.inf), axis=1)
            else:
                u = rng.random(feas.shape)
                pick = np.argmax(np.where(feas, u, -1.0), axis=1)
            turned[idx[~ok], kk] += 1
            frag[idx[~ok], kk] += (SEATS - sold[idx[~ok]]) >= kk
            g = idx[ok]; pk = pick[ok]
            for d in range(kk):
                empty[g, rr[pk], ss[pk] + d] = False
            sold[g] += kk
        for s in snap:
            hit = (~done[s]) & (SEATS - sold <= s)
            if hit.any():
                snap_fn(np.nonzero(hit)[0], empty[hit], s, sold[hit], t)
                done[s] |= hit
    return empty, sold, turned, frag, came, done


def simulate_pack(k):
    """案内して詰める決まり：前の列の左の区画から順に、組を区画の端（左）から詰めて座らせる"""
    P, T = k.shape
    caps = np.array([b - a for _ in range(ROWS) for a, b in SECTIONS])
    fill = np.zeros((P, caps.size), dtype=np.int32)
    sold = np.zeros(P, dtype=np.int32)
    turned = np.zeros((P, 5), dtype=np.int32)
    frag = np.zeros((P, 5), dtype=np.int32)
    came = np.zeros((P, 5), dtype=np.int32)
    for t in range(T):
        kt = k[:, t]
        act = np.nonzero(kt > 0)[0]
        if act.size == 0:
            continue
        kk = kt[act]
        came[act, kk] += 1
        fits = (caps[None, :] - fill[act]) >= kk[:, None]
        ok = fits.any(axis=1)
        first = np.argmax(fits, axis=1)
        turned[act[~ok], kk[~ok]] += 1
        frag[act[~ok], kk[~ok]] += (SEATS - sold[act[~ok]]) >= kk[~ok]
        g = act[ok]
        fill[g, first[ok]] += kk[ok]
        sold[g] += kk[ok]
    empty = np.ones((P, ROWS, COLS), dtype=bool)
    sec = 0
    for r in range(ROWS):
        for a, b in SECTIONS:
            for j in range(a, b):
                empty[:, r, j] = fill[:, sec] <= (j - a)
            sec += 1
    return empty, sold, turned, frag, came
