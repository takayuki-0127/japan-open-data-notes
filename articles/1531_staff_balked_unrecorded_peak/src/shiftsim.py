"""共通：時間帯ごとの人数で、1列に並ぶ客をさばくシミュレーション（架空のデータ）

客は時間帯ごとに置いた1時間あたりの平均の人数で、でたらめな間隔で来る。
1人の客を受ける時間は、働く人に関係なく、全員同じ分布から引く。
並ぶ列は1つで、先に来た客から、いちばん早く手が空く人に受けてもらう。
時間帯の終わりに受けている客・並んでいる客は、その時間帯の人が受け終えてから抜ける。
"""
import numpy as np
from numba import njit

SLOT_MIN = 60.0


def make_days(rng, rates, n_days, svc_mean, svc_sd, slot_min=SLOT_MIN, burst=None):
    """rates: 時間帯ごとの1時間あたりの平均の客数。戻り値：到着（分）・受ける時間（分）・区切り（日×時間帯+1）"""
    H = len(rates)
    arr, svc, off = [], [], np.zeros((n_days, H + 1), dtype=np.int64)
    s2 = np.log(1 + (svc_sd / svc_mean) ** 2)
    mu = np.log(svc_mean) - s2 / 2
    pos = 0
    for d in range(n_days):
        for h in range(H):
            off[d, h] = pos
            n = rng.poisson(rates[h] * slot_min / 60.0)
            t = np.sort(rng.uniform(h * slot_min, (h + 1) * slot_min, n))
            arr.append(t)
            svc.append(rng.lognormal(mu, np.sqrt(s2), n))
            pos += n
        off[d, H] = pos
    return np.concatenate(arr), np.concatenate(svc), off


@njit(cache=False)
def _slot(arr, svc, off, h, c, free, slot_min, start):
    R, M = free.shape
    t0 = h * slot_min
    for r in range(R):
        f = np.sort(free[r])
        for k in range(M):
            free[r, k] = f[k]
        for k in range(c):
            if free[r, k] < t0:
                free[r, k] = t0
        for i in range(off[r, h], off[r, h + 1]):
            a = arr[i]
            kb = 0
            for k in range(1, c):
                if free[r, k] < free[r, kb]:
                    kb = k
            s = a if a > free[r, kb] else free[r, kb]
            start[i] = s
            free[r, kb] = s + svc[i]


@njit(cache=False)
def _day(arr, svc, off, staff, slot_min, M, balk_q, q0, u, start, left):
    R = off.shape[0]
    H = staff.shape[0]
    for r in range(R):
        free = np.zeros(M)
        for h in range(H):
            t0 = h * slot_min
            free = np.sort(free)
            c = staff[h]
            for k in range(c):
                if free[k] < t0:
                    free[k] = t0
            for i in range(off[r, h], off[r, h + 1]):
                a = arr[i]
                if balk_q > 0:
                    q = 0
                    j = i - 1
                    while j >= off[r, 0]:
                        if left[j] == 0:
                            if start[j] > a:
                                q += 1
                            else:
                                break
                        j -= 1
                    if q >= q0 and u[i] < (q - q0 + 1) / balk_q:
                        left[i] = 1
                        start[i] = -1.0
                        continue
                kb = 0
                for k in range(1, c):
                    if free[k] < free[kb]:
                        kb = k
                s = a if a > free[kb] else free[kb]
                start[i] = s
                free[kb] = s + svc[i]


def run_day(arr, svc, off, staff, M=40, balk_q=0.0, u=None, q0=3, slot_min=SLOT_MIN):
    """1日の人数の決まり staff（時間帯ごと）で全部の日を動かす。balk_q>0 なら、並んでいる人が q0 人以上のとき
    (並んでいる人数−q0+1)/balk_q の確率で並ばずに帰る。戻り値：待ち（分、帰った客は nan）・帰ったか"""
    start = np.zeros(len(arr)); left = np.zeros(len(arr), dtype=np.int64)
    if u is None:
        u = np.ones(len(arr))
    _day(arr, svc, off, np.asarray(staff, dtype=np.int64), slot_min, M, float(balk_q), int(q0), u, start, left)
    w = start - arr
    w[left == 1] = np.nan
    return w, left


def slot_of(off):
    """客ごとの時間帯の番号"""
    R, H1 = off.shape
    sl = np.zeros(off[-1, -1], dtype=np.int64)
    for r in range(R):
        for h in range(H1 - 1):
            sl[off[r, h]:off[r, h + 1]] = h
    return sl


def greedy(arr, svc, off, ok, M=40, slot_min=SLOT_MIN):
    """朝の時間帯から順に、目標 ok(待ちの配列) を満たすいちばん少ない人数を決める（前の時間帯から残った列も入れる）"""
    R, H1 = off.shape
    H = H1 - 1
    free = np.zeros((R, M)); start = np.zeros(len(arr))
    plan = []
    idx_by_h = [np.concatenate([np.arange(off[r, h], off[r, h + 1]) for r in range(R)]) for h in range(H)]
    for h in range(H):
        for c in range(1, M + 1):
            f = free.copy()
            _slot(arr, svc, off, h, c, f, slot_min, start)
            idx = idx_by_h[h]
            w = start[idx] - arr[idx]
            if ok(w):
                break
        plan.append(c); free = f
    return np.array(plan)
