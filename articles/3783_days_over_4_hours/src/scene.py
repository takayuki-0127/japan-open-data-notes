"""3783 主な計算と確かめで共通に使う数え方：平均がそろった場所を集め、線以上の日数の分位点を出す"""
import csv
from common import *

SRC = "出典：作成者が置いた架空の庭（記事3783。庭の乱数の種 3777）"
LINE, MID, HALF, EVERY = 4.0, 7.0, 0.25, 5       # 数える線（時間）、集める平均（時間）と幅、何日おきに数えるか
LINES = (3.0, 4.0, 5.0, 6.0)
SUNKEYS = ("step", "grid", "pot", "lat", "low")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def day_list(every=EVERY):
    return np.arange(1 + every // 2, 366, every)


def collect(every=EVERY, seed=FIELD_SEED, runs=RUNS, lines=LINES, curves=False, **m):
    """庭ごとに日を順に数え、場所ごとの（数えた日の平均、線以上の日数、いちばん短い日の時間）を返す。
    日数は、線以上の日の割合×365（5日おきなら、数えた日数の5倍）。curves なら日ごとの時間も返す"""
    days = day_list(every); s = {k: m.pop(k) for k in list(m) if k in SUNKEYS}; yard = field_yards(seed, runs, **m)
    mean, low, cv, cnt = [], [], [], {L: [] for L in lines}
    for r in range(runs):
        h = np.concatenate([sun_hours(yard[[r]], days[i:i + 73], **s)[0] for i in range(0, len(days), 73)]).reshape(len(days), -1)      # メモリを抑えるため73日ずつ
        mean.append(h.mean(0)); low.append(h.min(0))
        for L in lines: cnt[L].append((h >= L - 1e-9).mean(0) * 365)
        if curves: cv.append(h.astype(np.float32))
    return {"days": days, "mean": np.array(mean), "low": np.array(low), "count": {L: np.array(v) for L, v in cnt.items()}, "hours": np.array(cv) if curves else None}


def points(c, line=LINE, mid=MID, half=HALF, idx=None):
    """平均が mid の前後 half に入る場所の、日数の10・50・90%点と、50%点−10%点"""
    v, w = c["count"][line], np.abs(c["mean"] - mid) <= half + 1e-9
    a = v[w] if idx is None else np.concatenate([v[r][w[r]] for r in idx])
    q = [float(q_inv(a, p)) for p in (.1, .5, .9)]
    return {"p10": q[0], "p50": q[1], "p90": q[2], "diff": q[1] - q[0], "places": len(a)}


def redraw(c, k=400, **m):
    """庭を k 回引き直した、10%点・50%点・差の2.5〜97.5%点"""
    g = np.random.default_rng([0, 9]); n = len(c["mean"]); v = []
    for _ in range(k):
        q = points(c, idx=g.integers(0, n, n), **m); v.append((q["p10"], q["p50"], q["diff"]))
    lo, hi = np.quantile(v, .025, axis=0), np.quantile(v, .975, axis=0)
    return {n_: [float(a), float(b)] for n_, a, b in zip(("p10", "p50", "diff"), lo, hi)}
