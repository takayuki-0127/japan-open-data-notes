"""近い式：9割以上そろう列の割合などを、列を1つも作らずに見込む（数えた値との照らし合わせ用）

そろい具合を exp(−進み具合の散らばり÷2) とみなす。散らばりは、12個の進み具合のぶれの二乗の平均。
60秒ちょうどなら、全部に同じだけ足される分（平均）を除いて出す。
前後のいちばんよい所を選べるときは、時刻をずらして消せる分（ゆれる回数に比例する分）も除く。
散らばりの分布は、平均と分散を合わせた「二乗の和の分布」で置きかえる。"""
import math
import numpy as np


def spread(cycles, counts, free_time):
    """進み具合のぶれ cycles（周、振り子ごとの標準偏差）から、散らばりの平均と、二乗の和の分布の自由度"""
    s = np.asarray(cycles, float); n = len(s); keep = np.eye(n) - 1 / n
    if free_time:
        f = np.asarray(counts, float); f = f - f.mean(); keep = keep - np.outer(f, f) / (f @ f)
    m = keep @ np.diag((2 * np.pi * s) ** 2) @ keep
    mean = np.trace(m) / n; var = 2 * np.trace(m @ m) / n ** 2
    return mean, 2 * mean ** 2 / var


def density(x, df):
    return np.exp((df / 2 - 1) * np.log(x) - x / 2 - math.lgamma(df / 2) - df / 2 * math.log(2))


def near_over_pct(cycles, counts, line=.9, free_time=True):
    """そろい具合が line 以上になる割合（%）の見込み"""
    mean, df = spread(cycles, counts, free_time); cut = -2 * math.log(line) / mean * df
    u = (np.arange(200000) + .5) / 200000
    return min(100., 100 * float((density(cut * u ** 4, df) * cut * 4 * u ** 3).mean()))


def near_worse_pct(a, b, counts):
    """ぶれ a の列の方が、ぶれ b の列よりそろわない割合（%）の見込み"""
    (ma, da), (mb, db) = spread(a, counts, True), spread(b, counts, True)
    x = np.arange(1, 240001) * .0005; below = np.cumsum(density(x, db)) * .0005
    return min(100., 100 * float((density(x, da) * np.interp(x * ma / da * db / mb, x, below)).sum() * .0005))
