"""共通の場（企画69）：架空の大会の参加者50人（番号1〜50だけ）。
本当の腕：1回の点の平均を100〜180点（整数）、1回ごとの点のばらつき（標準偏差）を10〜30点で、人ごとに別々に置く。
1回の点は、平均・標準偏差の左右対称の山なりの分布を整数に丸めたもの（0点未満は0点）。
記録：1人あたり過去20回。基本のハンデ：記録の平均の点の差を、点の低い人に足す。
"""
import math
import numpy as np

N = 50
MU_LO, MU_HI = 100, 180
SD_LO, SD_HI = 10.0, 30.0
RECORDS = 20
KMAX = 400  # 点の範囲 0〜400


def make_players(rng, n=N):
    mu = rng.integers(MU_LO, MU_HI + 1, n).astype(float)
    sd = np.round(rng.uniform(SD_LO, SD_HI, n), 1)
    return mu, sd


def scores(rng, mu, sd, size):
    """1回の点（整数）。mu, sd は (n,)、size は回数。戻り値 (n, size)"""
    x = rng.normal(mu[:, None], sd[:, None], (len(mu), size))
    return np.maximum(np.round(x), 0)


_phi = np.frompyfunc(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))), 1, 1)


def pmf(mu, sd, scale=1.0):
    """1回の点の分布（0〜KMAX の整数）。scale は会場で点が何倍に出るか（平均と標準偏差に掛ける）"""
    k = np.arange(KMAX + 1)
    m, s = mu * scale, sd * scale
    up = np.array(_phi((k + 0.5 - m) / s), dtype=float)
    lo = np.array(_phi((k - 0.5 - m) / s), dtype=float)
    p = up - lo
    p[0] = up[0]
    return p / p.sum()


def diff_pmf(pa, pb):
    """a−b の分布。添え字 i が差 i−KMAX"""
    return np.convolve(pa, pb[::-1])


def win_prob(dp, h, tie=0.5):
    """a に h 点を足したときの a の勝つ割合。同点は tie（0.5：半分、1：a の勝ち、0：a の負け）"""
    d = np.arange(-KMAX, KMAX + 1)
    s = d + h
    return float(dp[s > 1e-9].sum() + tie * dp[np.abs(s) <= 1e-9].sum())
