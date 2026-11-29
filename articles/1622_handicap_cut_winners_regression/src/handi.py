"""企画69の共通の場：架空の大会の参加者50人（番号1〜50だけ）。
本当の腕：1回の点の平均を100〜180点（整数の一様の乱数）、1回ごとの点のばらつき（標準偏差）を
10〜30点（0.1点に丸めた一様の乱数）で、人ごとに別々に置く。1回の点は、平均・標準偏差の左右対称の
山なりの分布を整数に丸めたもの（0点未満は0点）。基本のハンデは、記録の平均の点の差を点の低い人に足す。
同点は半分の勝ちと数える。
"""
import math
import numpy as np

N = 50
KMAX = 400          # 1回の点の範囲 0〜400
NFFT = 1024


def make_players(rng, n=N, mu_lo=100, mu_hi=180, sd_lo=10.0, sd_hi=30.0):
    mu = rng.integers(mu_lo, mu_hi + 1, n).astype(float)
    sd = np.round(rng.uniform(sd_lo, sd_hi, n), 1)
    return mu, sd


def scores(rng, mu, sd, size):
    """1回の点（整数）。戻り値 (人, 回)"""
    x = rng.normal(mu[:, None], sd[:, None], (len(mu), size))
    return np.maximum(np.round(x), 0.0)


_erf = np.frompyfunc(math.erf, 1, 1)


def phi(z):
    return 0.5 * (1.0 + np.array(_erf(np.asarray(z, dtype=float) / math.sqrt(2.0)), dtype=float))


def pmfs(mu, sd):
    """1回の点の分布（0〜KMAX の整数）。戻り値 (人, KMAX+1)"""
    k = np.arange(KMAX + 1)
    up = phi((k[None, :] + 0.5 - mu[:, None]) / sd[:, None])
    lo = phi((k[None, :] - 0.5 - mu[:, None]) / sd[:, None])
    p = up - lo
    p[:, 0] = up[:, 0]
    return p / p.sum(axis=1, keepdims=True)


def diff_sf(pa, pb):
    """D＝Xa−Xb の「D ≥ k」の確率の表。pa, pb は (組, KMAX+1)。
    戻り値 (組, 2KMAX+2)：添え字 j が「D ≥ j−KMAX」、最後は0"""
    fa = np.fft.rfft(pa, NFFT, axis=1)
    fb = np.fft.rfft(pb[:, ::-1], NFFT, axis=1)
    dp = np.fft.irfft(fa * fb, NFFT, axis=1)[:, : 2 * KMAX + 1]
    dp = np.maximum(dp, 0.0)
    dp /= dp.sum(axis=1, keepdims=True)
    sf = np.cumsum(dp[:, ::-1], axis=1)[:, ::-1]
    return np.concatenate([sf, np.zeros((len(sf), 1))], axis=1)


def win_a(sf, rows, t):
    """a が勝つ割合：P(Xa−Xb > t)＋0.5×P(Xa−Xb＝t)。
    t＝（a の見積もり）−（b の見積もり）。sf は diff_sf の表、rows は表の行、t は rows と同じ形"""
    t = np.asarray(t, dtype=float)
    rows = np.broadcast_to(rows, t.shape)
    tr = np.round(t)
    is_int = np.abs(t - tr) < 1e-9
    fl = np.where(is_int, tr, np.floor(t))
    j_gt = np.clip(fl + 1 + KMAX, 0, 2 * KMAX + 1).astype(int)
    j_eq = np.clip(fl + KMAX, 0, 2 * KMAX + 1).astype(int)
    p_gt = sf[rows, j_gt]
    p_eq = np.where(is_int, sf[rows, j_eq] - p_gt, 0.0)
    return p_gt + 0.5 * p_eq


def all_pairs(n=N):
    ia, ib = np.triu_indices(n, 1)
    return ia, ib
