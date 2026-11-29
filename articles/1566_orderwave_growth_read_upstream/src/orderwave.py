"""企画64（注文の波）の共通の場の注文の決まりを1日ずつ進める
店10軒→卸1社→メーカー1社。どの段も毎日1回、直近 W 日の受けた量の平均を「1日の見込み」とし、
「見込み×（届くまでの日数＋1日）＋安全分（見込みの1日分）」から在庫の位置（手元の在庫＋頼んだがまだ届いていない分）を引いた数を頼む（負なら0）。
足りない分はあとで届けるので、在庫の位置は「前の位置＋頼んだ数−出た数」で動き、届く日によらない
"""
import numpy as np


def sales(rng, runs, mu, sd=5.0, n_stores=10):
    """店の売れた数。mu は日ごとの1軒の平均（長さ days）。正規で0未満は0、日ごとに関係なし"""
    mu = np.asarray(mu, dtype=float)
    z = rng.normal(0.0, 1.0, (runs, len(mu), n_stores))
    return np.maximum(mu[None, :, None] + sd * z, 0.0)


def run_chain(D, n_upper=2, lead=2, W=7, safety=1, clip=True):
    """D: (runs, days, stores) の売れた数。返り値：店ごとの注文 so (runs, days, stores) と、
    上の段の注文 uo (n_upper, runs, days)。uo[0] は卸がメーカーに頼んだ数（＝メーカーが受けた注文）"""
    runs, days, ns = D.shape
    mult = lead + 1 + safety
    mu0 = D[:, :W].mean(1)                      # 始まりの見込み（最初の W 日の平均の売れ方。温まる期間で消える）
    hist = np.repeat(mu0[:, None, :], W, 1)
    P = mu0 * mult
    so = np.zeros_like(D)
    up_hist = [np.repeat(mu0.sum(1)[:, None], W, 1) for _ in range(n_upper)]
    up_P = [mu0.sum(1) * mult for _ in range(n_upper)]
    uo = np.zeros((n_upper, runs, days))
    for t in range(days):
        d = D[:, t]
        hist[:, t % W] = d
        F = hist.mean(1)
        P = P - d
        q = F * mult - P
        if clip:
            q = np.maximum(q, 0.0)
        P = P + q
        so[:, t] = q
        inc = q.sum(1)
        for k in range(n_upper):
            up_hist[k][:, t % W] = inc
            Fk = up_hist[k].mean(1)
            up_P[k] = up_P[k] - inc
            qk = Fk * mult - up_P[k]
            if clip:
                qk = np.maximum(qk, 0.0)
            up_P[k] = up_P[k] + qk
            uo[k, :, t] = qk
            inc = qk
    return so, uo
