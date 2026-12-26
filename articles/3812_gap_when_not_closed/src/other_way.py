"""要る曲げの確かめ：common.py の bend_need とは別の解き方（numpy だけ）

上限 d 度を先に決め、つなぎ目の曲げを d×sin(u) と書いて、必ず上限の中に収める。端の場所と向きのずれが0になる u を、
でたらめな始めの値から、ずれの二乗を減らす向きへ少しずつ動かして探す。
要る曲げより少し広い上限で閉じ、少し狭い上限ではどの始めの値からも閉じなければ、bend_need の値と合う。
"""
import numpy as np
from common import walk, CURVE_DEG, STRAIGHT

CLOSED = 1e-9                  # 残ったずれがこれより小さければ「閉じた」


def left_gap(seq, limit_deg, starts, rng, turns=400, deg=CURVE_DEG, straight=STRAIGHT):
    """並べ方ごとに、どのつなぎ目も limit_deg 度（並べ方ごとに違ってよい）までで曲げたときの、残ったずれ。
    始めの値を starts 通りためし、いちばん小さいものを返す（1通りでも閉じた並べ方は、そこで終える）"""
    seq = np.atleast_2d(seq); n, m = seq.shape
    p, h = walk(seq, deg, straight); b = np.radians(deg)
    who = np.repeat(np.arange(n), starts)
    step = (p[:, 1:] - p[:, :-1])[who]
    off = (h[:, -1] * b - 2 * np.pi * np.round(h[:, -1] * b / (2 * np.pi)))[who]
    d = np.radians(np.broadcast_to(np.asarray(limit_deg, float), n))[who][:, None]

    def miss(u):
        f = d * np.sin(u); c = np.cumsum(f, axis=1)
        gx = np.cos(c) * step[:, :, 0] - np.sin(c) * step[:, :, 1]
        gy = np.sin(c) * step[:, :, 0] + np.cos(c) * step[:, :, 1]
        rx = np.cumsum(gx[:, ::-1], axis=1)[:, ::-1]      # つなぎ目から最後の端まで
        ry = np.cumsum(gy[:, ::-1], axis=1)[:, ::-1]
        r = np.stack([rx[:, 0], ry[:, 0], f.sum(axis=1) + off], axis=1)
        return r, np.stack([-ry, rx, np.ones_like(rx)], axis=1) * (d * np.cos(u))[:, None]

    u = rng.uniform(-np.pi, np.pi, (len(who), m)); lam = np.full(len(who), 1e-2)
    r, J = miss(u); e = (r ** 2).sum(axis=1); best = np.full(n, np.inf)
    for t in range(turns):
        K = np.einsum("nkm,njm->nkj", J, J) + lam[:, None, None] * np.eye(3)
        v = u - np.einsum("nkm,nk->nm", J, np.linalg.solve(K, r[:, :, None])[:, :, 0])
        r2, J2 = miss(v); e2 = (r2 ** 2).sum(axis=1); ok = e2 < e
        u[ok], r[ok], J[ok], e[ok] = v[ok], r2[ok], J2[ok], e2[ok]
        lam = np.clip(np.where(ok, lam / 4, lam * 4), 1e-14, 1e6)
        if t % 20 == 19 or t == turns - 1:
            np.minimum.at(best, who, np.sqrt(e)); go = best[who] >= CLOSED      # まだ閉じない並べ方だけ続ける
            if not go.any():
                break
            who, step, off, d, u, lam, r, J, e = (z[go] for z in (who, step, off, d, u, lam, r, J, e))
    return best
