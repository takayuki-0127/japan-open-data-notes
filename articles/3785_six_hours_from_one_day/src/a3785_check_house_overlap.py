"""3785 の確かめ：家の箱が一部重なる庭を除いても、主な値の向きが変わらないか（植木の日当たり）

家の場所はでたらめに置き、家どうしがぶつからないようにはしていない。重なる庭を除いて数え直す。
"""
import csv
from common import *


def clash(yards):
    """庭ごとに、上から見て家の箱が1組でも重なるか"""
    b = yards[:, 1:]
    return np.any([(b[:, i, 0] < b[:, j, 1]) & (b[:, j, 0] < b[:, i, 1]) & (b[:, i, 2] < b[:, j, 3]) & (b[:, j, 2] < b[:, i, 3])
                   for i in range(b.shape[1]) for j in range(i + 1, b.shape[1])], axis=0)


MODES = {"共通の場": {}, "北緯30度": dict(lat=30.0), "北緯40度": dict(lat=40.0), "塀なし": dict(wall=0.0), "家の高さ5〜9m": dict(height=(5.0, 9.0)),
         "家を2m遠くに（3〜6m）": dict(gap=(3.0, 6.0)), "4つの側の全部に家": dict(four=True), "地面で調べる": dict(pot=0.0),
         "高さ60cmで調べる": dict(pot=0.6), "太陽が10度より上だけ": dict(low=10.0)}


def items():
    """1日だけで決めたときの選び違い"""
    h = sun_hours(field_yards(), MONTHS); ok = h.mean(1) >= 6 - 1e-9
    p = {n: 100 * ((h[:, k] >= 6 - 1e-9) != ok).mean((1, 2)) for n, k in (("1月", 0), ("3月", 2), ("6月", 5))}
    p["全部の場所を選ぶ"] = 100 * (~ok).mean((1, 2))
    return [(f"{n}の選び違い（%）", lambda m, n=n: mean_band(p[n][m])) for n in p]


def select_all():
    """測らずに全部の場所を選んだときの選び違いと、1月の1日で決めたときの選び違いを、決まりと線を変えて並べる"""
    rows = []
    for n, m in MODES.items():
        s = {k: v for k, v in m.items() if k in ("lat", "pot", "low")}
        h = sun_hours(field_yards(**{k: v for k, v in m.items() if k not in s}), MONTHS, **s); year = h.mean(1)
        for line in ((5, 6, 7) if n == "共通の場" else (6,)):
            ok = year >= line - 1e-9
            rows.append([n, line, f"{100 * (~ok).mean():.6f}", f"{100 * ((h[:, 0] >= line - 1e-9) != ok).mean():.6f}"]); print(rows[-1])
    with open(RES / "select_all.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["決まり", "線（時間）", "全部を選ぶ（%）", "1月の1日で決める（%）"]); w.writerows(rows)


if __name__ == "__main__":
    bad = clash(field_yards()); rows = []
    for name, band in items():
        a, b = band(np.ones(RUNS, bool)), band(~bad)
        rows.append([name] + [f"{v:.6f}" for v in list(a) + list(b)])
        print(rows[-1])
    print("家の箱が重なる庭", int(bad.sum()))
    with open(RES / "house_overlap.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["値", "300の庭", "300の庭の幅の下", "300の庭の幅の上", f"重なる{int(bad.sum())}を除いた{int((~bad).sum())}の庭", "除いた庭の幅の下", "除いた庭の幅の上"]); w.writerows(rows)
    select_all()
