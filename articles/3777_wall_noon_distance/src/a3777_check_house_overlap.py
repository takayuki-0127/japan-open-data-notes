"""3777 の確かめ：家の箱が一部重なる庭を除いても、主な値の向きが変わらないか（植木の日当たり）

家の場所はでたらめに置き、家どうしがぶつからないようにはしていない。重なる庭を除いて数え直す。
"""
import csv
from common import *


def clash(yards):
    """庭ごとに、上から見て家の箱が1組でも重なるか"""
    b = yards[:, 1:]
    return np.any([(b[:, i, 0] < b[:, j, 1]) & (b[:, j, 0] < b[:, i, 1]) & (b[:, i, 2] < b[:, j, 3]) & (b[:, j, 2] < b[:, i, 3])
                   for i in range(b.shape[1]) for j in range(i + 1, b.shape[1])], axis=0)


def items():
    """塀からの距離の列ごとの、冬の時間（東西16か所の平均）"""
    h = sun_hours(field_yards(), WINTER)[:, 0].mean(2); ys = places()[1]
    return [(f"塀から{ys[k]:.2f}m（時間）", lambda m, k=k: mean_band(h[m, k])) for k in range(len(ys))]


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
