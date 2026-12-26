"""3778 の確かめ：家の箱が一部重なる庭を除いても、主な値の向きが変わらないか（植木の日当たり）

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
    """1年の平均の順と逆になる組の割合"""
    h = sun_hours(field_yards(), MONTHS + (WINTER, MAY1, SUMMER)).reshape(RUNS, 15, -1); year = h[:, :12].mean(1)
    i, j = np.triu_indices(year.shape[1], 1); f = np.zeros((RUNS, 3))
    for r in range(RUNS):
        dy = np.rint((year[r, i] - year[r, j]) * 1e6)
        for k in range(3):
            f[r, k] = 100 * (np.rint((h[r, 12 + k, i] - h[r, 12 + k, j]) * 1e6) * dy < 0).mean()
    return [(f"{n}に逆になる組（%）", lambda m, k=k: mean_band(f[m, k])) for k, n in enumerate(("冬", "5月1日", "夏"))]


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
