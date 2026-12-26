"""3779 の確かめ：家の箱が一部重なる庭を除いても、主な値の向きが変わらないか（植木の日当たり）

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
    """10月15日の、9・12・15時の3回だけの見込みと、数えた時間のずれ"""
    y = field_yards(); xs, ys = places(); s = sun_at(OCT, np.array([9.0, 12.0, 15.0]))
    seen = np.stack([(~shaded(b, xs, ys, s).any(0)).sum(-1) for b in y])
    off = seen / 3 * len(sun_day(OCT)[0]) * STEP / 60 - sun_hours(y, OCT)[:, 0]
    big, mean = 100 * (np.abs(off) >= 2 - 1e-9).mean((1, 2)), off.mean((1, 2))
    return [("2時間以上ずれる場所（%）", lambda m: mean_band(big[m])), ("ずれの平均（時間、プラスは多く見る）", lambda m: mean_band(mean[m]))]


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
