"""3783 の確かめ：家の箱が一部重なる庭を除いても、主な値の向きが変わらないか（植木の日当たり）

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
    """1年の平均が7時間の前後15分の場所の、4時間以上の日数（5日おきの73日×5）。幅は庭を400回引き直した2.5〜97.5%点"""
    y = field_yards(); days = tuple(range(3, 366, 5))
    got = [sun_hours(y[k:k + 25], days) for k in range(0, RUNS, 25)]
    mean = np.concatenate([g.mean(1) for g in got]).reshape(RUNS, -1)
    n4 = np.concatenate([5 * (g >= 4 - 1e-9).sum(1) for g in got]).reshape(RUNS, -1); near = np.abs(mean - 7) <= 0.25 + 1e-9

    def one(yards, what):
        v = np.concatenate([n4[r][near[r]] for r in yards]); a, b = q_inv(v, 0.1), q_inv(v, 0.5)
        return float({"a": a, "b": b, "d": b - a}[what])

    def band(m, what):
        who = np.flatnonzero(m); rng = np.random.default_rng([0, 9])
        t = [one(rng.choice(who, len(who)), what) for _ in range(400)]
        return one(who, what), float(q_inv(t, 0.025)), float(q_inv(t, 0.975))
    return [(n, lambda m, w=w: band(m, w)) for n, w in (("少ない1割（日）", "a"), ("真ん中（日）", "b"), ("差（日）", "d"))]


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
