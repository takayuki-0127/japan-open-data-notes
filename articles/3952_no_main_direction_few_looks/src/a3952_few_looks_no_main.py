"""3952 どの向きも同じだけ吹く風を4回・8回・24回だけ読むと、矢印の長さの平均が0.5を超えて「向きがそろった」と見える日は、何%ずつあるのか？（風の来る向き）

1回ごとに0〜360度のどこも同じ割合で向きを引き、矢印の長さの平均が0.5を超える日を100万回で数える。
向きが10分ごとに少しずつ歩くように動く風（となりの読みが似る）でも数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, one_way, add_arrows, looks, to_points, mean_ci, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, DAYS, RES, DATA, save, GRAY, INK, LIGHT, BROWN, GREEN)

ART = 3952
SRC = "出典：作成者が置いた架空のデータ（記事3952）。乱数の種 3952"
LOOKS = (4, 8, 12, 24, 48)
CUTS = (.4, .5, .7)

r4 = lambda v: round_half_up(v, 4)


def av(x):
    """[平均, 1.96×標準誤差]（1日を1つの単位にする）"""
    m, e = mean_ci(x)
    return [r4(m), r4(e)]


def pc(x):
    return av(np.asarray(x) * 100.0)


def span(rows):
    """作り直しの [いちばん小さい値, いちばん大きい値] を列ごとに"""
    R = np.array(rows)
    return [[r4(a), r4(b)] for a, b in zip(R.min(0), R.max(0))]


def q90(x, q=0.9):
    return r4(np.quantile(x, q, method="inverted_cdf"))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1, path


def start():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def alone(seed, n, total=1000000):
    """1回ずつばらばらの向きを n 回読んだときの、矢印の長さの平均（total 日ぶん）"""
    g = np.random.default_rng([seed, n])
    return np.concatenate([add_arrows(g.uniform(0, 360, (100000, n)))[1] for _ in range(total // 100000)])


def walk(seed, s):
    """始めの向きはどこも同じ割合。そこから10分ごとに、標準偏差 s 度ずつ歩くように動く風（1日144回）"""
    g = np.random.default_rng([seed, 9, s])
    a = g.uniform(0, 360, (DAYS, 1))
    return (a + np.c_[np.zeros(DAYS), g.normal(0, s, (DAYS, 143)).cumsum(1)]) % 360


def main():
    out = start()
    L = {n: alone(ART, n) for n in LOOKS}
    many = {n: [] for n in (4, 8, 24)}
    for j in range(1, 6):
        for n in many:
            many[n].append(alone(ART * 100 + j, n) > .5)
    H = ["looks", "over_0.5_pct", "over_0.5_plus_minus", "near_formula_pct", "length_mean", "length_p90", "over_0.4_pct", "over_0.7_pct",
         "remake_min", "remake_max", "main_in_range", "looks5000000_pct", "looks5000000_plus_minus"]
    rows = []
    for n in LOOKS:
        x = L[n]
        v = pc(x > .5)
        r = [n, *v, r4(100 * np.exp(-n / 4)), av(x)[0], q90(x), pc(x > .4)[0], pc(x > .7)[0]]
        if n in many:
            s = span([[100 * m.mean()] for m in many[n]])[0]
            r += [*s, "中" if s[0] <= v[0] <= s[1] else "外", *pc(np.concatenate(many[n]))]
        else:
            r += [""] * 5
        rows.append(r)
    wcsv(RES / "by_looks.csv", H, rows)
    out["main"] = [dict(zip(H, r)) for r in rows]
    out["main_more"] = {"one_in_days_24": r4(1 / (L[24] > .5).mean()), "count_48_in_1000000": int((L[48] > .5).sum())}

    # 向きが少しずつ動く風
    N = (4, 8, 12, 24, 48, 144)
    W = []
    keep = {}
    for s in (10, 20, 25, 30, 40, 60):
        a = walk(ART, s)
        keep[s] = [pc(add_arrows(a[:, looks(n)] if n < 144 else a)[1] > .5) for n in N]
        W.append([s, *[v for c in keep[s] for v in c]])
    wcsv(RES / "slow_turning.csv", ["move_sd_deg"] + [f"looks{n}_{q}" for n in N for q in ("pct", "plus_minus")], W)
    out["slow_turning"] = {str(s): dict(zip(map(str, N), v)) for s, v in keep.items()}
    red = {}
    for s in (10, 25):
        red[str(s)] = dict(zip(("4", "8", "24", "144"), span([[100 * (add_arrows(a[:, looks(n)] if n < 144 else a)[1] > .5).mean()
                           for n in (4, 8, 24, 144)] for a in (walk(ART * 100 + j, s) for j in range(1, 6))])))
    out["slow_turning_remake"] = red
    # 日をまたいで合わせると、どの向きも同じだけ吹いているか（10度ずつ動く風の、8方位ごとの割合）
    a = walk(ART, 10)
    share = np.bincount((to_points(a, 8) / 45).astype(int).ravel(), minlength=8) / a.size * 100
    out["slow_turning_all_days_8points_pct"] = [r4(v) for v in share]

    q = np.random.default_rng([ART, 7])
    out["rounded_8points"] = {str(n): pc(add_arrows(to_points(q.uniform(0, 360, (200000, n)), 8))[1] > .5) for n in (4, 8, 24)}
    f = field()
    out["with_main_direction"] = {f"ゆれ{s}度": {str(n): pc(add_arrows(one_way(f, s)[:, looks(n)])[1] > .5) for n in (4, 8, 24)} for s in (60, 90)}
    finish("a3952_main.json", out)

    ed = np.round(np.arange(0, 1.0001, .02), 2)
    hs = {n: np.histogram(L[n], ed)[0] / len(L[n]) * 100 for n in (4, 8, 24)}
    wcsv(DATA / "length_histogram.csv", ["from", "to", "looks4_pct", "looks8_pct", "looks24_pct"],
         [[ed[i], ed[i + 1]] + [r4(hs[n][i]) for n in (4, 8, 24)] for i in range(len(ed) - 1)])

    # ---- 図1：4回・24回の例 ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), subplot_kw={"projection": "polar"}, gridspec_kw={"wspace": .4})
    for ax, n in zip(axes, (4, 8, 24)):
        a = np.random.default_rng([ART, n]).uniform(0, 360, (100000, n))[:1000]
        ln = add_arrows(a)[1]
        i = int(np.argmin(np.abs(ln - L[n].mean())))
        m = add_arrows(a[i:i + 1])[0][0]
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        for v in a[i]:
            ax.plot([np.deg2rad(v)] * 2, [0, 1], color=LIGHT, lw=1.4)
        ax.plot(np.deg2rad(a[i]), np.ones(n), "o", color=LIGHT, ms=5)
        ax.annotate("", xy=(np.deg2rad(m), ln[i]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=3, shrinkA=0, shrinkB=0))
        ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, .5), ":", color=INK, lw=1)
        ax.set_ylim(0, 1.08)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["北", "東", "南", "西"], fontsize=11)
        ax.set_yticks([])
        ax.grid(alpha=.2)
        ax.set_title(f"{n}回\n長さの平均 {r2(ln[i])}", fontsize=12, pad=10)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=LIGHT, marker="o", label="1回ずつの向き（長さ1）"), Line2D([], [], color=GREEN, lw=3, label="足して回数で割った矢印"),
                        Line2D([], [], color=INK, ls=":", label="長さ0.5の線")], loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.06))
    save(fig, "a3952_examples.png", SRC + "。描いた日：始めの1,000日のうち、長さが100万日の平均にいちばん近い日", y=-.08)

    # ---- 図2：長さの散らばり ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for n, ls in ((4, "-"), (8, "--"), (24, ":")):
        ax.stairs(hs[n], ed, color=BROWN, ls=ls, lw=2, label=f"{n}回（0.5を超える日 {r2(pc(L[n] > .5)[0])}%）")
    ax.axvline(.5, color=INK, lw=1)
    ax.text(.51, max(hs[24]) * 1.0, "そろったと見る線 0.5", fontsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.set_xlabel("矢印の長さの平均（1なら全部同じ向き）")
    ax.set_ylabel("日の割合（%、0.02刻み）")
    ax.legend(frameon=False, fontsize=10, loc="center right")
    ax.set_title("どの向きも同じだけ吹く風でも、少ない回数では長さが残る")
    save(fig, "a3952_length_spread.png", SRC + "。1回ごとにばらばらの向き、100万日")

    # ---- 図3：読む回数と、向きの動き方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    xs = np.arange(len(N))
    mk = {10: "o", 20: "s", 25: "^", 30: "D", 40: "v", 60: "x"}
    for s in (10, 20, 25, 30, 40, 60):
        y = [v[0] for v in keep[s]]
        ax.plot(xs, y, "-", marker=mk[s], color=GRAY, ms=6, lw=1.4, label=f"10分の動き {s}度")
    ax.plot(xs[:5], [r[1] for r in rows], "o-", color=BROWN, lw=2.6, label="1回ごとにばらばら")
    ax.plot(xs[:5], [r[3] for r in rows], ":", color=INK, lw=1.4, label="近い式")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{n}回" for n in N])
    ax.set_ylim(0, 100)
    ax.set_xlabel("1日に読む回数")
    ax.set_ylabel("長さの平均が0.5を超える日（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(1.0, .5))
    ax.set_title("10分の動きが10度の風では、読む回数を増やしても減らない")
    save(fig, "a3952_slow_turning.png", SRC + "。灰色はでたらめに少しずつ動く風（20,000日ずつ。動きは標準偏差）", y=-.03)


r2 = lambda v: f"{round_half_up(v, 2):.2f}"

if __name__ == "__main__":
    main()
