"""3950 1日に3回・6回・12回だけ読むと、144回読んだ平均の向きから、平均何度ずつ外れるのか？（風の来る向き）

向きが1つの風（ゆれ40度）を、1日を等しく分けた区切りの真ん中で3・6・12・24回読み、144回の平均の向きとの差の大きさを数える。
同じ6回でも、いつ読むかを変えると、散らした3回より外れることがあるかも数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, one_way, two_way, gap, add_arrows, looks, mean_ci, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT, PURPLE)

ART = 3950
SRC = "出典：作成者が置いた架空のデータ（記事3950）。乱数の種 3945"
N = (3, 6, 12, 24)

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


def off(a, idx, m=None):
    """idx の回だけ読んだ平均と、全部の回の平均との差の大きさ"""
    return np.abs(gap(add_arrows(a[:, idx])[0], add_arrows(a)[0] if m is None else m))


def spread(a, step=10):
    m = add_arrows(a)[0]
    return [off(a, looks(n, step), m) for n in N]


HOUR8 = np.arange(48, 54)          # 8:00〜8:50 に10分おき
HALF8 = np.arange(48, 66, 3)       # 8:00〜10:30 に30分おき


def main():
    out = start()
    f = field()
    a = one_way(f, 40)
    m = add_arrows(a)[0]
    x = spread(a)
    h8 = off(a, HOUR8, m)

    def seven(f):
        a = one_way(f, 40)
        return spread(a) + [off(a, HOUR8), off(a, HALF8)]
    names = ["散らして3回", "散らして6回", "散らして12回", "散らして24回", "8:00〜8:50に10分おき6回", "8:00〜10:30に30分おき6回"]
    vals = seven(f)
    five = [[v.mean() for v in seven(field(ART * 100 + j))] for j in range(1, 6)]
    pool = [seven(field(ART * 100 + j)) for j in range(11, 16)]
    big = [av(np.concatenate(p)) for p in zip(*pool)]
    HR = ["looks", "off_mean_deg", "off_plus_minus", "off_p50_deg", "off_p90_deg", "over20_pct", "remake_min", "remake_max",
          "main_in_range", "days100000_deg", "days100000_plus_minus"]
    rows = []
    for n, v, s, b in zip(names, vals, span(five), big):
        k = av(v)
        rows.append([n, *k, q90(v, .5), q90(v), pc(v > 20)[0], *s, "中" if s[0] <= k[0] <= s[1] else "外", *b])
    wcsv(RES / "by_looks.csv", HR, rows)
    out["main"] = [dict(zip(HR, r)) for r in rows]
    M = [v.mean() for v in x]
    out["times_when_doubled"] = {f"{N[i]}回→{N[i + 1]}回": r4(M[i + 1] / M[i]) for i in range(3)}
    s = gap(add_arrows(a[:, looks(3)])[0], m)
    out["signed_three"] = {"mean_deg": av(s), "clockwise_pct": pc(s > 0)}
    out["eight_oclock_vs_three"] = {"hour_six_worse_days_pct": pc(h8 > x[0]), "three_mean": av(x[0]), "hour_six_mean": av(h8)}

    # 1時間に6回読む時刻を、1日の中で動かす
    hours = [[h, *av(off(a, np.arange(h * 6, h * 6 + 6), m)), *av(off(a, [h * 6 + 3], m))] for h in range(24)]
    wcsv(RES / "by_hour.csv", ["start_hour", "six_in_hour_deg", "six_in_hour_plus_minus", "one_look_at_30min_deg", "one_look_plus_minus"], hours)
    out["by_hour"] = {"min": min(hours, key=lambda r: r[1])[:3], "max": max(hours, key=lambda r: r[1])[:3]}

    # 決まりを変える
    st = []

    def add(name, a, step=10, h8=True):
        r = [av(v) for v in spread(a, step)]
        k = 10 // step if step <= 10 else 1
        r.append(av(off(a, HOUR8 * (10 // step))) if h8 else ["", ""])
        st.append([name] + r)
    add("主な場（2時間で薄れる・ゆれ40度）", a)
    for kp, n in ((30, "30分で薄れる"), (360, "6時間で薄れる")):
        add(n, one_way(field(keep=kp), 40))
    for sd in (20, 60):
        add(f"ゆれ{sd}度", one_way(f, sd))
    b = two_way(f, 120)
    add("昼夜で120度替わる風", b)
    add("5分おき288回の平均と比べる（20,000日）", one_way(field(step=5), 40), 5)
    add("2分おき720回の平均と比べる（5,000日）", one_way(field(step=2, days=5000), 40), 2)
    pick = np.argsort(np.random.default_rng(ART).random((DAYS, 144)), 1)
    st.append(["でたらめな時刻に読む"] + [av(np.abs(gap(add_arrows(np.take_along_axis(a, pick[:, :n], 1))[0], m))) for n in N] + [["", ""]])
    HS = ["setting"] + [f"{p}_{q}" for p in ("three", "six", "twelve", "twentyfour", "six_from_8am_10min") for q in ("deg", "plus_minus")]
    wcsv(RES / "settings.csv", HS, [[r[0]] + [v for c in r[1:] for v in c] for r in st])
    out["settings"] = {r[0]: dict(zip(["3", "6", "12", "24", "six_from_8am"], r[1:])) for r in st}
    day3 = [48, 72, 96]
    out["daytime_three"] = {"one_way40": av(off(a, day3, m)), "two_way120": av(off(b, day3)), "two_way120_spread3": av(spread(b)[0])}
    finish("a3950_main.json", out)

    edges = np.arange(0, 181, 2.5)
    hist = [np.histogram(v, edges)[0] / len(v) * 100 for v in x[:3] + [h8]]
    wcsv(DATA / "off_histogram.csv", ["from_deg", "to_deg", "three_pct", "six_pct", "twelve_pct", "six_from_8am_pct"],
         [[edges[i], edges[i + 1]] + [r4(h[i]) for h in hist] for i in range(len(edges) - 1)])

    # ---- 図1：1日の例 ----
    day = int(np.argmin(np.abs(x[0] - x[0].mean()) + np.abs(h8 - h8.mean())))
    d = gap(a[day], m[day])
    t = np.arange(144) / 6
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(t, d, "o", color=LIGHT, ms=4, label="144回の読み")
    ax.axhline(0, color=GREEN, lw=2.2, label="144回の平均の向き")
    for idx, mk, c, n in ((looks(3), "o", BLUE, "散らした3回（4・12・20時）"), (HOUR8, "s", GRAY, "8時台の6回")):
        e = gap(add_arrows(a[day, idx][None])[0][0], m[day])
        ax.plot(t[idx], d[idx], mk, color=c, ms=8 if mk == "o" else 5, mec=INK, mew=.6, label=n)
        ax.axhline(e, color=c, lw=1.6, ls="--", label=f"その平均（{r1(abs(e))}度外れ）")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    ax.set_xlabel("時刻（時）")
    ax.set_ylabel("144回の平均との差（度、上が時計回り）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    ax.set_title("1日の例：散らした3回と、8時台に固めた6回")
    save(fig, "a3950_one_day.png", SRC + "。描いた日：2つの外れが、どちらも2万日の平均にいちばん近い日", y=-.1)

    # ---- 図2：読み方ごとの外れ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    v = vals[:4] + [vals[5], vals[4]]
    lab = ["3回", "6回", "12回", "24回", "8時から\n30分おき6回", "8時から\n10分おき6回"]
    ci = [av(q) for q in v]
    pos = [0, 1, 2, 3, 4.5, 5.5]
    ax.bar(pos, [c[0] for c in ci], yerr=[c[1] for c in ci], color=[BLUE] * 4 + [GRAY] * 2, width=.62, error_kw=dict(ecolor=INK, lw=1, capsize=3))
    for p, c in zip(pos, ci):
        ax.text(p, c[0] + .6, f"{r1(c[0])}度", ha="center", fontsize=10)
    ax.axhline(ci[0][0], color=INK, lw=.8, ls=":")
    ax.set_xticks(pos)
    ax.set_xticklabels(lab)
    ax.set_ylim(0, 31)
    ax.set_ylabel("144回の平均からの外れの平均（度）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="1日に散らして読む"), Patch(color=GRAY, label="朝に固めて読む")], frameon=False, loc="upper center")
    ax.set_title("朝に固めた6回は、散らした3回より外れる")
    save(fig, "a3950_by_looks.png", SRC + "。向きが1つの風、ゆれ40度、20,000日。細い線は95%の幅", y=-.04)

    # ---- 図3：1時間に6回読む時刻を動かす ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot([h[0] for h in hours], [h[1] for h in hours], "o-", color=GRAY, label="その1時間に10分おき6回")
    for k, ls in ((0, "-"), (1, "--"), (2, ":")):
        ax.axhline(M[k], color=BLUE, lw=2, ls=ls, label=f"散らして{N[k]}回")
    ax.set_ylim(0, 40)
    ax.set_xlim(-.5, 23.5)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("6回を読み始める時刻（時）")
    ax.set_ylabel("外れの平均（度）")
    ax.legend(frameon=False, fontsize=9.5, ncol=4, loc="upper center")
    ax.set_title("1時間に固めた6回は、試した24の時刻のどれでも散らした3回より外れる", fontsize=12.5)
    save(fig, "a3950_by_hour.png", SRC + "。向きが1つの風、ゆれ40度、20,000日")


r1 = lambda v: f"{round_half_up(v, 1):.1f}"

if __name__ == "__main__":
    main()
