"""3949 いちばん多かった方位と、平均の向きとが45度より離れる日は、向きが1つの風と、昼夜で120度替わる風とで何%ずつなのか？（風の来る向き）

1日144回の向きを16方位（8方位）に分けて数え、いちばん多い方位の真ん中と、丸めない144回の矢印の平均を比べる。
同点の日は、平均の向きに近い方の方位を取る（遠い方を取った値も並べる）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, one_way, two_way, gap, add_arrows, looks, mean_ci, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT, PURPLE)

ART = 3949
SRC = "出典：作成者が置いた架空のデータ（記事3949）。乱数の種 3945"
LINES = (30, 45, 60)
WIND = {"昼夜120度": lambda f: two_way(f, 120), "昼夜90度": lambda f: two_way(f, 90), "昼夜150度": lambda f: two_way(f, 150),
        "1つの向き・ゆれ20度": lambda f: one_way(f, 20), "1つの向き・ゆれ40度": lambda f: one_way(f, 40),
        "1つの向き・ゆれ60度": lambda f: one_way(f, 60), "1つの向き・ゆれ80度": lambda f: one_way(f, 80),
        "1つの向き・ゆれ100度": lambda f: one_way(f, 100)}
THREE = ("昼夜120度", "1つの向き・ゆれ40度", "1つの向き・ゆれ60度")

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


def count_points(a, q):
    """方位ごとの回数（日×方位の数）"""
    s = np.floor(a / (360 / q) + 0.5).astype(int) % q
    return np.stack([(s == j).sum(1) for j in range(q)], 1)


def apart(a, q=16):
    """最多の方位と平均の向きの差。near：同点なら近い方　far：同点なら遠い方　tie：同点か　top：最多の方位にいた割合"""
    m = add_arrows(a)[0]
    c = count_points(a, q)
    d = np.abs(gap(np.arange(q) * 360 / q, m[:, None]))
    t = c == c.max(1)[:, None]
    return {"near": np.where(t, d, 999).min(1), "far": np.where(t, d, -1).max(1), "tie": t.sum(1) > 1,
            "top": c.max(1) / a.shape[1]}


def three(f, q=16, line=45):
    return [pc(apart(WIND[w](f), q)["near"] > line) for w in THREE]


def main():
    out = start()
    f = field()
    base = {}
    rows = []
    for w, fn in WIND.items():
        a = fn(f)
        for q in (16, 8):
            x = apart(a, q)
            base[w, q] = x
            rows.append([w, q, *pc(x["near"] > 45), pc(x["tie"])[0], pc(x["far"] > 45)[0], pc(x["top"])[0],
                         q90(x["near"], .5), q90(x["near"], .9)])
    H = ["wind", "points", "over45_pct", "over45_plus_minus", "tie_days_pct", "over45_if_far_pct", "share_in_top_point_pct",
         "apart_p50_deg", "apart_p90_deg"]
    wcsv(RES / "by_wind.csv", H, rows)
    out["main"] = [dict(zip(H, r)) for r in rows]

    # 離れたと見る線
    cut = list(range(0, 125, 5))
    sweep = [[c] + [pc(base[w, q]["near"] > c)[0] for q in (16, 8) for w in THREE] for c in cut]
    HL = ["line_deg"] + [f"{n}_{q}points_pct" for q in (16, 8) for n in ("two_way120", "one_way40", "one_way60")]
    wcsv(DATA / "by_line.csv", HL, sweep)
    lines = {str(c): {f"{q}": [pc(base[w, q]["near"] > c) for w in THREE] for q in (16, 8)} for c in (15, 30, 45, 60, 75, 90)}

    # 場の作り直し（5通り）と、別の種の10万日
    def nine(f):
        r = []
        for q in (16, 8):
            for w in THREE:
                d = apart(WIND[w](f), q)["near"]
                r += [d > c for c in LINES]
        return r
    five = [[100 * x.mean() for x in nine(field(ART * 100 + j))] for j in range(1, 6)]
    pool = None
    for j in range(11, 16):
        r = nine(field(ART * 100 + j))
        pool = [[] for _ in r] if pool is None else pool
        for p, x in zip(pool, r):
            p.append(x)
    big = [pc(np.concatenate(p)) for p in pool]
    keys = [(q, w, c) for q in (16, 8) for w in THREE for c in LINES]
    remake = []
    for (q, w, c), s, b in zip(keys, span(five), big):
        v = pc(base[w, q]["near"] > c)
        remake.append([w, q, c, v[0], v[1], s[0], s[1], "中" if s[0] <= v[0] <= s[1] else "外", b[0], b[1]])
    HR = ["wind", "points", "line_deg", "main_pct", "main_plus_minus", "remake_min", "remake_max", "main_in_range",
          "days100000_pct", "days100000_plus_minus"]
    wcsv(RES / "remake.csv", HR, remake)
    out["remake"] = [dict(zip(HR, r)) for r in remake]

    # 決まりを1つずつ変える（16方位・45度の線）
    st = [["主な場"] + three(f)]
    st.append(["1日24回だけ読む"] + [pc(apart(WIND[w](f)[:, looks(24)])["near"] > 45) for w in THREE])
    for kp, n in ((30, "30分で薄れる"), (360, "6時間で薄れる")):
        st.append([n] + three(field(keep=kp)))
    for sp, d, n in ((5, DAYS, "5分おきに読む（20,000日）"), (2, 5000, "2分おきに読む（5,000日）")):
        st.append([n] + three(field(step=sp, days=d)))
    e = ["", ""]
    for s in (10, 40):
        st.append([f"昼夜の風のゆれ{s}度", pc(apart(two_way(f, 120, s))["near"] > 45), e, e])
    st.append(["昼夜の向きの日ごとのずれなし", pc(apart(two_way(f, 120, side=0))["near"] > 45), e, e])
    for sh in (.35, .5, .65):
        g = dict(f, share=np.full(DAYS, sh))
        st.append([f"昼の長さ{round(sh * 100)}%で固定", pc(apart(two_way(g, 120))["near"] > 45), e, e])
    HS = ["setting", "two_way120_pct", "two_way120_plus_minus", "one_way40_pct", "one_way40_plus_minus",
          "one_way60_pct", "one_way60_plus_minus"]
    wcsv(RES / "settings.csv", HS, [[r[0]] + r[1] + r[2] + r[3] for r in st])
    out["settings"] = {r[0]: {"two_way120": r[1], "one_way40": r[2], "one_way60": r[3]} for r in st}
    out["lines"] = lines

    # 昼の長さで5つに分ける
    x = base["昼夜120度", 16]["near"]
    edge = [.35, .41, .47, .53, .59, .65]
    bins = []
    for a, b in zip(edge[:-1], edge[1:]):
        k = (f["share"] >= a) & (f["share"] < b)
        bins.append([f"{round(a * 100)}〜{round(b * 100)}%", int(k.sum()), *[v for c in LINES for v in pc(x[k] > c)], av(x[k])[0]])
    HB = ["day_length", "days", "over30_pct", "over30_plus_minus", "over45_pct", "over45_plus_minus", "over60_pct",
          "over60_plus_minus", "apart_mean_deg"]
    wcsv(RES / "by_day_length.csv", HB, bins)
    out["by_day_length"] = [dict(zip(HB, r)) for r in bins]
    finish("a3949_main.json", out)

    # ---- 図1：1日の方位の数（円の図。北が上、時計回り） ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5), subplot_kw={"projection": "polar"}, gridspec_kw={"wspace": .35})
    for ax, w, n in zip(axes, ("1つの向き・ゆれ40度", "昼夜120度"), ("向きが1つの風（ゆれ40度）", "昼夜で120度替わる風")):
        d = base[w, 16]["near"]
        ok = ~base[w, 16]["tie"]
        day = int(np.argmin(np.where(ok, np.abs(d - np.median(d)), 999)))
        a = WIND[w](f)[day:day + 1]
        c = count_points(a, 16)[0]
        m = np.deg2rad(add_arrows(a)[0][0])
        t = np.deg2rad(np.arange(16) * 22.5)
        top = int(c.argmax())
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.bar(t, c, width=np.deg2rad(20), color=[PURPLE if j == top else LIGHT for j in range(16)], edgecolor="white")
        r = c.max() * 1.08
        ax.annotate("", xy=(m, r), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=3))
        ax.set_ylim(0, r)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["北", "東", "南", "西"], fontsize=12)
        ax.set_yticks([])
        ax.grid(alpha=.25)
        ax.set_title(f"{n}\nこの日の離れ {r1(d[day])}度", fontsize=12, pad=14)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=LIGHT, label="その方位で読んだ回数"), Patch(color=PURPLE, label="いちばん多かった方位"),
                        Patch(color=GREEN, label="矢印を足した平均の向き")], loc="lower center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(.5, -.03))
    fig.suptitle("1日144回の向きを16方位に分けた例", y=1.1)
    save(fig, "a3949_one_day.png", SRC + "。描いた日：離れが2万日の真ん中の値にいちばん近い日（同点の日は除く）", y=-.06)

    # ---- 図2：離れたと見る線を動かす ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    S = np.array(sweep, float)
    ax.plot(S[:, 0], S[:, 1], color=ORANGE, lw=2.2, label="昼夜で120度替わる風")
    ax.plot(S[:, 0], S[:, 3], color=BLUE, lw=2.2, ls="--", label="向きが1つの風・ゆれ60度")
    ax.plot(S[:, 0], S[:, 2], color=BLUE, lw=2.2, label="向きが1つの風・ゆれ40度")
    for c in LINES:
        i = cut.index(c)
        ax.axvline(c, color=INK, lw=.8, ls=":")
        ax.text(c + 1, S[i, 1] + 2, f"{r1(S[i, 1])}%", color=INK, fontsize=9.5)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(0, 121, 15))
    ax.set_xlabel("離れたと見る線（度）")
    ax.set_ylabel("線より離れる日（%）")
    ax.legend(frameon=False, fontsize=10)
    ax.set_title("離れたと見る線を何度に置くかで、割合は大きく動く")
    save(fig, "a3949_by_line.png", SRC + "。16方位、20,000日。点線は30・45・60度")

    # ---- 図3：風の種類ごと ----
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    names = [f"1つの向き・ゆれ{s}度" for s in (20, 40, 60, 80, 100)] + ["昼夜90度", "昼夜120度", "昼夜150度"]
    v = [pc(base[n, 16]["near"] > 45) for n in names] + [out["settings"]["昼の長さ35%で固定"]["two_way120"]]
    names.append("昼夜120度・昼がいつも35%")
    ax.bar(range(9), [x[0] for x in v], yerr=[x[1] for x in v], color=[BLUE] * 5 + [ORANGE] * 4, width=.6,
           error_kw=dict(ecolor=INK, lw=1, capsize=3))
    for i, x in enumerate(v):
        ax.text(i, x[0] + x[1] + 1, f"{0 if x[0] == 0 else r1(x[0]) if x[0] >= 1 else r2(x[0])}%", ha="center", fontsize=10)
    ax.set_xticks(range(9))
    ax.set_xticklabels([n.replace("昼夜", "昼夜で\n").replace("・", "\n") for n in names], fontsize=9.5)
    ax.set_ylim(0, 58)
    ax.set_ylabel("45度より離れる日（%）")
    ax.set_title("45度より離れる日：昼がいつも35%の風は、ゆれ80・100度の風より少ない")
    from matplotlib.patches import Patch as P
    ax.legend(handles=[P(color=BLUE, label="向きが1つの風"), P(color=ORANGE, label="昼夜で向きが替わる風")], frameon=False, loc="upper left")
    save(fig, "a3949_by_wind.png", SRC + "。16方位、20,000日。細い線は95%の幅")

    # ---- 図4：昼の長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = [b[4] for b in bins]
    ax.bar(range(5), y, yerr=[b[5] for b in bins], color=ORANGE, width=.6, error_kw=dict(ecolor=INK, lw=1, capsize=3))
    for i, b in enumerate(bins):
        ax.text(i, b[4] + b[5] + 1.2, f"{r1(b[4])}%", ha="center", fontsize=10)
    ax.set_xticks(range(5))
    ax.set_xticklabels([b[0] for b in bins])
    ax.set_ylim(0, max(y) * 1.2)
    ax.set_xlabel("昼の長さ（1日に占める割合）")
    ax.set_ylabel("45度より離れる日（%）")
    ax.set_title("昼と夜の長さが近い日ほど、最多の方位と平均が離れる")
    save(fig, "a3949_by_day_length.png", SRC + "。昼夜で120度替わる風、16方位、20,000日。細い線は95%の幅")


r1 = lambda v: f"{round_half_up(v, 1):.1f}"
r2 = lambda v: f"{round_half_up(v, 2):.2f}"

if __name__ == "__main__":
    main()
