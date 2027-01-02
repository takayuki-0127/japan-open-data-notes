"""3948 昼と夜で向きが替わる風で、1日の平均の向きの前後22.5度に風がいた時間の割合を数える。

向きは風の来る向き。北が0度、東が90度。平均は144回の読みの矢印を足して出す。
"""
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, FIELD_EXPECTED, one_way, two_way, speed, is_day, gap, add_arrows, looks,
                    to_points, mean_ci, round_half_up, save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

ART = 3948
TURNS = (90, 120, 150)
HALF = 22.5
SRC = "出典：作成者が置いた架空のデータ（記事3948）。架空の風の場、乱数の種 3945"


def r4(v):
    return round_half_up(v, 4)


def clean(x):
    """小数を四捨五入で4桁にそろえる"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return r4(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def stat(x):
    """平均と、±1.96×標準誤差（1日を1つの単位にする）"""
    m, e = mean_ci(x)
    return {"mean": m, "ci": e}


def pct(x):
    return stat(np.asarray(x, dtype=float) * 100)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([clean(r) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        n = {len(r) for r in csv.reader(f)}
    assert len(n) == 1, path


def redo(fn, seeds):
    """種を替えた場ごとの値（場×項目）"""
    return np.array([fn(field(s)) for s in seeds])


def span(R):
    return [{"low": float(a), "high": float(b)} for a, b in zip(R.min(0), R.max(0))]


def compass(ax, r=1.0):
    """北が上、時計回りの円の枠"""
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(r * np.sin(t), r * np.cos(t), color=INK, lw=1)
    for a, s in ((0, "北\n0度"), (90, "東\n90度"), (180, "南\n180度"), (270, "西\n270度")):
        k = np.deg2rad(a)
        ax.text(1.24 * r * np.sin(k), 1.21 * r * np.cos(k), s, ha="center", va="center", fontsize=10, color=INK)
    ax.set_aspect("equal")
    ax.set_xlim(-1.45 * r, 1.45 * r)
    ax.set_ylim(-1.4 * r, 1.4 * r)
    ax.axis("off")


def arrow(ax, deg, length, color, label=None, ls="-", lw=3):
    k = np.deg2rad(deg)
    ax.annotate("", xy=(length * np.sin(k), length * np.cos(k)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=18))
    ax.plot([], [], color=color, lw=lw, ls=ls, label=label)


def by_hand(a):
    """1回ずつ足す別の作り。矢印を足した平均の向き"""
    x = y = 0.0
    for v in a:
        x += math.cos(math.radians(float(v)))
        y += math.sin(math.radians(float(v)))
    return math.degrees(math.atan2(y, x)) % 360


def near_side(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def near(a, half=HALF):
    """平均の向きの前後 half 度にいた読みの割合（1日ごと）"""
    return (np.abs(gap(a, add_arrows(a)[0][:, None])) <= half).mean(1)


def three(f, half=HALF, **kw):
    return [100 * float(near(two_way(f, t, **kw), half).mean()) for t in TURNS]


def fixed(f, p):
    """昼の長さを、どの日も p（1日に占める割合）にした場"""
    return dict(f, share=np.full(len(f["share"]), p))


def busiest45(a):
    """読みのどれかから時計回りに45度の幅のうち、いちばん多く入る所の割合"""
    s = np.sort(a, 1)
    n = s.shape[1]
    two = np.concatenate([s, s + 360], 1)
    return np.array([(np.searchsorted(t, t[:n] + 45, side="right") - np.arange(n)).max() for t in two]) / n


KEYS = ("turn90", "turn120", "turn150")


def order(v):
    return "・".join(str(TURNS[i]) for i in np.argsort(v, kind="stable"))


def main():
    check = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}}
    f = field()

    # ---- 昼夜の差ごと ----
    rows, keep = [], {}
    for t in (60, 90, 105, 120, 135, 150, 180):
        x = near(two_way(f, t))
        keep[t] = x
        s = pct(x)
        rows.append({"turn_deg": t, "near_pct": s["mean"], "ci": s["ci"], "q50_pct": 100 * float(np.quantile(x, 0.5, method="inverted_cdf")),
                     "days_under_tenth_pct": 100 * float((x < 0.1).mean())})
    out["by_turn"] = rows
    out["one_direction"] = [{"wobble_deg": s, "near_pct": 100 * float(near(one_way(f, s)).mean())} for s in (20, 40, 60)]
    out["even_all_round_pct"] = 100 * 2 * HALF / 360
    write_csv(RES / "near_by_turn.csv", rows)

    # ---- 順が逆になる置き方と、場の作り直し ----
    cases = (("主な置き方（ゆれ20度）", lambda g: three(g)), ("ゆれ5度", lambda g: three(g, sd=5)), ("ゆれ30度", lambda g: three(g, sd=30)),
             ("昼の長さ50%で固定", lambda g: three(fixed(g, 0.5))), ("ゆれ10度", lambda g: three(g, sd=10)))
    R = {name: [] for name, _ in cases}
    for j in range(1, 6):
        g = field(ART * 100 + j)
        for name, fn in cases:
            R[name].append(fn(g))
    out["reversal"] = []
    for name, fn in cases:
        v, m = fn(f), np.array(R[name])
        r = {"setting": name}
        for i, k in enumerate(KEYS):
            r[k], r[k + "_redo_low"], r[k + "_redo_high"] = v[i], float(m[:, i].min()), float(m[:, i].max())
        r["smallest_first"], r["redo_same_order"] = order(v), sum(order(x) == order(v) for x in m)
        out["reversal"].append(r)
    write_csv(RES / "order_reversal.csv", out["reversal"])
    big = np.array([three(field(ART * 100 + j)) for j in range(11, 16)]).mean(0)
    out["days100000"] = dict(zip(KEYS, map(float, big)))

    # ---- 決まりを1つ変える ----
    var = []

    def add(name, v):
        var.append({"changed": name, **dict(zip(KEYS, v)), "smallest_first": order(v)})

    for sd in (20, 5, 10, 15, 30, 40):
        add(f"ゆれ{sd}度" + ("（主）" if sd == 20 else ""), three(f, sd=sd))
    for p in (35, 50, 65):
        add(f"昼の長さ{p}%で固定", three(fixed(f, p / 100)))
    add("昼と夜の向きの日ごとのずれなし", three(f, side=0))
    for h in (11.25, 45):
        add(f"前後{h:g}度を数える", three(f, half=h))
    for kp, t in ((30, "30分"), (360, "6時間")):
        add(f"ゆれが{t}で薄れる", three(field(keep=kp)))
    add("5分おきに読む", three(field(step=5)))
    out["variants"] = var
    write_csv(RES / "variants.csv", var)

    # ---- 昼夜の差を15度おきに ----
    sweep = []
    for t in range(0, 181, 15):
        sweep.append({"turn_deg": t, **{f"near_pct_wobble{sd}": 100 * float(near(two_way(f, t, sd)).mean()) for sd in (10, 20, 30)}})
    out["sweep"] = sweep
    out["sweep_lowest_turn"] = {f"wobble{sd}": min(sweep, key=lambda r: r[f"near_pct_wobble{sd}"])["turn_deg"] for sd in (10, 20, 30)}
    write_csv(DATA / "turn_sweep.csv", sweep)

    # ---- いちばん長くいた45度 ----
    out["busiest45_first4000days_pct"] = {k: 100 * float(busiest45(two_way(f, t)[:4000]).mean()) for k, t in zip(KEYS, TURNS)}

    # ---- 1回ずつ数える別の作り（始めの500日、120度） ----
    a = two_way(f, 120)[:500]
    same = 0
    for i in range(500):
        m = by_hand(a[i])
        same += sum(near_side(float(v), m) <= HALF for v in a[i]) == round(144 * float(keep[120][i]))
    out["by_hand"] = {"days": 500, "same_days": same}

    # ---- 図1：同じ1日の3つの差 ----
    dev = sum(np.abs(keep[t] - keep[t].mean()) for t in TURNS)
    day = int(np.argmin(dev))
    dd = is_day(f)[day]
    out["picture_day"] = {"day": day + 1, "day_share_pct": 100 * float(f["share"][day]), **{k: 100 * float(keep[t][day]) for k, t in zip(KEYS, TURNS)}}
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4))
    pic = [{"minute": 10 * j, "is_day": int(dd[j])} for j in range(144)]
    for ax, t in zip(axes, TURNS):
        a = two_way(f, t)[day]
        m = float(add_arrows(a)[0])
        compass(ax)
        w = np.deg2rad(np.linspace(m - HALF, m + HALF, 40))
        ax.fill(np.r_[0, np.sin(w)], np.r_[0, np.cos(w)], color=GREEN, alpha=0.18, lw=0, label="平均の向きの前後22.5度")
        k, r = np.deg2rad(a), np.linspace(0.62, 0.97, 144)
        ax.scatter(r[~dd] * np.sin(k[~dd]), r[~dd] * np.cos(k[~dd]), s=24, color=LIGHT, edgecolor=INK, linewidth=0.4, label="夜の読み")
        ax.scatter(r[dd] * np.sin(k[dd]), r[dd] * np.cos(k[dd]), s=28, marker="^", color=LIGHT, edgecolor=INK, linewidth=0.4, label="昼の読み")
        arrow(ax, m, 0.55, GREEN, "矢印を足した平均の向き")
        ax.set_title(f"昼夜の差{t}度：前後22.5度に{round_half_up(100 * keep[t][day], 1):.1f}%", fontsize=12)
        for j in range(144):
            pic[j][f"direction_turn{t}"] = float(a[j])
    write_csv(DATA / "picture_day_reads.csv", pic)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.07), fontsize=10.5)
    save(fig, "a3948_one_day.png", SRC + "。3つの差とも、割合が2万日の平均に近い日を選んだ。点は1日144回の読みで、外側ほど遅い時刻。向きは風の来る向き", y=0.05)

    # ---- 図2：順が逆になる例 ----
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4), sharey=True)
    for j, (ax, r) in enumerate(zip(axes, out["reversal"][:4])):
        v = [r[k] for k in KEYS]
        ax.bar(range(3), v, color=ORANGE if j == 0 else GRAY, width=0.62)
        lo = [r[k] - min(r[k], r[k + "_redo_low"]) for k in KEYS]
        hi = [max(r[k], r[k + "_redo_high"]) - r[k] for k in KEYS]
        ax.errorbar(range(3), v, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=4, lw=1, label="作り直し5通りも入れた幅")
        for x, y in enumerate(v):
            ax.text(x, y + 0.8, f"{round_half_up(y, 1):.1f}", ha="center", fontsize=10)
        ax.axhline(12.5, color=INK, ls=":", lw=1.2, label="どの向きも同じなら12.5%")
        ax.set_xticks(range(3), [f"{t}度" for t in TURNS])
        ax.set_ylim(0, 31)
        ax.set_title(r["setting"], fontsize=11.5)
        ax.set_xlabel("昼夜の向きの差")
    axes[0].set_ylabel("平均の前後22.5度にいた時間（%）")
    axes[1].legend(frameon=False, fontsize=9, loc="upper center")
    fig.suptitle("いちばん少ない差は、置き方で120度にも150度にもなる", y=1.02, fontsize=13)
    save(fig, "a3948_order_reversal.png", SRC + "。2万日の平均。橙は主な置き方、灰は決まりを1つ変えたもの", y=-0.04)

    # ---- 図3：昼夜の差を動かす ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    x = [r["turn_deg"] for r in sweep]
    for sd, ls in ((10, ":"), (20, "-"), (30, "--")):
        ax.plot(x, [r[f"near_pct_wobble{sd}"] for r in sweep], ls, marker="o", ms=4, color=ORANGE, lw=2, label=f"ゆれ{sd}度" + ("（主）" if sd == 20 else ""))
    ax.axhline(12.5, color=INK, ls=":", lw=1.2, label="どの向きも同じなら12.5%")
    ax.set_xticks(range(0, 181, 30))
    ax.set_ylim(0, 100)
    ax.set_xlabel("昼と夜の向きの差（度）")
    ax.set_ylabel("平均の前後22.5度にいた時間（%）")
    ax.legend(frameon=False)
    ax.set_title("平均の向きのまわりにいた時間は、差が広がると減り、180度の手前で増える")
    save(fig, "a3948_turn_sweep.png", SRC + "。昼夜の差を15度おきに置き、それぞれ2万日", y=-0.04)

    with open(RES / "a3948_main.json", "w", encoding="utf-8") as g:
        json.dump(clean(out), g, ensure_ascii=False, indent=1)
    print(json.dumps(clean({k: v for k, v in out.items() if k != "field_check"}), ensure_ascii=False))


if __name__ == "__main__":
    main()
