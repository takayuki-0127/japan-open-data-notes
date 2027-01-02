"""3947 昼の風が夜より強い日に、強さを入れて足した平均の向きと、向きだけで足した平均の向きの差を数える。

向きは風の来る向き。北が0度、東が90度。昼の向きは夜の向きから時計回りに120度。
"""
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, FIELD_EXPECTED, one_way, two_way, speed, is_day, gap, add_arrows, looks,
                    to_points, mean_ci, round_half_up, save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

ART = 3947
TIMES = (1, 1.5, 2, 3)
TURN = 120
SRC = "出典：作成者が置いた架空のデータ（記事3947）。架空の風の場、乱数の種 3945"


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


def moves(f, turn=TURN, sd=20, side=15, strength_sd=0.4, times=TIMES):
    """強さを入れた平均の向き−向きだけの平均の向き（符号つき、度）を、昼の倍ごとに"""
    a = two_way(f, turn, sd, side)
    t = np.deg2rad(a)
    x, y = np.cos(t), np.sin(t)
    m = np.rad2deg(np.arctan2(y.mean(1), x.mean(1)))
    v, day = np.exp(strength_sd * f["strength"]), is_day(f)
    r = []
    for k in times:
        w = np.where(day, k * v, v)
        r.append(gap(np.rad2deg(np.arctan2((w * y).sum(1), (w * x).sum(1))), m))
    return r


def sizes(f, **kw):
    return [float(np.abs(d).mean()) for d in moves(f, **kw)]


def formula(k, turn=TURN, share=None):
    """向きも強さもゆれない2本の矢印の式。昼の長さは share、なければ35〜65%で平均する"""
    p, th = np.linspace(0.35, 0.65, 3001) if share is None else np.array([share]), np.deg2rad(turn)
    q = p * k / (p * k + 1 - p)
    ang = lambda s: np.rad2deg(np.arctan2(s * np.sin(th), 1 - s + s * np.cos(th)))
    return float(np.abs(ang(q) - ang(p)).mean())


KEYS = ("times1", "times1_5", "times2", "times3")


def main():
    check = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}}
    f = field()

    # ---- 主な値 ----
    d = moves(f)
    s5 = span(redo(sizes, [ART * 100 + j for j in range(1, 6)]))
    big = np.array([sizes(field(ART * 100 + j)) for j in range(11, 16)]).mean(0)
    rows = []
    for i, k in enumerate(TIMES):
        e = np.abs(d[i])
        q = np.quantile(e, [0.5, 0.9], method="inverted_cdf")
        s = stat(e)
        rows.append({"day_times": k, "diff_mean": s["mean"], "ci": s["ci"], "q50": float(q[0]), "q90": float(q[1]),
                     "over30_pct": 100 * float((e > 30).mean()), "toward_day_pct": 100 * float((d[i] > 0).mean()),
                     "redo_low": s5[i]["low"], "redo_high": s5[i]["high"], "days100000": float(big[i]), "formula": formula(k)})
    out["main"] = rows
    write_csv(RES / "diff_by_strength.csv", rows)

    # ---- 決まりを1つ変える ----
    var = [{"changed": "主な置き方", **dict(zip(KEYS, [r["diff_mean"] for r in rows]))}]

    def add(name, g, **kw):
        var.append({"changed": name, **dict(zip(KEYS, sizes(g, **kw)))})

    turns = []
    for t in range(60, 181, 15):
        v = dict(zip(KEYS, sizes(f, turn=t)))
        turns.append({"turn_deg": t, **v})
        if t in (60, 90, 150, 180):
            var.append({"changed": f"昼夜の差{t}度", **v})
    shares = []
    for p in (35, 40, 45, 50, 55, 60, 65):
        g = dict(f, share=np.full(len(f["share"]), p / 100))
        v = dict(zip(KEYS, sizes(g)))
        shares.append({"day_share_pct": p, **v, **{f"formula_{kk}": formula(k, share=p / 100) for kk, k in zip(KEYS[1:], TIMES[1:])}})
        if p in (35, 50, 65):
            var.append({"changed": f"昼の長さ{p}%で固定", **v})
    for sd in (10, 40):
        add(f"向きのゆれ{sd}度", f, sd=sd)
    for s in (0, 0.2, 0.8):
        add(f"強さのゆれ{s}", f, strength_sd=s)
    add("昼と夜の向きの日ごとのずれなし", f, side=0)
    for kp, t in ((30, "30分"), (360, "6時間")):
        add(f"ゆれが{t}で薄れる", field(keep=kp))
    add("5分おきに読む", field(step=5))
    out["variants"] = var
    out["variants_all_rise"] = all(r["times1"] < r["times1_5"] < r["times2"] < r["times3"] for r in var + turns + shares)
    write_csv(RES / "variants.csv", var)
    write_csv(DATA / "by_turn.csv", turns)
    write_csv(DATA / "by_day_share.csv", shares)
    out["by_turn"], out["by_day_share"] = turns, shares

    # ---- 1回ずつ足す別の作り（始めの500日、2倍） ----
    a, w = two_way(f, TURN)[:500], speed(f, 2)[:500]
    worst = 0.0
    for i in range(500):
        x = sum(float(s) * math.cos(math.radians(float(v))) for v, s in zip(a[i], w[i]))
        y = sum(float(s) * math.sin(math.radians(float(v))) for v, s in zip(a[i], w[i]))
        worst = max(worst, abs(near_side(math.degrees(math.atan2(y, x)) % 360, by_hand(a[i])) - abs(d[2][i])))
    out["by_hand"] = {"days": 500, "largest_gap_below_1e_9": bool(worst < 1e-9)}

    # ---- 図1：1日の矢印 ----
    e = np.abs(d[2])
    ok = np.where((d[2] > 0) & (np.abs(f["share"] - 0.5) < 0.05), np.abs(e - e.mean()), 999)
    day = int(np.argmin(ok))
    a, w, dd = two_way(f, TURN)[day], speed(f, 2)[day], is_day(f)[day]
    m0, m1 = float(add_arrows(a)[0]), float(add_arrows(a, w)[0])
    out["picture_day"] = {"day": day + 1, "direction_only": m0, "with_strength": m1, "diff": float(e[day]), "day_share_pct": 100 * float(f["share"][day])}
    write_csv(DATA / "picture_day_reads.csv", [{"minute": 10 * j, "is_day": int(dd[j]), "direction_deg": float(a[j]), "strength": float(w[j])} for j in range(144)])
    fig, ax = plt.subplots(figsize=(6.8, 6.4))
    compass(ax)
    k, r = np.deg2rad(a), w / w.max()
    ax.scatter(r[~dd] * np.sin(k[~dd]), r[~dd] * np.cos(k[~dd]), s=26, color=LIGHT, edgecolor=INK, linewidth=0.4, label="夜の読み（中心から遠いほど強い）")
    ax.scatter(r[dd] * np.sin(k[dd]), r[dd] * np.cos(k[dd]), s=30, marker="^", color=LIGHT, edgecolor=INK, linewidth=0.4, label="昼の読み（夜の2倍の強さ）")
    arrow(ax, m0, 0.95, GREEN, f"向きだけで足した平均（{r4(m0):.1f}度）")
    arrow(ax, m1, 0.95, PURPLE, f"強さを入れて足した平均（{r4(m1):.1f}度）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, 0.02))
    ax.set_title("昼が2倍強い1日：平均の向きは昼の側へ動く")
    save(fig, "a3947_one_day.png", SRC + "。昼の長さが45〜55%で、差が2万日の平均に近い日を選んだ。\n向きは風の来る向き。太い矢印の長さに意味はない", y=-0.08)

    # ---- 図2：昼の倍ごと ----
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    v = [r["diff_mean"] for r in rows]
    ax.bar(range(4), v, color=ORANGE, width=0.58, label="数えた差の平均（2万日）")
    ax.errorbar(range(4), v, yerr=[r["ci"] for r in rows], fmt="none", ecolor=INK, capsize=4, lw=1, label="±1.96×標準誤差")
    ax.plot(range(4), [r["formula"] for r in rows], "D", mfc="white", mec=INK, ms=7, ls=":", color=INK, label="式の値（向きも強さもゆれない2本の矢印）")
    for x, y in enumerate(v):
        ax.text(x, y + 1.3, f"{round_half_up(y, 2):.2f}度", ha="center", fontsize=10)
    ax.set_xticks(range(4), ["1倍\n（夜と同じ）", "1.5倍", "2倍", "3倍"])
    ax.set_ylim(0, 50)
    ax.set_xlabel("昼の風の強さ（夜と比べて）")
    ax.set_ylabel("2つの平均の向きの差（度）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("昼夜の強さが同じでも差は出て、昼が強いほど広がる")
    save(fig, "a3947_diff_by_strength.png", SRC + "。昼夜の向きの差120度", y=-0.04)

    # ---- 図3：昼夜の向きの差と昼の長さ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True)
    for ax, rr, key, xl in ((axes[0], turns, "turn_deg", "昼と夜の向きの差（度）"), (axes[1], shares, "day_share_pct", "昼の長さ（1日に占める割合、%）")):
        x = [r[key] for r in rr]
        for kk, ls, lab in zip(KEYS[1:], (":", "--", "-"), ("昼が1.5倍", "2倍", "3倍")):
            ax.plot(x, [r[kk] for r in rr], ls, marker="o", ms=4, color=ORANGE, lw=2, label=lab)
        ax.set_xticks(x if key == "day_share_pct" else range(60, 181, 30))
        ax.set_ylim(0, 72)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("2つの平均の向きの差（度）")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_title("昼の長さは日ごとに35〜65%", fontsize=11.5)
    axes[1].set_title("昼夜の差は120度、昼の長さを固定", fontsize=11.5)
    save(fig, "a3947_turn_and_day_length.png", SRC + "。どの点も2万日の平均", y=-0.04)

    with open(RES / "a3947_main.json", "w", encoding="utf-8") as g:
        json.dump(clean(out), g, ensure_ascii=False, indent=1)
    print(json.dumps(clean({k: v for k, v in out.items() if k != "field_check"}), ensure_ascii=False))


if __name__ == "__main__":
    main()
