"""3946 風の向きを8方位・16方位に丸めて24回読み、1日の平均の向きが何度ずれるかを、ゆれの大きさごとに数える。

向きは風の来る向き。北が0度、東が90度。平均はどちらも矢印を足して出す。
"""
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, FIELD_EXPECTED, one_way, two_way, speed, is_day, gap, add_arrows, looks,
                    to_points, mean_ci, round_half_up, save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

ART = 3946
SDS = (1, 3, 5, 10, 15, 20, 30, 40, 60)
POINTS = (8, 16, 32)
LOOKS = 24
SRC = "出典：作成者が置いた架空のデータ（記事3946）。架空の風の場、乱数の種 3945"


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


def reads(f, sd, main=None, n=LOOKS):
    """1日 n 回の読み（度）。main を渡すと、どの日もその向きを主な向きにする"""
    i = looks(n, f["step"])
    m = f["main"][:, None] if main is None else main
    return (m + sd * f["wobble"][:, i]) % 360


def shift(h, q):
    """丸めた読みの平均の向きと、丸めない読みの平均の向きの差（近い側、度）"""
    return np.abs(gap(add_arrows(to_points(h, q))[0], add_arrows(h)[0]))


def four(f, main=None, n=LOOKS):
    """8方位のゆれ3度・20度、16方位のゆれ3度・20度"""
    return [float(shift(reads(f, sd, main, n), q).mean()) for q in (8, 16) for sd in (3, 20)]


KEYS = ("p8_wobble3", "p8_wobble20", "p16_wobble3", "p16_wobble20")


def main():
    check = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}}
    f = field()

    # ---- ゆれと方位の数ごと ----
    rows = []
    for sd in SDS:
        h = reads(f, sd)
        r = {"wobble_deg": sd}
        for q in POINTS:
            s = stat(shift(h, q))
            r[f"shift_p{q}"], r[f"ci_p{q}"] = s["mean"], s["ci"]
            p = to_points(h, q)
            r[f"all_same_p{q}_pct"] = 100 * float((p == p[:, :1]).all(1).mean())
        rows.append(r)
    out["by_wobble"] = rows
    out["no_wobble_formula"] = {f"p{q}": 360 / q / 4 for q in POINTS}
    write_csv(RES / "shift_by_wobble.csv", rows)

    # ---- 主な向きの置き場所（逆になる例）と、場の作り直し ----
    places = (("でたらめ", None), ("8方位・16方位の上（0度）", 0.0), ("8方位の境（22.5度）", 22.5), ("16方位の境（11.25度）", 11.25))
    fs = [field(ART * 100 + j) for j in range(1, 6)]
    out["by_place"] = []
    for name, m in places:
        v, s = four(f, m), span(np.array([four(g, m) for g in fs]))
        r = {"main_direction": name}
        for k, a, b in zip(KEYS, v, s):
            r[k], r[k + "_redo_low"], r[k + "_redo_high"] = a, b["low"], b["high"]
        out["by_place"].append(r)
    del fs
    write_csv(RES / "shift_by_place.csv", out["by_place"])
    big = np.array([four(field(ART * 100 + j)) for j in range(11, 16)]).mean(0)
    out["days100000"] = dict(zip(KEYS, map(float, big)))
    out["wobble3_larger_same_day_pct"] = {f"p{q}": 100 * float((shift(reads(f, 3), q) > shift(reads(f, 20), q)).mean()) for q in (8, 16)}

    # ---- 主な向きを2.25度おきに動かす ----
    sweep = []
    for a in np.arange(0, 45.1, 2.25):
        sweep.append({"main_direction_deg": float(a), **dict(zip(KEYS, four(f, float(a))))})
    out["sweep"] = sweep
    out["sweep_wobble3_larger"] = {"p8_deg": [r["main_direction_deg"] for r in sweep if r["p8_wobble3"] > r["p8_wobble20"]],
                                   "p16_deg": [r["main_direction_deg"] for r in sweep if r["p16_wobble3"] > r["p16_wobble20"]]}
    write_csv(DATA / "main_direction_sweep.csv", sweep)

    # ---- 決まりを1つ変える ----
    var = [{"changed": "主な置き方", **dict(zip(KEYS, four(f)))}]
    for n in (6, 144):
        var.append({"changed": f"1日{n}回読む", **dict(zip(KEYS, four(f, None, n)))})
    for kp, t in ((30, "30分"), (360, "6時間")):
        var.append({"changed": f"ゆれが{t}で薄れる", **dict(zip(KEYS, four(field(keep=kp))))})
    out["variants"] = var
    write_csv(RES / "variants.csv", var)

    # ---- 1回ずつ足す別の作り（始めの1,000日、8方位・ゆれ3度と20度） ----
    worst = 0.0
    for sd in (3, 20):
        h = reads(f, sd)[:1000]
        e = shift(h, 8)
        for i, r in enumerate(h):
            p = [min(range(8), key=lambda k: near_side(float(v), 45 * k)) * 45 for v in r]
            worst = max(worst, abs(near_side(by_hand(p), by_hand(r)) - e[i]))
    out["by_hand"] = {"days": 1000, "largest_gap_below_1e_9": bool(worst < 1e-9)}

    # ---- 図1：同じ1日を2つのゆれで ----
    d3, d20 = shift(reads(f, 3), 8), shift(reads(f, 20), 8)
    day = int(np.argmin(np.abs(d3 / d3.mean() - 1) + np.abs(d20 / d20.mean() - 1)))
    out["picture_day"] = {"day": day + 1, "main_direction": float(f["main"][day]), "off_wobble3": float(d3[day]), "off_wobble20": float(d20[day])}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    pic = []
    for ax, sd in zip(axes, (3, 20)):
        h = reads(f, sd)[day]
        p = to_points(h, 8)
        compass(ax)
        k = np.deg2rad(h)
        ax.plot(np.sin(k), np.cos(k), "o", color=LIGHT, mec=INK, mew=0.4, ms=8, label="丸めない読み（24回）")
        for a in range(0, 360, 45):
            c, t = int((p == a).sum()), np.deg2rad(a)
            if c:
                ax.text(0.8 * np.sin(t), 0.84 * np.cos(t), f"{c}回", color=PURPLE, fontsize=10, ha="center", va="center")
            ax.plot([0.94 * np.sin(t), 1.06 * np.sin(t)], [0.94 * np.cos(t), 1.06 * np.cos(t)], color=INK, lw=1)
        ma, mp = float(add_arrows(h)[0]), float(add_arrows(p)[0])
        arrow(ax, ma, 0.66, GREEN, "丸めない読みの平均", lw=5)
        arrow(ax, mp, 0.66, PURPLE, "8方位に丸めた読みの平均", lw=2)
        ax.set_title(f"ゆれ{sd}度：平均の向きの差 {r4((d3 if sd == 3 else d20)[day]):.2f}度", fontsize=12)
        pic += [{"wobble_deg": sd, "hour": j + 0.5, "direction_deg": float(a), "rounded_deg": float(b)} for j, (a, b) in enumerate(zip(h, p))]
        out["picture_day"][f"means_wobble{sd}"] = [ma, mp]
    write_csv(DATA / "picture_day_reads.csv", pic)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.05), fontsize=10)
    save(fig, "a3946_one_day.png", SRC + "。どちらのゆれでも、差が2万日の平均に近い日を選んだ。紫の字は、その方位に丸まった回数。\n向きは風の来る向き", y=0.04)

    # ---- 図2：ゆれを横軸に ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for ax, q in zip(axes, (8, 16)):
        x, y = [r["wobble_deg"] for r in rows], [r[f"shift_p{q}"] for r in rows]
        ax.plot(x, y, "-o", color=PURPLE, lw=2, ms=5, label="数えた値（2万日の平均）")
        ax.axhline(90 / q, color=INK, ls=":", lw=1.2, label=f"ゆれ0の式の値（{90 / q:g}度）")
        for sd in (3, 20):
            v = y[x.index(sd)]
            ax.annotate(f"ゆれ{sd}度\n{round_half_up(v, 2):.2f}度", (sd, v), xytext=(sd + 3, v + 0.7), fontsize=9.5)
        ax.set_ylim(0, 12.5)
        ax.set_xlim(0, 62)
        ax.set_xlabel("ゆれ（標準偏差、度）")
        ax.set_title(f"{q}方位に丸める", fontsize=12)
        ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.88) if q == 8 else (1, 1))
    axes[0].set_ylabel("平均の向きのずれ（度）")
    save(fig, "a3946_shift_by_wobble.png", SRC + "。主な向きはでたらめ、1日24回", y=-0.04)

    # ---- 図3：主な向きの置き場所 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for ax, q in zip(axes, (8, 16)):
        x = [r["main_direction_deg"] for r in sweep]
        ax.plot(x, [r[f"p{q}_wobble3"] for r in sweep], "-", color=PURPLE, lw=2.2, label="ゆれ3度")
        ax.plot(x, [r[f"p{q}_wobble20"] for r in sweep], "--", color=PURPLE, lw=2.2, label="ゆれ20度")
        ax.set_xticks([0, 11.25, 22.5, 33.75, 45], ["0\n北", "11.25", "22.5", "33.75", "45\n北東"])
        ax.set_xlim(0, 45)
        ax.set_ylim(0, 22)
        ax.set_xlabel("その日の主な向き（度）")
        ax.set_title(f"{q}方位に丸める", fontsize=12)
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("平均の向きのずれ（度）")
    save(fig, "a3946_shift_by_place.png", SRC + "。主な向きを2.25度おきに置き、それぞれ2万日", y=-0.05)

    with open(RES / "a3946_main.json", "w", encoding="utf-8") as g:
        json.dump(clean(out), g, ensure_ascii=False, indent=1)
    print(json.dumps(clean({k: v for k, v in out.items() if k != "field_check"}), ensure_ascii=False))


if __name__ == "__main__":
    main()
