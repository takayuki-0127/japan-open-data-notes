"""3945 1日24回の風の向きを、度の数のまま平均した値と、矢印を足した平均との外れを数える。

向きは風の来る向き。北が0度、東が90度。外れは近い側で測る。
主な向きがでたらめな日・北が主な日・南が主な日を、同じゆれの乱数で比べる。
"""
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, FIELD_EXPECTED, one_way, two_way, speed, is_day, gap, add_arrows, looks,
                    to_points, mean_ci, round_half_up, save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

ART = 3945
SDS = (20, 40, 60)
LINE = 45
LOOKS = 24
SRC = "出典：作成者が置いた架空のデータ（記事3945）。架空の風の場、乱数の種 3945"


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
    """1日 n 回の読み（0以上360未満の度）。main を渡すと、どの日もその向きを主な向きにする"""
    m = f["main"][:, None] if main is None else main
    return ((m + sd * f["wobble"]) % 360)[:, looks(n, f["step"])]


def off(h):
    """数のまま平均した向きと、矢印を足した平均の向きの差（近い側、度）"""
    return np.abs(gap(h.mean(1), add_arrows(h)[0]))


def off_signed(h):
    """読みを −180以上180未満の数で書いて平均したときの外れ"""
    return np.abs(gap(gap(h).mean(1), add_arrows(h)[0]))


PLACES = (("でたらめ", None), ("北が主", 0.0), ("南が主", 180.0))


def nine(f):
    return [100 * np.mean(off(reads(f, sd, m)) > LINE) for _, m in PLACES for sd in SDS]


def main():
    check = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}}
    f = field()

    # ---- 主な値と、場の作り直し ----
    s5 = span(redo(nine, [ART * 100 + j for j in range(1, 6)]))
    big = np.array([nine(field(ART * 100 + j)) for j in range(11, 16)]).mean(0)
    rows, i = [], 0
    for name, m in PLACES:
        for sd in SDS:
            p = pct(off(reads(f, sd, m)) > LINE)
            rows.append({"main_direction": name, "wobble_deg": sd, "over45_pct": p["mean"], "ci": p["ci"],
                         "redo_low": s5[i]["low"], "redo_high": s5[i]["high"], "days100000_pct": float(big[i])})
            i += 1
    out["main"] = rows
    write_csv(RES / "over45_by_main_direction.csv", rows)

    # ---- 北の両側に読みがある日と、ない日 ----
    out["crossing"], out["off_size"] = [], []
    for sd in SDS:
        h = reads(f, sd)
        d = off(h)
        c = (h.min(1) < 90) & (h.max(1) > 270)
        out["crossing"].append({"wobble_deg": sd, "days_both_sides_pct": 100 * float(c.mean()),
                                "over45_in_those_pct": 100 * float((d[c] > LINE).mean()),
                                "other_days": int((~c).sum()), "over45_in_others_days": int((d[~c] > LINE).sum())})
        q = np.quantile(d, [0.5, 0.9], method="inverted_cdf")
        out["off_size"].append({"wobble_deg": sd, "mean": float(d.mean()), "q50": float(q[0]), "q90": float(q[1]),
                                "within1_pct": 100 * float((d <= 1).mean())})

    # ---- 決まりを1つ変える ----
    var = []

    def add(name, fn):
        r = {"changed": name}
        for pname, m in PLACES:
            for sd in SDS:
                r[f"{ {'でたらめ': 'any', '北が主': 'north', '南が主': 'south'}[pname]}_{sd}"] = 100 * float(np.mean(fn(sd, m)))
        var.append(r)

    add("主な置き方", lambda sd, m: off(reads(f, sd, m)) > LINE)
    for ln in (22.5, 90):
        add(f"外れの線{ln:g}度", lambda sd, m: off(reads(f, sd, m)) > ln)
    for n in (6, 144):
        add(f"1日{n}回読む", lambda sd, m: off(reads(f, sd, m, n)) > LINE)
    for kp, t in ((30, "30分"), (360, "6時間")):
        g = field(keep=kp)
        add(f"ゆれが{t}で薄れる", lambda sd, m: off(reads(g, sd, m)) > LINE)
    add("−180〜180の数で書く", lambda sd, m: off_signed(reads(f, sd, m)) > LINE)
    out["variants"] = var
    write_csv(RES / "variants.csv", var)

    # ---- 主な向きを10度おきに動かす ----
    sweep = []
    for a in range(0, 360, 10):
        r = {"main_direction_deg": a}
        for sd in SDS:
            r[f"over45_pct_wobble{sd}"] = 100 * float(np.mean(off(reads(f, sd, float(a))) > LINE))
        sweep.append(r)
    out["sweep"] = sweep
    write_csv(DATA / "main_direction_sweep.csv", sweep)

    # ---- 1回ずつ足す別の作り（始めの1,000日） ----
    h = reads(f, 40)[:1000]
    hand = np.array([near_side((sum(float(v) for v in r) / LOOKS) % 360, by_hand(r)) for r in h])
    out["by_hand"] = {"days": 1000, "largest_gap_below_1e_9": bool(np.abs(hand - off(h)).max() < 1e-9)}

    # ---- 図1：北が主な1日 ----
    h = reads(f, 40, 0.0)
    d = off(h)
    day = int(np.argmin(np.abs(d - np.median(d))))
    num, (arr, length) = float(h[day].mean()), add_arrows(h[day])
    out["picture_day"] = {"day": day + 1, "number_mean": num, "arrow_mean": float(arr), "off": float(d[day]),
                          "median_off_north": float(np.median(d)), "reads_below_180": int((h[day] < 180).sum())}
    write_csv(DATA / "picture_day_reads.csv", [{"hour": j + 0.5, "direction_deg": float(v)} for j, v in enumerate(h[day])])
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    compass(ax)
    k = np.deg2rad(h[day])
    ax.plot(np.sin(k), np.cos(k), "o", color=LIGHT, mec=INK, mew=0.5, ms=9, label="1回ずつの読み（24回）")
    arrow(ax, float(arr), 0.85, GREEN, f"矢印を足した平均（{r4(arr):.1f}度）")
    arrow(ax, num, 0.85, PURPLE, f"度の数のままの平均（{r4(num):.1f}度）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, 0.02))
    ax.set_title("北が主な日の1日：数の平均は、読みのない側を指した")
    save(fig, "a3945_one_north_day.png", SRC + "。北が主な2万日（ゆれ40度）から、外れが真ん中の値にいちばん近い日を選んだ。\n矢印は風の来る向き（長さに意味はない）", y=-0.06)

    # ---- 図2：主な向きごとの棒 ----
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    for j, (ax, (name, _)) in enumerate(zip(axes, PLACES)):
        rr = rows[3 * j:3 * j + 3]
        v = [r["over45_pct"] for r in rr]
        ax.bar(range(3), v, color=BLUE, width=0.6, label="45度より外れた日（2万日）")
        ax.errorbar(range(3), v, yerr=[r["ci"] for r in rr], fmt="none", ecolor=INK, capsize=3, lw=1, label="±1.96×標準誤差")
        for x, y in enumerate(v):
            ax.text(x, y + 2.5, f"{round_half_up(y, 2):.2f}%", ha="center", fontsize=9.5)
        ax.set_xticks(range(3), [f"ゆれ\n{s}度" for s in SDS])
        ax.set_title({"でたらめ": "主な向きがでたらめ", "北が主": "北が主な日だけ", "南が主": "南が主な日だけ"}[name], fontsize=12)
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("45度より外れた日の割合（%）")
    axes[2].legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a3945_by_main_direction.png", SRC + "。1日24回の読み")

    # ---- 図3：主な向きを動かす ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = [r["main_direction_deg"] for r in sweep] + [360]
    for sd, ls in zip(SDS, ("-", "--", ":")):
        y = [r[f"over45_pct_wobble{sd}"] for r in sweep]
        ax.plot(x, y + y[:1], ls, color=BLUE, lw=2, label=f"ゆれ{sd}度")
    ax.set_xticks(range(0, 361, 45), ["0\n北", "45", "90\n東", "135", "180\n南", "225", "270\n西", "315", "360\n北"])
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 105)
    ax.set_xlabel("その日の主な向き（度）")
    ax.set_ylabel("45度より外れた日の割合（%）")
    ax.legend(frameon=False, loc="upper center")
    ax.set_title("数のままの平均が外れるのは、北の近くが主な日に集まる")
    save(fig, "a3945_direction_sweep.png", SRC + "。主な向きを10度おきに置き、それぞれ2万日", y=-0.04)

    with open(RES / "a3945_main.json", "w", encoding="utf-8") as g:
        json.dump(clean(out), g, ensure_ascii=False, indent=1)
    print(json.dumps(clean({k: v for k, v in out.items() if k != "field_check"}), ensure_ascii=False, indent=None))


if __name__ == "__main__":
    main()
