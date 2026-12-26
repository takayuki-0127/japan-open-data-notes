"""3768 真ん中から一度に放した葉が着く時刻の開きは、25m先では何秒で、200m先では何分に広がるか

共通の場（場の種3765）の葉をそのまま使う。場面だけの乱数は引かない。
開き＝着く時刻の90%点−10%点（分位点は補間しない）。止まらない場（止まる割合0、種は同じ）と並べる。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, FIELD_EXPECTED, RELEASES, MARKS, LEAVES, q_inv, band, round_half_up,
                    RES, DATA, FIELD_SEED, save, BLUE, ORANGE, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空の小川と葉（乱数の種 3765）"
NAME = {"center": "真ん中", "bank": "岸から30cm", "random": "でたらめな所"}
COL = {"center": BLUE, "bank": ORANGE, "random": GREEN}
I25, I50, I200, I400 = 0, 1, 3, 4


# ---- 決まりを変えた場・作り直し・刻み ----
RULES = [("ゆれ半分", dict(sway=0.045)), ("ゆれ2倍", dict(sway=0.18)), ("真ん中が平らな流れ", dict(shape=4)),
         ("止まる割合2倍", dict(catch=0.04)), ("止まる時間2倍", dict(rest=120.0)), ("止まらない", dict(catch=0.0))]


def b4(stat, n):
    """値と、散らばりの幅（下・上）。小数4桁に四捨五入"""
    return [round_half_up(v, 4) for v in band(stat, n)]


def r4(v):
    return round_half_up(v, 4)


def d1(v, nd=1):
    """図の数字：四捨五入して書く"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as fh:
        assert {len(r) for r in csv.reader(fh)} == {len(head)}, path


def check(got):
    g = rounded(got)
    out = {"expected": FIELD_EXPECTED, "got": g, "all_equal": g == FIELD_EXPECTED}
    assert out["all_equal"]
    return out


def err(ax, x, v, **kw):
    """幅の細い線（INK）"""
    ax.errorbar(x, v[0], yerr=[[max(v[0] - v[1], 0)], [max(v[2] - v[0], 0)]], color=INK, lw=0.9, capsize=2.5, fmt="none", zorder=5, **kw)


def width(t):
    return q_inv(t, 0.9) - q_inv(t, 0.1)


def spreads(t):
    """長さごとの開き（秒）と、200m÷25m（倍）"""
    return [b4(lambda s: width(t[i, s]), LEAVES) for i in range(len(MARKS))], b4(lambda s: width(t[I200, s]) / width(t[I25, s]), LEAVES)


def main():
    t0 = time.time()
    f = field(); c = f["center"]
    w = {k: spreads(f[k]["time"]) for k in RELEASES}
    free = field(which=("center",), catch=0.0)["center"]["time"]; wf = spreads(free)
    out = {"field_check": check(field_check(f)), "ratio_200_25": {k: w[k][1] for k in RELEASES} | {"center_no_stop": wf[1]},
           "stop_share_of_spread_pct": {f"{L}m": b4(lambda s: 100 * (1 - width(free[i, s]) / width(c["time"][i, s])), LEAVES)
                                        for i, L in enumerate(MARKS)},
           "center_ratio_200_50": b4(lambda s: width(c["time"][I200, s]) / width(c["time"][I50, s]), LEAVES),
           "center_ratio_400_200": b4(lambda s: width(c["time"][I400, s]) / width(c["time"][I200, s]), LEAVES)}
    rows = []
    for i, L in enumerate(MARKS):
        t, hit = c["time"][i], c["caught"][i]; q = [q_inv(t, p) for p in (0.1, 0.5, 0.9)]; late = t >= q[2]
        rows.append([L, *w["center"][0][i], *map(r4, q), *wf[0][i], *b4(lambda s: width(t[s]) - width(free[i, s]), LEAVES),
                     r4(100 * hit.mean()), r4(width(t[~hit])), r4(100 * hit[late].mean()), r4(q_inv(free[i], 0.1)), r4(q_inv(free[i], 0.9))])
    head = ["length_m", "spread_sec", "spread_low", "spread_high", "p10_sec", "median_sec", "p90_sec", "no_stop_spread_sec", "no_stop_low",
            "no_stop_high", "difference_sec", "difference_low", "difference_high", "caught_pct", "never_caught_spread_sec", "caught_in_slowest_tenth_pct",
            "no_stop_p10_sec", "no_stop_p90_sec"]
    write_csv(RES / "center_by_length.csv", head, rows)
    out["center"] = {f"{r[0]}m": dict(zip(head[1:], r[1:])) for r in rows}
    write_csv(RES / "by_release.csv", ["release", "length_m", "spread_sec", "band_low", "band_high"],
              [[NAME[k], L, *w[k][0][i]] for k in RELEASES for i, L in enumerate(MARKS)])
    print("main", round(time.time() - t0, 1), flush=True)

    vh = ["rule", *(f"spread_{L}m_sec" for L in MARKS), "ratio_200_25", "ratio_low", "ratio_high"]
    line = lambda nm, z: [nm, *(v[0] for v in z[0]), *z[1]]
    var = [line("主な場", w["center"])]
    for nm, kw in RULES + [("刻み0.5秒", dict(dt=0.5)), ("刻み0.125秒", dict(dt=0.125))]:
        var.append(line(nm, wf if nm == "止まらない" else spreads(field(which=("center",), **kw)["center"]["time"])))
        print(nm, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "rules.csv", vh, var)
    re = []
    for i in range(1, 6):
        s = 376500 + i
        a, b = (spreads(field(s, which=("center",), **kw)["center"]["time"]) for kw in ({}, dict(catch=0.0)))
        re.append([s, *(v[0] for v in a[0]), a[1][0], *(v[0] for v in b[0])])
        print("remake", i, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "remake.csv", ["seed", *(f"spread_{L}m_sec" for L in MARKS), "ratio_200_25", *(f"no_stop_{L}m_sec" for L in MARKS)], re)
    z = np.array(re)
    out["remake_range"] = {"spread": {f"{L}m": [float(z[:, 1 + i].min()), float(z[:, 1 + i].max())] for i, L in enumerate(MARKS)},
                           "ratio_200_25": [float(z[:, 6].min()), float(z[:, 6].max())],
                           "no_stop": {f"{L}m": [float(z[:, 7 + i].min()), float(z[:, 7 + i].max())] for i, L in enumerate(MARKS)}}

    # ---- 図1：着く時刻の散らばり ----
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 6.6), sharex=True); hr = []
    bins = np.arange(0, 901, 10.0)
    for ax, i in zip(axes, (0, 2, 3)):
        t = c["time"][i]; h = np.histogram(np.minimum(t, 899.9), bins)[0]; p = 100 * h / LEAVES
        hr += [[MARKS[i], int(bins[j]), int(bins[j + 1]), int(h[j])] for j in range(len(h))]
        lo, hi = q_inv(t, 0.1), q_inv(t, 0.9)
        ax.axvspan(lo, hi, color=GRAY, alpha=0.3, lw=0, label="開き（10%点から90%点まで）")
        ax.bar(bins[:-1], p, 10, align="edge", color=BLUE, label="真ん中から放した葉")
        ax.set_title(f"{MARKS[i]}m先：開き {d1(hi - lo)}秒", fontsize=11, loc="left"); ax.set_ylabel("葉の割合（%）")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right"); axes[0].set_xlim(0, 900)
    axes[-1].set_xlabel("放してから着くまで（秒、10秒ごと。900秒より後は右端に入れた）")
    write_csv(DATA / "arrival_hist.csv", ["length_m", "from_sec", "to_sec", "leaves"], hr)
    fig.tight_layout()
    save(fig, "a3768_arrivals.png", SRC + "。2万枚。縦の目盛りは図ごとに違う")

    # ---- 図2：止まる場と止まらない場 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); x = np.arange(len(MARKS))
    ax.bar(x - 0.2, [v[0] for v in w["center"][0]], 0.38, color=BLUE, label="主な場（岸で止まることがある）")
    ax.bar(x + 0.2, [v[0] for v in wf[0]], 0.38, facecolor="white", edgecolor=BLUE, lw=1.4, label="止まらない場")
    for i in range(len(MARKS)):
        for dx, v in ((-0.2, w["center"][0][i]), (0.2, wf[0][i])):
            err(ax, i + dx, v); ax.text(i + dx, v[2] + 8, f"{d1(v[0])}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{L}m" for L in MARKS]); ax.set_ylim(0, 660); ax.set_xlabel("流す長さ"); ax.set_ylabel("着く時刻の開き（秒）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("止まる葉がなくても開きは延び、止まる葉があるとさらに延びる")
    save(fig, "a3768_stop_or_not.png", SRC + "。真ん中から2万枚。細い線は散らばりの幅")

    # ---- 図3：決まりを変える ----
    k = var[:7]; fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True); y = np.arange(7)[::-1]
    for ax, col, L, m in ((axes[0], 1, 25, 30), (axes[1], 4, 200, 620)):
        for yi, r in zip(y, k):
            ax.plot(r[col], yi, "o", color=BLUE, ms=10 if yi == 6 else 5.5); ax.text(r[col] + m * 0.03, yi, f"{d1(r[col])}秒", fontsize=9, va="center")
        ax.set_xlim(0, m); ax.set_title(f"{L}m先での開き", fontsize=12); ax.set_xlabel("秒（左右の図で目盛りが違う）")
    axes[0].set_yticks(y); axes[0].set_yticklabels([r[0] for r in k])
    fig.suptitle("決まりを変えると、25mも200mも大きく動く（大きい点が主な場）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3768_rules.png", SRC + "。真ん中から放した葉。1か所だけ決まりを変えた")

    (RES / "a3768_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
