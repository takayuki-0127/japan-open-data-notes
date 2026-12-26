"""3767 でたらめな所から10・30・100枚を流し、100m先に最初に着いた1枚の速さは、本当の平均より何%速いか

場面の種3767で、でたらめな所から10万枚を流し、番号の順に10・30・100枚ずつの回に分ける。
1着の速さ＝100m÷その葉の時間。回ごとに出して平均する。全部の葉を待った「葉の速さ」は 100m÷時間の平均。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, rounded, FIELD_EXPECTED, drift, starts, speed_pct, mean_flow, flow, band, round_half_up,
                    RES, DATA, save, GREEN, INK)

SEED = 3767
N = 100000
GROUPS = (1, 3, 10, 30, 100, 1000)
SRC = "出典：作成者が置いた架空の小川と葉（乱数の種 3767）"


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


def race(seed=SEED, **kw):
    y = starts("random", N, seed); d = drift(y, [seed, 1], (100,), **kw)
    return y, d["time"][0], d["caught"][0]


def firsts(t, g):
    """g 枚ずつの回の、1着の葉の番号"""
    m = N // g
    return np.arange(m) * g + t[:m * g].reshape(m, g).argmin(axis=1)


def summary(y, t, caught, shape=2):
    mu = mean_flow(shape); res = {}
    for g in GROUPS:
        w = firsts(t, g); x = 100 * (100 / t[w] / mu - 1)
        res[g] = {"races": len(w), "over_pct": b4(lambda s: x[s].mean(), len(x)),
                  "by_mean_time_pct": b4(lambda s: speed_pct(t[w][s], 100, shape) - 100, len(x)),
                  "by_median_time_pct": b4(lambda s: 100 * 100 / np.median(t[w][s]) / mu - 100, len(x)), "races_slower_than_mean": int((x < 0).sum()),
                  "winner_caught": int(caught[w].sum()), "winner_start_from_center_m": r4(np.abs(y[w]).mean()),
                  "winner_started_within_50cm_pct": r4(100 * (np.abs(y[w]) < 0.5).mean())}
    res["all"] = {"over_pct": b4(lambda s: speed_pct(t[s], 100, shape) - 100, N),
                  "leaf_by_leaf_over_pct": b4(lambda s: 100 * (100 / t[s]).mean() / mu - 100, N),
                  "median_time_over_pct": b4(lambda s: 100 * 100 / np.median(t[s]) / mu - 100, N)}
    return res


def limit(shape=2):
    """上限：ずっと真ん中を流れた葉の速さが、本当の平均より何%速いか（式）"""
    return r4(100 * (flow(0.0, shape=shape) / mean_flow(shape) - 1))


def main():
    t0 = time.time()
    y, t, caught = race()
    m = summary(y, t, caught)
    out = {"field_check": check(field_check()), "main": {str(k): v for k, v in m.items()}, "limit_pct": limit(), "limit_flat_flow_pct": limit(4)}
    hist = {}
    for g in (10, 30, 100):
        x = 100 * (100 / t[firsts(t, g)] / mean_flow() - 1); hist[g] = x
        out["main"][str(g)] |= {"p10": r4(np.quantile(x, .1, method="inverted_cdf")), "p90": r4(np.quantile(x, .9, method="inverted_cdf")),
                                "min": r4(x.min()), "max": r4(x.max())}
    write_csv(RES / "by_leaves.csv", ["leaves", "races", "over_pct", "band_low", "band_high", "races_slower_than_mean", "winner_caught",
                                      "winner_start_from_center_m", "winner_started_within_50cm_pct"],
              [[g, m[g]["races"], *m[g]["over_pct"], m[g]["races_slower_than_mean"], m[g]["winner_caught"],
                m[g]["winner_start_from_center_m"], m[g]["winner_started_within_50cm_pct"]] for g in GROUPS])
    print("main", round(time.time() - t0, 1), flush=True)

    head = ["rule", "limit_pct", "first_of_10_pct", "first_of_30_pct", "first_of_100_pct", "all_leaves_pct", "winner_caught_10", "winner_caught_30", "winner_caught_100",
            "all_leaf_by_leaf_pct", "all_median_time_pct", "first_of_10_by_mean_time_pct", "first_of_10_by_median_time_pct"]
    line = lambda nm, r, lim: [nm, lim, *(r[g]["over_pct"][0] for g in (10, 30, 100)), r["all"]["over_pct"][0], *(r[g]["winner_caught"] for g in (10, 30, 100)),
                               r["all"]["leaf_by_leaf_over_pct"][0], r["all"]["median_time_over_pct"][0], r[10]["by_mean_time_pct"][0], r[10]["by_median_time_pct"][0]]
    rows = [line("主な場", m, limit())]
    for nm, kw in RULES + [("刻み0.5秒", dict(dt=0.5)), ("刻み0.125秒", dict(dt=0.125)), ("刻み0.0625秒", dict(dt=0.0625))]:
        sh = kw.get("shape", 2); rows.append(line(nm, summary(*race(**kw), sh), limit(sh)))
        print(nm, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "rules.csv", head, rows)
    re = []
    for i in range(1, 6):
        r = summary(*race(SEED * 100 + i))
        re.append([SEED * 100 + i, *(r[g]["over_pct"][0] for g in (10, 30, 100)), r["all"]["over_pct"][0],
                   *(r[g]["winner_caught"] for g in (10, 30, 100)), *(r[g]["races_slower_than_mean"] for g in (10, 30, 100)),
                   r["all"]["leaf_by_leaf_over_pct"][0], r["all"]["median_time_over_pct"][0]])
        print("remake", i, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "remake.csv", ["seed", "first_of_10_pct", "first_of_30_pct", "first_of_100_pct", "all_leaves_pct", "winner_caught_10",
                                   "winner_caught_30", "winner_caught_100", "slower_races_10", "slower_races_30", "slower_races_100",
                                   "all_leaf_by_leaf_pct", "all_median_time_pct"], re)
    a = np.array(re)
    out["remake"] = {"range": {k: [float(a[:, c].min()), float(a[:, c].max())] for c, k in ((1, "10"), (2, "30"), (3, "100"), (4, "all"), (11, "all_leaf_by_leaf"), (12, "all_median_time"))},
                     "races_total": {str(g): 5 * (N // g) for g in (10, 30, 100)},
                     "winner_caught_total": {k: int(a[:, c].sum()) for c, k in ((5, "10"), (6, "30"), (7, "100"))},
                     "slower_races_total": {k: int(a[:, c].sum()) for c, k in ((8, "10"), (9, "30"), (10, "100"))}}

    # ---- 図1：3つの読み方で、1着と全部の葉 ----
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    ways = [("over_pct", "leaf_by_leaf_over_pct"), ("by_mean_time_pct", "over_pct"), ("by_median_time_pct", "median_time_over_pct")]
    for i, (a, z) in enumerate(ways):
        for j, g in enumerate((10, 30, 100, "all")):
            v = m[g][z if g == "all" else a]; x = i + (j - 1.5) * 0.22
            sty = dict(facecolor="white", edgecolor=GREEN, lw=1.4) if g == "all" else dict(color=GREEN)
            ax.bar(x, v[0], 0.2, label={0: "1着の葉（左から10枚・30枚・100枚）", 3: "10万枚の全部の葉"}.get(j) if i == 0 else None, **sty)
            err(ax, x, v); first = g != "all"
            ax.text(x, v[0] - 3.6 if first else (v[0] + 1 if v[0] > 0 else v[0] - 3.6), ("+" if v[0] > 0 else "−") + d1(abs(v[0])),
                    ha="center", fontsize=9, color="white" if first else INK)
    ax.axhline(0, color=INK, lw=1); ax.axhline(limit(), color=INK, ls=":", lw=1.3, label="上限：真ん中の流れの速さ（式、+38.4615%）", zorder=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1枚ごとの速さの平均\n（1着の主な読み方）", "100m÷時間の平均\n（葉の速さ）", "100m÷時間の真ん中の値"])
    ax.set_ylim(-26, 66); ax.set_ylabel("川の表の速さの平均とのずれ（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1着はどの読み方でも速い。全部の葉は、読み方で向きが変わる")
    save(fig, "a3767_first_and_all.png", SRC + "。10万枚を番号の順に分けた。細い線は散らばりの幅")

    # ---- 図2：1回ごとの1着の速さ ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    bins = np.arange(-8, 42.1, 2); hr = []
    for ax, g in zip(axes, (10, 30, 100)):
        h = np.histogram(np.maximum(hist[g], -7.9), bins)[0]; assert h.sum() == len(hist[g]); p = 100 * h / h.sum()
        hr += [[g, bins[i], bins[i + 1], int(h[i])] for i in range(len(h))]
        ax.bar(bins[:-1], p, 2, align="edge", color=GREEN, edgecolor="white", lw=0.5, label="1着の葉")
        ax.axvline(0, color=INK, lw=1, label="川の表の速さの平均"); ax.axvline(limit(), color=INK, ls=":", lw=1.3, label="上限（式）")
        ax.set_title(f"{g}枚ずつ（{len(hist[g]):,}回）", fontsize=11); ax.set_xlabel("1着の葉の速さのずれ（%）"); ax.set_xlim(-8, 42)
    axes[0].set_ylabel("回の割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.18, 1.0))
    write_csv(DATA / "first_leaf_hist.csv", ["leaves", "from_pct", "to_pct", "races"], hr)
    fig.suptitle("枚数がふえるほど、1着の速さは上限のすぐ下に集まる", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3767_each_race.png", SRC + "。−8%より遅い回は左端に入れた")

    # ---- 図3：決まりを変える ----
    fig, ax = plt.subplots(figsize=(9.2, 4.6)); k = rows[:7]
    for i, r in enumerate(k):
        big = i == 0
        for c, mk, dx in ((2, "o", -0.22), (3, "s", 0), (4, "^", 0.22)):
            ax.plot(i + dx, r[c], mk, color=GREEN, ms=9 if big else 5.5, label=f"{ {2: 10, 3: 30, 4: 100}[c]}枚の1着" if big else None)
        ax.plot(i, r[5], "D", mfc="white", mec=GREEN, ms=8 if big else 5.5, label="全部の葉（100m÷時間の平均）" if big else None)
        ax.plot([i - 0.4, i + 0.4], [r[1]] * 2, ":", color=INK, lw=1.4, label="上限（式）" if big else None)
        ax.text(i, r[5] - (6.5 if big else 5.5), f"−{d1(-r[5])}", ha="center", fontsize=8.5); ax.text(i - 0.3, r[2] - 5, f"+{d1(r[2])}", ha="center", fontsize=8.5)
    ax.axhline(0, color=INK, lw=1); ax.set_ylim(-38, 66); ax.set_xticks(range(7))
    ax.set_xticklabels([r[0].replace("真ん中が平らな流れ", "真ん中が\n平らな流れ").replace("止まる割合", "止まる割合\n").replace("止まる時間", "止まる時間\n") for r in k], fontsize=9.5)
    ax.set_ylabel("川の表の速さの平均とのずれ（%）"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
    ax.set_title("この7通りの決まりでは、1着は速く、100m÷時間の平均では全部の葉が遅い")
    save(fig, "a3767_rules.png", SRC + "。大きい印が主な場。数字は10枚の1着と、全部の葉")

    (RES / "a3767_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
