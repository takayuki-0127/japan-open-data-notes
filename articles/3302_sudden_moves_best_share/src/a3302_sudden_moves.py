"""3302 外から±10の急な動きが平均100刻みに1回入る装置で、狙いの±1の中にいる時間がいちばん長いのは、
差の5%・15%・30%のどれで、何%の時間なのか？（遅れて効くつまみ）

始めの値とつまみは40（狙いどおり）。急な動きは、つまみを回さなければずれたまま続く。測りのぶれは入れない。
1,100刻み・4,000回を流し、101〜1,100刻み目で数える。場面の種は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (steer, inside, overshoot, make_noise, make_jumps, mean_band, round_half_up, field_check, rounded, FIELD_EXPECTED,
                    AIM, LONG, LONG_RUNS, RES, DATA, save, BLUE, ORANGE, GREEN, LIGHT, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3302。乱数の種 3297）"
SHARES, COLORS = (.05, .15, .3), {.05: GREEN, .15: BLUE, .3: ORANGE}
REMAKE = range(329701, 329706)


def stay_in(jumps, share, noise=None, near=1.0, **k):
    """中にいる時間［回］（%）"""
    return 100 * inside(steer(noise, jumps=jumps, start=AIM, share=share, **k)["value"], near=near)


def three(case, jumps, **k):
    """3つの割合の中にいる時間と、いちばん長い割合・2番目との差（同じ回で対にした幅）"""
    a = {s: stay_in(jumps, s, **k) for s in SHARES}; order = sorted(SHARES, key=lambda s: -a[s].mean())
    return {"case": case, **{f"share{round(100 * s):02d}": list(mean_band(a[s])) for s in SHARES}, "longest_share_pct": round(100 * order[0]),
            "ahead_of_second": list(mean_band(a[order[0]] - a[order[1]]))}


def one_move(share, delay=3, size=10.0):
    """1回だけの急な動き（ぶれなし）。±1の外にいる刻みの数と、戻るときの反対側への行き過ぎ"""
    x = np.zeros((600, 1)); x[0] = size; v = steer(jumps=x, start=AIM, share=share, delay=delay)["value"][:, 0] - AIM
    return int((np.abs(v) > 1 + 1e-9).sum()), float(max(0, -v.min()))


def lab(v):
    return f"{round_half_up(v, 4):.4f}%"


def wcsv(p, rows):
    flat = [{a: b for k, v in r.items() for a, b in (((k, v[0]), (k + "_low", v[1]), (k + "_high", v[2])) if isinstance(v, list) else ((k, v),))} for r in rows]
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, flat[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows(flat)


def main():
    g = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": g, "all_equal": g == FIELD_EXPECTED}}
    j = make_jumps()
    # ---- 主な比べ ----
    a = {s: stay_in(j, s) for s in SHARES}
    out["main"] = {f"share{round(100 * s):02d}": list(mean_band(a[s])) for s in SHARES}
    out["main"]["diff_15_05"] = list(mean_band(a[.15] - a[.05])); out["main"]["diff_15_30"] = list(mean_band(a[.15] - a[.3]))
    ends = {s: steer(jumps=j, start=AIM, share=s)["knob"] for s in SHARES}
    out["knob_touches_end_pct"] = {f"share{round(100 * s):02d}": float(100 * ((k <= 0) | (k >= 100)).any(0).mean()) for s, k in ends.items()}; del ends
    # ---- 1%きざみ ----
    rows = []
    for p in range(1, 31):
        n, o = one_move(p / 100); rows.append({"share_pct": p, "inside": list(mean_band(stay_in(j, p / 100))), "one_move_outside_ticks": n, "one_move_over": o})
    out["by_share"] = rows; wcsv(RES / "by_share.csv", rows)
    out["best_of_1pct_steps"] = max(rows, key=lambda r: r["inside"][0])
    # ---- 遅れごと ----
    out["by_delay"] = [{"delay": d, **three(f"遅れ{d}", j, delay=d)} for d in range(7)]; wcsv(RES / "by_delay.csv", out["by_delay"])
    out["one_move"] = [{"delay": d, "share_pct": round(100 * s), "outside_ticks": one_move(s, d)[0], "over": one_move(s, d)[1]} for d in (0, 3, 6) for s in SHARES]
    # ---- 動き方・装置を変える ----
    rows = [three("主な場", j)]
    rows += [three(f"1刻みに起きる割合{100 * r:g}%", make_jumps(rate=r)) for r in (.002, .005, .02, .05)]
    rows += [three(f"動きの大きさ±{s}", j * s / 10) for s in (2, 5)]
    rows += [three(f"中とする幅±{n:g}", j, near=n) for n in (.5, 2, 3)]
    rows.append(three("測りのぶれ1も足す", j, noise=make_noise(ticks=LONG, runs=LONG_RUNS)))
    rows.append(three("動きの合計に端を置かない", make_jumps(most=None)))
    rows += [three(f"値の近づく速さ{100 * s:g}%", j, speed=s) for s in (.1, .2, 1)]
    rows.append(three("その刻みの値だけがはねる", j, stay=False))
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    out["never_turned"] = {"moves_stay": list(mean_band(stay_in(j, 0))), "one_tick_moves": list(mean_band(stay_in(j, 0, stay=False)))}
    out["remake"] = [{"seed": s, **three("作り直し", make_jumps(s))} for s in REMAKE]
    with open(RES / "a3302_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    x = np.zeros((61, 1)); x[0] = 10; P = {s: steer(jumps=x, start=AIM, share=s)["value"][:, 0] for s in SHARES}
    wcsv(DATA / "after_one_move.csv", [{"tick": t, **{f"share{round(100 * s):02d}": float(P[s][t]) for s in SHARES}} for t in range(61)])

    # ---- 図1：遅れごとの3つの割合 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.6), sharey=True)
    for ax, d in zip(axes, (0, 3, 6)):
        r = out["by_delay"][d]
        for i, s in enumerate(SHARES):
            m, lo, hi = r[f"share{round(100 * s):02d}"]; ax.bar(i, m, .62, color=COLORS[s], label=f"差の{round(100 * s)}%ずつ"); ax.errorbar(i, m, [[m - lo], [hi - m]], color=INK, lw=1, capsize=3)
            ax.text(i, m + 2.5, lab(m), ha="center", fontsize=9.5)
        ax.set_title(f"遅れ{d}刻み", fontsize=12); ax.set_xticks(range(3)); ax.set_xticklabels(["5%", "15%", "30%"]); ax.set_xlabel("1回に回す割合（差の何%）"); ax.set_ylim(0, 105)
    axes[0].set_ylabel("狙いの±1の中にいる時間（%）"); fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, .955), ncol=3)
    fig.suptitle("急な動きが続く場で、いちばん長く中にいる割合は遅れで変わる", fontsize=12.5, y=1.0); fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "a3302_by_delay.png", SRC + "。101〜1,100刻み目、4,000回の平均と95%の幅")

    # ---- 図2：1%きざみ ----
    fig, ax = plt.subplots(figsize=(9, 4.7)); R = out["by_share"]
    ax.plot([r["share_pct"] for r in R], [r["inside"][0] for r in R], "-o", color=INK, mfc="white", ms=5, lw=1, label="ほかの割合（1%きざみ）")
    for s in SHARES:
        m = out["main"][f"share{round(100 * s):02d}"][0]; ax.plot([100 * s], [m], "o", color=COLORS[s], ms=10, label=f"差の{round(100 * s)}%ずつ")
    b = out["best_of_1pct_steps"]; ax.annotate(f"{b['share_pct']}%で{lab(b['inside'][0])}", (b["share_pct"], b["inside"][0]), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=10)
    ax.set_xlim(0, 31); ax.set_ylim(0, 100); ax.set_xlabel("1回に回す割合（差の何%）"); ax.set_ylabel("狙いの±1の中にいる時間（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("遅れ3刻みで、回す割合を1%きざみで変えたとき", fontsize=12.5); save(fig, "a3302_by_share.png", SRC + "。101〜1,100刻み目、4,000回の平均")

    # ---- 図3：1回の急な動きの後 ----
    fig, ax = plt.subplots(figsize=(9, 4.7)); ax.axhspan(39, 41, color=LIGHT, alpha=.55, lw=0, label="狙いの±1"); ax.axhline(AIM, color=INK, ls=":", lw=1)
    for s in SHARES:
        ax.plot(P[s], color=COLORS[s], lw=2, label=f"差の{round(100 * s)}%ずつ（外に{one_move(s)[0]}刻み）")
    ax.set_xlim(0, 60); ax.set_xlabel("急な動きの始まりからの刻み"); ax.set_ylabel("値"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("＋10の急な動きが1回だけ起きた後の、値の戻り方（遅れ3刻み）", fontsize=12.5); save(fig, "a3302_after_one_move.png", "出典：作成者が置いた架空のデータ（記事3302）。測りのぶれなし、動きは続く。縦軸は0からではない")


if __name__ == "__main__":
    main()
