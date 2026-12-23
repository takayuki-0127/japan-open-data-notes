"""3304 遅れ3刻みの装置で、差が2より小さければ触らない決まりにすると、300刻みで回す回数は何分の1になり、
落ち着いた後の揺れは増えるのか、減るのか？（遅れて効くつまみ）

差の15%ずつ、測りのぶれ1。見た差の大きさが2より小さければ回さない（ちょうど2は回す）。
回数は始めの近づく間も入れた300刻みの全部で数える。揺れは101刻み目から。場面の種は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (steer, sway, sway_band, sway_ratio, mean_band, ratio_band, make_noise, make_jumps, sway_by_rule, edge_share, round_half_up,
                    field_check, rounded, FIELD_EXPECTED, AIM, CALM, LONG, LONG_RUNS, RES, DATA, save, BLUE, PURPLE, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3304。乱数の種 3297）"
REMAKE = range(329701, 329706)


def small(noise, line=0.0, **k):
    """回ごとの、離れの2乗の平均・回した回数（全部）・101刻み目からの回数・狙いからの平均の外れ"""
    R = steer(noise, line=line, **k); m = R["moved"]
    return sway(R["value"]), m.sum(0), m[CALM - 1:].sum(0), R["value"][CALM:].mean(0) - AIM


def pair(noise, line=2.0, base=None, **k):
    """線なし（毎刻み回す）と、線を置いた決まりを、同じ回で比べる。stay_off_pct は、揺れの2乗のうち、その回の平均が狙いから外れている分（%）"""
    A = small(noise, **k) if base is None else base; B = small(noise, line, **k)
    return {"line": line, "turns_none": list(mean_band(A[1])), "turns": list(mean_band(B[1])), "one_nth": list(ratio_band(A[1], B[1])), "turns_from_101": list(mean_band(B[2])),
            "sway_none": list(sway_band(A[0])), "sway": list(sway_band(B[0])), "sway_times": list(sway_ratio(B[0], A[0])), "mean_off": list(mean_band(B[3])), "stay_off_pct": float(100 * (B[3] ** 2).mean() / B[0].mean())}


def lab(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def wcsv(p, rows):
    flat = [{a: b for k, v in r.items() for a, b in (((k, v[0]), (k + "_low", v[1]), (k + "_high", v[2])) if isinstance(v, list) else ((k, v),))} for r in rows]
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, flat[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows(flat)


def main():
    g = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": g, "all_equal": g == FIELD_EXPECTED}}
    z = make_noise(); base = small(z)
    # ---- 線の幅 ----
    rows = [pair(z, L, base) for L in (.5, 1, 1.5, 2, 2.5, 3, 4)]; out["by_line"] = rows; out["main"] = rows[3]; wcsv(RES / "by_line.csv", rows)
    # ---- 遅れ×回す割合 ----
    rows = []
    for d in (0, 3, 6):
        for s in (.05, .15, .3, .5, 1):
            if s < edge_share(d):
                rows.append({"delay": d, "share_pct": round(100 * s), "rule_sway_none": sway_by_rule(s, d), **pair(z, share=s, delay=d)})
    out["by_delay_share"] = rows; wcsv(RES / "by_delay_share.csv", rows); out["edge_share"] = {f"delay{d}": edge_share(d) for d in (0, 3, 6)}
    # ---- 測りのぶれ・ほかの置き方 ----
    rows = [{"case": f"測りのぶれ{s:g}", **pair(s * z)} for s in (.25, .5, .75, 1, 1.5, 2)]
    rows.append({"case": "前の刻みと似るぶれ", **pair(make_noise(shape="alike"))}); rows.append({"case": "均しいぶれ", **pair(make_noise(shape="flat"))})
    j, y = make_jumps(), make_noise(ticks=LONG, runs=LONG_RUNS); rows.append({"case": "急な動きもある場（1,100刻み・4,000回）", **pair(y, jumps=j, start=AIM)}); del j, y
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    v = steer(line=2.0, ticks=3000); out["no_noise"] = {"turns": int(v["moved"].sum()), "stops_at": float(v["value"][-1, 0])}
    out["remake"] = []
    for s in REMAKE:
        x = make_noise(s); out["remake"].append({"seed": s, "delay3": pair(x), "delay0": pair(x, delay=0), "noise05": pair(.5 * x)})
    with open(RES / "a3304_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    A, B = steer(z), steer(z, line=2.0); wcsv(DATA / "run1_paths.csv", [{"tick": t, "none": float(A["value"][t, 0]), "line2": float(B["value"][t, 0]), "knob_none": float(A["knob"][t - 1, 0]) if t else 20.0, "knob_line2": float(B["knob"][t - 1, 0]) if t else 20.0} for t in range(301)]); del A, B

    # ---- 図1：線の幅ごとの回数と揺れ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6)); L = out["by_line"]; x = range(len(L) + 1)
    for ax, k, t, top in ((axes[0], "turns", "300刻みで回す回数", 340), (axes[1], "sway", "落ち着いた後の揺れ", 1.3)):
        for i in x:
            m, lo, hi = L[0][k + "_none"] if i == 0 else L[i - 1][k]; ax.bar(i, m, .66, color=BLUE if i == 0 else PURPLE, label="毎刻み回す（線なし）" if i == 0 else "線の中では触らない" if i == 1 else None)
            ax.errorbar(i, m, [[m - lo], [hi - m]], color=INK, lw=1, capsize=2.5); ax.text(i, hi + top * .012, lab(m, 1) if k == "turns" else lab(m, 3), ha="center", fontsize=9.5)
        ax.set_xticks(list(x)); ax.set_xticklabels(["なし"] + [f"±{o['line']:g}" for o in L], fontsize=10); ax.set_ylim(0, top); ax.set_xlabel("触らない線（見た差）"); ax.set_title(t, fontsize=12)
    axes[0].set_ylabel("回数"); axes[1].set_ylabel("揺れ"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.suptitle("触らない線を広げたときの、回す回数と揺れ（遅れ3刻み・差の15%ずつ）", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a3304_by_line.png", SRC + "。測りのぶれ1、10,000回の平均と95%の幅")

    # ---- 図2：遅れと割合で向きが変わる ----
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.5), sharey=True)
    for ax, d in zip(axes, (0, 3, 6)):
        for i, s in enumerate((5, 15, 30)):
            r = next((o for o in out["by_delay_share"] if o["delay"] == d and o["share_pct"] == s), None)
            if r is None:
                ax.text(i, .06, "落ち\n着か\nない", ha="center", fontsize=10); continue
            m, lo, hi = r["sway_times"]; ax.bar(i, m, .62, color="white", edgecolor=INK, lw=1.2); ax.errorbar(i, m, [[m - lo], [hi - m]], color=INK, lw=1, capsize=3); ax.text(i, hi + .035, lab(m), ha="center", fontsize=10)
        ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xticks(range(3)); ax.set_xticklabels(["5%", "15%", "30%"]); ax.set_xlim(-.5, 2.5); ax.set_ylim(0, 2.05); ax.set_xlabel("1回に回す割合（差の何%）"); ax.set_title(f"遅れ{d}刻み", fontsize=12)
    axes[0].set_ylabel("揺れ（線なしの何倍か）"); fig.suptitle("触らない線±2で揺れが増えるか減るかは、遅れと回す割合で変わる", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a3304_direction.png", SRC + "。測りのぶれ1。点線は線なしと同じ揺れ")

    # ---- 図3：測りのぶれごと ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); C = out["cases"][:6]; q = [.25, .5, .75, 1, 1.5, 2]
    ax.plot(q, [o["sway_none"][0] for o in C], "-o", color=BLUE, ms=8, label="毎刻み回す（線なし）"); ax.plot(q, [o["sway"][0] for o in C], "-s", color=PURPLE, ms=8, label="見た差が2より小さければ触らない")
    for a, o in zip(q, C):
        u, w = o["sway_none"][0], o["sway"][0]
        ax.annotate(lab(w), (a, w), xytext=(0, 9 if w > u else -17), textcoords="offset points", ha="center", fontsize=9.5, color=INK); ax.annotate(lab(u), (a, u), xytext=(0, -17 if w > u else 9), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
    ax.set_xlim(.1, 2.15); ax.set_ylim(0, .85); ax.set_xlabel("測りのぶれの大きさ"); ax.set_ylabel("落ち着いた後の揺れ"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("ぶれの小さい場では、触らない線を置くと揺れが増える", fontsize=12.5); save(fig, "a3304_by_noise.png", SRC + "。遅れ3刻み・差の15%ずつ、10,000回")


if __name__ == "__main__":
    main()
