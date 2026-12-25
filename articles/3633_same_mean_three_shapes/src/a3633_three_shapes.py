"""3633 飛ぶ距離の平均が同じ2mでも、飛び方の3つの形で、20年後の広がりの端は何mずつになるのか？（種の飛び方）

共通の場（場の種3633）で、近くにそろう・ばらつく・まれに遠くへ飛ぶ、の3つの飛び方だけを変え、20年を400回ずつ進める。
作り直しは場の種を替えた5通り（400回ずつ）、決まりを1つ変えた確かめは100回ずつ。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (grow, grow_all, distance, field_check, rounded, edge_mean, mean_band, ratio_band, q_inv, beyond, far_speed, save, FIELD_EXPECTED,
                    FIELD_SEED, START, KERNELS, JP, YEARS, RES, DATA, BLUE, GREEN, PURPLE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の草地（乱数の種 3633）"
COLOR = {"near": BLUE, "wide": GREEN, "far": PURPLE}
LABEL = {"near": "近くにそろう", "wide": "ばらつく", "far": "まれに遠くへ飛ぶ"}
SQUARE5 = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
WAYS = [("もとのまま", {}), ("種2粒", {"seeds": 2.0}), ("種4粒", {"seeds": 4.0}), ("種の数がみな同じ", {"equal": True}),
        ("親が枯れずに残る", {"stay": True}), ("始めが25株", {"start": SQUARE5})]
REDO = range(363301, 363306)
CHECK = 100                                            # 決まりを1つ変えた確かめの回数


def ends(v):
    return {"p10": float(q_inv(v, .1)), "median": float(q_inv(v, .5)), "p90": float(q_inv(v, .9)), "min": float(np.min(v)), "max": float(np.max(v))}


def edge_ratio(a, b):
    """端の平均どうしの割り算。どちらかの株がなくなった回は入れない"""
    ok = (a > 0) & (b > 0)
    return ratio_band(a[ok], b[ok])


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def checked_field():
    got = rounded(field_check())
    print("field_check", got == FIELD_EXPECTED, flush=True)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def half_cell(k, count=CHECK):
    """マスの1辺を0.5mにした場の、20年後の端（m）。0.5mを1とした目盛りで進め、始めの5株の場所と飛ぶ距離は同じmのまま。1マス1株なので株の数は増える"""
    return np.array([grow(i, start=[(2 * a, 2 * b) for a, b in START], dist=lambda u, r: 2 * distance(k, u))[1][-1] / 2 for i in range(count)])


def compare(e):
    """端［飛び方→回］から、3つの平均と、近くにそろう形の何倍か"""
    return {**{k: edge_mean(e[k]) for k in KERNELS}, "wide_over_near": edge_ratio(e["wide"], e["near"]), "far_over_near": edge_ratio(e["far"], e["near"]),
            "median": {k: float(q_inv(e[k][e[k] > 0], .5)) for k in KERNELS}, "gone": {k: int((e[k] == 0).sum()) for k in KERNELS}}


def main():
    out = {"field_check": checked_field()}
    R = {k: grow_all(kernel=k) for k in KERNELS}
    last = {k: R[k][1][:, -1] for k in KERNELS}
    m = out["main"] = compare(last)
    m["spread"] = {k: ends(last[k]) for k in KERNELS}
    m["plants"] = {k: mean_band(R[k][0][:, -1]) for k in KERNELS}
    m["by_year"] = {k: {str(t): float(R[k][1][:, t].mean()) for t in (5, 10, 15, 20)} for k in KERNELS}
    m["gain_per_5_years"] = {k: [float(R[k][1][:, t].mean() - (R[k][1][:, t - 5].mean())) for t in (5, 10, 15, 20)] for k in KERNELS}
    m["gain_per_year_last5"] = {k: v[-1] / 5 for k, v in m["gain_per_5_years"].items()}
    m["runs_wide_not_beyond_near"] = int((last["wide"] <= last["near"]).sum()); m["runs_far_not_beyond_wide"] = int((last["far"] <= last["wide"]).sum())
    out["formula"] = {"beyond_5_10_20_50m_pct": {k: [100 * float(beyond(k, r)) for r in (5, 10, 20, 50)] for k in KERNELS},
                      "per_year_m": {k: far_speed(k) for k in KERNELS}, "times_20_years_m": {k: far_speed(k) and YEARS * far_speed(k) for k in KERNELS}}
    print("main", flush=True)

    redo = out["redo"] = {str(s): compare({k: grow_all(kernel=k, seed=s)[1][:, -1] for k in KERNELS}) for s in REDO}
    rng = lambda f: [min(f(v) for v in redo.values()), max(f(v) for v in redo.values())]
    out["redo_range"] = {**{k: rng(lambda v: v[k][0]) for k in (*KERNELS, "wide_over_near", "far_over_near")}, "median": {k: rng(lambda v: v["median"][k]) for k in KERNELS}}
    print("redo", flush=True)
    ways = out["ways_100runs"] = {}
    for name, a in WAYS:
        ways[name] = compare({k: last[k][:CHECK] if not a else grow_all(CHECK, kernel=k, **a)[1][:, -1] for k in KERNELS})
    ways["マスの1辺を0.5mにする"] = compare({k: half_cell(k) for k in KERNELS})
    (RES / "a3633_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    write_csv(RES / "ways.csv", ["way", "near_m", "wide_m", "far_m", "wide_over_near", "far_over_near", "gone_near", "gone_wide", "gone_far"],
              [[w, *(v[k][0] for k in (*KERNELS, "wide_over_near", "far_over_near")), *v["gone"].values()] for w, v in ways.items()])
    write_csv(RES / "redo.csv", ["seed", "near_m", "wide_m", "far_m", "wide_over_near", "far_over_near", "far_median_m"],
              [[s, *(v[k][0] for k in (*KERNELS, "wide_over_near", "far_over_near")), v["median"]["far"]] for s, v in redo.items()])
    write_csv(DATA / "edge_by_year.csv", ["year", "near_m", "wide_m", "far_m"], [[t, *(float(R[k][1][:, t].mean()) for k in KERNELS)] for t in range(YEARS + 1)])
    write_csv(DATA / "runs_edge_year20.csv", ["run", "near_m", "wide_m", "far_m"], [[i + 1, *(float(last[k][i]) for k in KERNELS)] for i in range(len(last["near"]))])

    # 図1：20年後の端
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, k in enumerate(KERNELS):
        s = m["spread"][k]
        ax.bar(i, m[k][0], color=COLOR[k], width=.5)
        ax.plot([i, i], [s["p10"], s["p90"]], color=INK, lw=1.2, label="1回ごとの10%点〜90%点" if i == 0 else None)
        ax.plot(i, s["median"], "_", color="white", ms=17, mew=4); ax.plot(i, s["median"], "_", color=INK, ms=15, mew=2, label="真ん中の値" if i == 0 else None)
        ax.plot(np.full(5, i + .33), [v[k][0] for v in redo.values()], "o", color=GRAY, ms=4, label="場を作り直した5通りの平均" if i == 0 else None)
        ax.text(i - .27, m[k][0], f"平均 {m[k][0]:.1f}m", ha="right", va="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([LABEL[k] for k in KERNELS]); ax.set_xlim(-.85, 2.6); ax.set_ylim(0, 290)
    ax.set_ylabel("20年後の端（真ん中からの距離、m）"); ax.set_title("飛ぶ距離の平均はどれも2m。20年後の端は大きく違う（400回）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a3633_edge_year20.png", SRC + "。棒は400回の平均")

    # 図2：年ごとの端
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); t = np.arange(YEARS + 1)
    for k in KERNELS:
        ax.plot(t, R[k][1].mean(0), color=COLOR[k], lw=2.2, label=LABEL[k])
        ax.text(20.2, R[k][1][:, -1].mean(), f"{m[k][0]:.1f}m", color=INK, va="center", fontsize=10)
    for k in ("near", "wide"):
        ax.plot(t, t * far_speed(k), ":", color=INK, lw=1.2, label="計算の値（混み合いを入れない。上の線がばらつく形）" if k == "near" else None)
    ax.set_xlim(0, 22); ax.set_ylim(0, 210); ax.set_xticks(range(0, 21, 5)); ax.set_xlabel("年"); ax.set_ylabel("端の平均（m）")
    ax.set_title("まれに遠くへ飛ぶ形だけ、年を追って端の進みが速くなる"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a3633_edge_by_year.png", SRC + "。400回の平均")

    # 図3：1回目の株の場所
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharex=True, sharey=True)
    for ax, k in zip(axes, KERNELS):
        n, e, x, y = grow(0, kernel=k); ax.scatter(x, y, s=.6, color=COLOR[k], linewidths=0)
        ax.set_aspect("equal"); ax.set_xlim(-195, 195); ax.set_ylim(-195, 195); ax.set_title(f"{LABEL[k]}\n{n[-1]:,}株・端 {e[-1]:.1f}m", fontsize=11); ax.set_xlabel("横（m）")
    axes[0].set_ylabel("縦（m）")
    save(fig, "a3633_places_run1.png", SRC + "。1回目の20年後の株の場所。点1つが1株")


if __name__ == "__main__":
    main()
