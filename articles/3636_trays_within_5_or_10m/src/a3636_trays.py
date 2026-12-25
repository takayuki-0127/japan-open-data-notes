"""3636 親のまわり5m・10mまでの受け皿だけで測った距離から20年後の端を見込むと、本当の端の何%にしかならないのか？（種の飛び方）

共通の場（場の種3633）で、決めた距離までに落ちた種の距離の割合だけを本当の飛び方と思って20年進め、本当の飛び方で進めた端と比べる。
作り直しは場の種を替えた5通り（400回ずつ）、決まりを1つ変えた確かめは100回ずつ。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (grow_all, field_check, rounded, edge_mean, ratio_band, q_inv, distance, beyond, save, FIELD_EXPECTED, RUNS, YEARS, MEAN_M,
                    KERNELS, RES, DATA, BLUE, GREEN, PURPLE, GRAY, INK)

SRC = "出典：作成者が置いた架空の草地（乱数の種 3633）"
COLOR = {"near": BLUE, "wide": GREEN, "far": PURPLE}
LABEL = {"near": "近くにそろう", "wide": "ばらつく", "far": "まれに遠くへ飛ぶ"}
TRAYS = (5, 10, 20, 50)
MAIN = (5, 10)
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


def caught(kernel, r):
    """r m までに落ちた種だけの距離の割合で飛ばす（それより遠い種は記録に残らない）"""
    f = 1 - float(beyond(kernel, r))
    return lambda u, rng: distance(kernel, u * f)


def caught_mean(kernel, r):
    """受け皿に入った種の距離の平均（式を細かく刻んで足した値）"""
    f = 1 - float(beyond(kernel, r)); g = (np.arange(400000) + .5) / 400000
    return float(distance(kernel, g * f).mean())


def pct(a, b):
    return [100 * v for v in edge_ratio(a, b)]


def main():
    out = {"field_check": checked_field()}; m = out["main"] = {}; keep = {}
    for k in KERNELS:
        true = grow_all(kernel=k)[1]; m[k] = {"true_m": edge_mean(true[:, -1]), "true_spread": ends(true[:, -1])}
        for r in TRAYS:
            e = grow_all(dist=caught(k, r))[1]; keep[k, r] = e
            m[k][f"{r}m"] = {"guess_m": edge_mean(e[:, -1]), "guess_spread": ends(e[:, -1]), "pct_of_true": pct(e[:, -1], true[:, -1]), "median_pct_of_median": float(100 * q_inv(e[:, -1], .5) / q_inv(true[:, -1], .5)),
                             "runs_guess_not_short": int((e[:, -1] >= true[:, -1]).sum()), "caught_mean_m": caught_mean(k, r), "mean_short_pct": 100 * (1 - caught_mean(k, r) / MEAN_M), "missed_pct": 100 * float(beyond(k, r)),
                             "pct_by_year": {str(t): float(100 * e[:, t].mean() / true[:, t].mean()) for t in (5, 10, 15, 20)}}
            m[k][f"{r}m"]["edge_short_pct"] = 100 - m[k][f"{r}m"]["pct_of_true"][0]
        keep[k] = true
    print("main", flush=True)

    def two(count, **kw):
        t = grow_all(count, kernel="far", **kw)[1][:, -1]; g = {r: grow_all(count, dist=caught("far", r), **kw)[1][:, -1] for r in MAIN}
        return {"true_m": edge_mean(t), "gone": int((t == 0).sum()), **{f"{r}m": {"guess_m": edge_mean(g[r]), "pct_of_true": pct(g[r], t), "gone": int((g[r] == 0).sum())} for r in MAIN}}
    redo = out["redo"] = {str(s): two(RUNS, seed=s) for s in REDO}
    out["redo_range"] = {"true_m": [min(v["true_m"][0] for v in redo.values()), max(v["true_m"][0] for v in redo.values())],
                         **{f"{r}m_{q}": [min(v[f"{r}m"][q][0] for v in redo.values()), max(v[f"{r}m"][q][0] for v in redo.values())] for r in MAIN for q in ("guess_m", "pct_of_true")}}
    print("redo", flush=True)
    ways = out["ways_100runs"] = {w: two(CHECK, **a) for w, a in WAYS}
    (RES / "a3636_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    write_csv(RES / "trays.csv", ["flight", "tray_m", "missed_pct", "caught_mean_m", "guess_m", "true_m", "pct_of_true", "low", "high", "runs_guess_not_short"],
              [[LABEL[k], r, v["missed_pct"], v["caught_mean_m"], v["guess_m"][0], m[k]["true_m"][0], *v["pct_of_true"], v["runs_guess_not_short"]] for k in KERNELS for r in TRAYS for v in [m[k][f"{r}m"]]])
    write_csv(RES / "ways.csv", ["way", "true_m", "pct_5m", "pct_10m"], [[w, v["true_m"][0], v["5m"]["pct_of_true"][0], v["10m"]["pct_of_true"][0]] for w, v in ways.items()])
    write_csv(RES / "redo.csv", ["seed", "true_m", "guess_5m_m", "guess_10m_m", "pct_5m", "pct_10m"], [[s, v["true_m"][0], v["5m"]["guess_m"][0], v["10m"]["guess_m"][0], v["5m"]["pct_of_true"][0], v["10m"]["pct_of_true"][0]] for s, v in redo.items()])
    write_csv(DATA / "far_edge_by_year.csv", ["year", "true_m", *(f"guess_{r}m_m" for r in TRAYS)], [[t, float(keep["far"][:, t].mean()), *(float(keep["far", r][:, t].mean()) for r in TRAYS)] for t in range(YEARS + 1)])
    write_csv(DATA / "far_runs_edge_year20.csv", ["run", "true_m", *(f"guess_{r}m_m" for r in TRAYS)], [[i + 1, float(keep["far"][i, -1]), *(float(keep["far", r][i, -1]) for r in TRAYS)] for i in range(RUNS)])

    # 図1：見込んだ端と本当の端
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); v = m["far"]; names = [f"{r}mまで" for r in TRAYS] + ["本当の端"]
    for i, r in enumerate(TRAYS):
        g = v[f"{r}m"]; ax.bar(i, g["guess_m"][0], width=.58, facecolor="white", edgecolor=PURPLE, hatch="////", lw=1.5); ax.text(i, g["guess_m"][0] + 4, f"{g['guess_m'][0]:.1f}m\n（本当の{g['pct_of_true'][0]:.1f}%）", ha="center", fontsize=10)
    ax.bar(4, v["true_m"][0], width=.58, color=PURPLE); ax.text(4, v["true_m"][0] + 4, f"{v['true_m'][0]:.1f}m", ha="center", fontsize=10); ax.plot([3.71, 4.29], [v["true_spread"]["median"]] * 2, color="white", lw=2.2)
    ax.annotate(f"真ん中の値\n{v['true_spread']['median']:.1f}m", (3.71, v["true_spread"]["median"]), (3.62, 183), ha="right", va="center", fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xticks(range(5)); ax.set_xticklabels(names); ax.set_ylim(0, 225); ax.set_xlabel("受け皿を置いた距離"); ax.set_ylabel("20年後の端の平均（m）"); ax.set_title("まれに遠くへ飛ぶ種：近くだけで測ると端は大きく足りない")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=PURPLE, hatch="////", label="受け皿に入った種からの見込み"), Patch(color=PURPLE, label="本当の飛び方で進めた端")], frameon=False, fontsize=9, loc="upper left")
    save(fig, "a3636_guess_vs_true.png", SRC + "。400回の平均")

    # 図2：平均の短さと端の短さ
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = np.arange(4)
    for off, q, kw, lab in ((-.2, "mean_short_pct", dict(color=GRAY), "測った飛ぶ距離の平均が短い分（式どおり）"), (.2, "edge_short_pct", dict(facecolor="white", edgecolor=PURPLE, hatch="////", lw=1.5), "見込んだ20年後の端が近い分（数えた値）")):
        h = [v[f"{r}m"][q] for r in TRAYS]; ax.bar(x + off, h, width=.36, label=lab, **kw)
        for a, b in zip(x + off, h): ax.text(a, b + 1.5, f"{b:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(names[:4]); ax.set_ylim(0, 100); ax.set_xlabel("受け皿を置いた距離"); ax.set_ylabel("本当の値から足りない割合（%）"); ax.set_title("平均は少し短いだけでも、端は大きく足りない（まれに遠くへ飛ぶ種）"); ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a3636_mean_vs_edge_short.png", SRC)

    # 図3：飛び方ごと
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for i, k in enumerate(KERNELS):
        h = [m[k][f"{r}m"]["pct_of_true"][0] for r in TRAYS]; ax.bar(x + (i - 1) * .27, h, width=.25, facecolor="white", edgecolor=COLOR[k], hatch="////", lw=1.5, label=LABEL[k])
        for a, b in zip(x + (i - 1) * .27, h): ax.text(a, b + 1.8, f"{b:.0f}%", ha="center", fontsize=9, zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=.8))
    ax.axhline(100, color=INK, ls=":", lw=1.2, label="本当の端"); ax.set_xticks(x); ax.set_xticklabels(names[:4]); ax.set_ylim(0, 138); ax.set_xlabel("受け皿を置いた距離"); ax.set_ylabel("見込んだ端は本当の端の何%か"); ax.set_title("どこまで測れば足りるかは、飛び方の形で変わる"); ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center")
    save(fig, "a3636_by_flight.png", SRC + "。400回の平均どうしの割り算")


if __name__ == "__main__":
    main()
