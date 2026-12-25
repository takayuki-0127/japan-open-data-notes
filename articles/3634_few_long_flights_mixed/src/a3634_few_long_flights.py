"""3634 平均2mの種に、平均20m飛ぶ種を0.2%・1%まぜると、15年後の端はまぜないときの何倍ずつになるのか？（種の飛び方）

共通の場（場の種3633）の近くにそろう飛び方に、1粒ごとに置いた割合で、同じ形で平均だけ20mの種をまぜる。15年を400回ずつ進める。
作り直しは場の種を替えた5通り（400回ずつ）、決まりを1つ変えた確かめは100回ずつ。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (grow, grow_all, field_check, rounded, edge_mean, mean_band, ratio_band, q_inv, distance, save, FIELD_EXPECTED, RUNS,
                    RES, DATA, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の草地（乱数の種 3633）"
SHARES = (0, .001, .002, .005, .01, .02, .05)
MAIN = (.002, .01)
Y = 15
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


def mixed(p, long=20.0, shape="near", base_mean=2.0):
    """距離の乱数のすぐ後にもう1本引き、p より小さければ遠くへ飛ぶ種にする"""
    def dist(u, rng):
        v = rng.random(len(u))
        return np.where(v < p, distance(shape, u, long), distance("near", u, base_mean))
    return dist


def name_of(p):
    return f"{100 * p:g}%"


def main():
    out = {"field_check": checked_field()}
    R = {p: grow_all(years=Y, dist=mixed(p)) for p in SHARES}; last = {p: R[p][1][:, -1] for p in SHARES}
    m = out["main"] = {}
    for p in SHARES:
        m[name_of(p)] = {"mean_distance_m_formula": 2 * (1 - p) + 20 * p, "edge_m": edge_mean(last[p]), "spread": ends(last[p]), "plants": mean_band(R[p][0][:, -1]), "gone": int((last[p] == 0).sum()),
                         "times": edge_ratio(last[p], last[0]), "plants_times": ratio_band(R[p][0][:, -1], R[0][0][:, -1]), "runs_not_beyond_none": int((last[p] <= last[0]).sum())}
    print("main", flush=True)
    c = out["same_total_mean"] = {}
    for p in MAIN:                                     # 全体の平均もちょうど2mにそろえる
        b = (2 - 20 * p) / (1 - p); e = grow_all(years=Y, dist=mixed(p, base_mean=b))[1][:, -1]
        c[name_of(p)] = {"base_mean_m": b, "edge_m": edge_mean(e), "times": edge_ratio(e, last[0])}
    c = out["other_long_flights_1pct"] = {}
    for name, d in {"平均10m": mixed(.01, 10.0), "平均40m": mixed(.01, 40.0), "平均20mでばらつく形": mixed(.01, 20.0, "wide")}.items():
        e = grow_all(years=Y, dist=d)[1][:, -1]; c[name] = {"edge_m": edge_mean(e), "times": edge_ratio(e, last[0])}
    out["by_year_1pct_times"] = {str(t): edge_ratio(R[.01][1][:, t], R[0][1][:, t]) for t in (5, 10, 15)}
    a, b = (grow_all(years=20, dist=mixed(p))[1][:, -1] for p in (0, .01)); out["by_year_1pct_times"]["20"] = edge_ratio(b, a)
    print("others", flush=True)

    def three(count, **kw):
        n = {p: grow_all(count, years=Y, dist=mixed(p), **kw)[1][:, -1] for p in (0, *MAIN)}
        return {"none_m": edge_mean(n[0]), "gone_none": int((n[0] == 0).sum()), **{name_of(p): edge_ratio(n[p], n[0]) for p in MAIN}}
    redo = out["redo"] = {str(s): three(RUNS, seed=s) for s in REDO}
    out["redo_range"] = {name_of(p): [min(v[name_of(p)][0] for v in redo.values()), max(v[name_of(p)][0] for v in redo.values())] for p in MAIN}
    print("redo", flush=True)
    ways = out["ways_100runs"] = {w: three(CHECK, **a) for w, a in WAYS}
    (RES / "a3634_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    write_csv(RES / "shares.csv", ["share_pct", "mean_distance_m", "edge_m", "times", "times_low", "times_high", "plants"],
              [[100 * p, v["mean_distance_m_formula"], v["edge_m"][0], *v["times"], v["plants"][0]] for p, v in zip(SHARES, m.values())])
    write_csv(RES / "ways.csv", ["way", "none_m", "times_0.2pct", "times_1pct"], [[w, v["none_m"][0], v["0.2%"][0], v["1%"][0]] for w, v in ways.items()])
    write_csv(RES / "redo.csv", ["seed", "none_m", "times_0.2pct", "times_1pct"], [[s, v["none_m"][0], v["0.2%"][0], v["1%"][0]] for s, v in redo.items()])
    write_csv(DATA / "edge_by_year.csv", ["year", "none_m", "mix_0.2pct_m", "mix_1pct_m"], [[t, *(float(R[p][1][:, t].mean()) for p in (0, *MAIN))] for t in range(Y + 1)])
    write_csv(DATA / "runs_edge_year15.csv", ["run", "none_m", "mix_0.2pct_m", "mix_1pct_m"], [[i + 1, *(float(last[p][i]) for p in (0, *MAIN))] for i in range(RUNS)])

    # 図1：まざる割合と、飛ぶ距離の平均・端
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5)); x = range(len(SHARES)); lab = [name_of(p) for p in SHARES]; col = [BLUE] + [ORANGE] * 6
    axes[0].bar(x, [v["mean_distance_m_formula"] for v in m.values()], color=col, width=.62); axes[0].set_ylim(0, 3.6); axes[0].set_ylabel("飛ぶ距離の平均（m、式どおり）"); axes[0].set_title("飛ぶ距離の平均")
    for i, v in enumerate(m.values()): axes[0].text(i, v["mean_distance_m_formula"] + .06, f"{v['mean_distance_m_formula']:.3f}".rstrip("0").rstrip("."), ha="center", fontsize=9)
    axes[1].bar(x, [v["edge_m"][0] for v in m.values()], color=col, width=.62); axes[1].set_ylim(0, 185); axes[1].set_ylabel("15年後の端の平均（m）"); axes[1].set_title("15年後の端（棒の上は、まぜないときの何倍か）")
    for i, v in enumerate(m.values()): axes[1].text(i, v["edge_m"][0] + 3, f"{v['times'][0]:.2f}倍", ha="center", fontsize=9)
    for ax in axes: ax.set_xticks(list(x)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_xlabel("平均20m飛ぶ種のまざる割合（目盛りは等間隔でない）")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=BLUE, label="まぜない"), Patch(color=ORANGE, label="まぜる")], frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); save(fig, "a3634_mean_and_edge.png", SRC + "。端は400回の平均")

    # 図2：1回ごとの端
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); bins = np.arange(25, 155, 2.5)
    for p, kw in ((0, dict(color=BLUE, label="まぜない")), (.002, dict(facecolor="white", edgecolor=ORANGE, hatch="////", label="0.2%まぜる")), (.01, dict(color=ORANGE, label="1%まぜる"))):
        ax.hist(last[p], bins=bins, alpha=.9, **kw)
    ax.set_xlabel("15年後の端（m）"); ax.set_ylabel("回の数（400回のうち）"); ax.set_title("1回ごとの端：まぜると遠くなり、回ごとの振れも広がる"); ax.legend(frameon=False)
    save(fig, "a3634_edge_per_run.png", SRC)

    # 図3：1回目の株の場所
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharex=True, sharey=True); L = 0; Q = [grow(0, years=Y, dist=mixed(p)) for p in (0, *MAIN)]
    L = 5 * np.ceil(max(q[1][-1] for q in Q) / 5) + 5
    for ax, p, q in zip(axes, (0, *MAIN), Q):
        ax.scatter(q[2], q[3], s=1.2, color=ORANGE if p else BLUE, linewidths=0); ax.set_aspect("equal"); ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_xlabel("横（m）")
        ax.set_title(f"{name_of(p) + 'まぜる' if p else 'まぜない'}\n{q[0][-1]:,}株・端 {q[1][-1]:.1f}m", fontsize=11)
    axes[0].set_ylabel("縦（m）"); save(fig, "a3634_places_run1.png", SRC + "。1回目の15年後の株の場所。点1つが1株")


if __name__ == "__main__":
    main()
