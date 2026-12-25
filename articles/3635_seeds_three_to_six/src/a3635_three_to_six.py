"""3635 1株から芽の出る種を3粒から6粒に倍にすると、2つの飛び方で、20年後の端は何%ずつ遠くなるのか？（種の飛び方）

共通の場（場の種3633）で、1株が1年に飛ばす芽の出る種の平均だけを3粒と6粒にし、20年を400回ずつ進める。
作り直しは場の種を替えた1通り（400回）、決まりを1つ変えた確かめは100回ずつ。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (grow_all, field_check, rounded, edge_mean, mean_band, ratio_band, share_band, q_inv, far_speed, save, FIELD_EXPECTED, RUNS, SEEDS, YEARS,
                    KERNELS, RES, DATA, BLUE, PURPLE, GRAY, INK, LIGHT, BROWN)

SRC = "出典：作成者が置いた架空の草地（乱数の種 3633）"
TWO = ("near", "far")
COLOR = {"near": BLUE, "far": PURPLE}
LABEL = {"near": "近くにそろう", "wide": "ばらつく", "far": "まれに遠くへ飛ぶ"}
REDO_ONE = 363301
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


def double(k, count=RUNS, base=SEEDS, **kw):
    return tuple(grow_all(count, kernel=k, seeds=base * j, **kw) for j in (1, 2))


def summary(a, b, full=False):
    ea, eb = a[1][:, -1], b[1][:, -1]
    r = {"one_m": edge_mean(ea), "two_m": edge_mean(eb), "times": edge_ratio(eb, ea), "gone": [int((ea == 0).sum()), int((eb == 0).sum())], "plants_times": ratio_band(b[0][:, -1], a[0][:, -1])}
    if full:
        v = int((eb <= ea).sum())
        r |= {"plants": [mean_band(q[0][:, -1]) for q in (a, b)], "spread": [ends(ea), ends(eb)], "median_times": float(q_inv(eb, .5) / q_inv(ea, .5)), "runs_two_not_beyond_one": v, "runs_two_not_beyond_one_pct": share_band(v, len(ea)),
              "by_year_times": {str(t): float(b[1][:, t].mean() / a[1][:, t].mean()) for t in (5, 10, 15, 20)}}
    return r


def main():
    out = {"field_check": checked_field()}; R = {k: double(k) for k in KERNELS}
    m = out["main"] = {k: summary(*R[k], full=True) for k in KERNELS}
    out["formula"] = {k: {"three_seeds_20y_m": YEARS * far_speed(k), "six_seeds_20y_m": YEARS * far_speed(k, 6.0), "times": far_speed(k, 6.0) / far_speed(k)} for k in ("near", "wide")}
    print("main", flush=True)
    out["redo"] = {str(REDO_ONE): {k: summary(*double(k, seed=REDO_ONE)) for k in TWO}}
    print("redo", flush=True)
    ways = out["ways_100runs"] = {}
    for w, a in WAYS:
        kw = {k: v for k, v in a.items() if k != "seeds"}; base = a.get("seeds", SEEDS); ways[w] = {}
        for k in TWO:
            q = [(n[:CHECK], e[:CHECK]) for n, e in R[k]] if not a else double(k, CHECK, base, **kw); ways[w][k] = summary(*q)
        print(w, flush=True)
    (RES / "a3635_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    write_csv(RES / "ways.csv", ["way", "near_one_m", "near_two_m", "near_times", "far_one_m", "far_two_m", "far_times"], [[w, *(v[k][q][0] for k in TWO for q in ("one_m", "two_m", "times"))] for w, v in ways.items()])
    write_csv(DATA / "edge_by_year.csv", ["year", *(f"{k}_{s}seeds_m" for k in KERNELS for s in (3, 6))], [[t, *(float(R[k][j][1][:, t].mean()) for k in KERNELS for j in (0, 1))] for t in range(YEARS + 1)])
    write_csv(DATA / "runs_edge_year20.csv", ["run", *(f"{k}_{s}seeds_m" for k in TWO for s in (3, 6))], [[i + 1, *(float(R[k][j][1][i, -1]) for k in TWO for j in (0, 1))] for i in range(RUNS)])

    # 図1：3粒と6粒の端
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, k in enumerate(TWO):
        a, b = m[k]["one_m"][0], m[k]["two_m"][0]
        ax.bar(i - .2, a, width=.36, color=COLOR[k], label=f"{LABEL[k]}・3粒"); ax.bar(i + .2, b, width=.36, facecolor="white", edgecolor=COLOR[k], hatch="////", lw=1.5, label=f"{LABEL[k]}・6粒")
        ax.text(i - .2, a + 5, f"{a:.1f}m", ha="center", fontsize=10); ax.text(i + .2, b + 5, f"{b:.1f}m（{m[k]['times'][0]:.2f}倍）", ha="center", fontsize=10)
        ax.plot([i - .2 - .18, i + .38], [2 * a] * 2, ":", color=INK, lw=1.2, label="3粒の端のちょうど2倍" if i == 0 else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels([LABEL[k] for k in TWO]); ax.set_ylim(0, 430); ax.set_ylabel("20年後の端の平均（m）"); ax.set_title("3粒を6粒にしても、20年後の端は倍に届かない（400回の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a3635_three_vs_six.png", SRC)

    # 図2：もとの粒数ごとの倍率
    fig, ax = plt.subplots(figsize=(8, 4.4)); names = ["種2粒", "もとのまま", "種4粒"]
    for k, off in (("near", -.05), ("far", .05)):
        v = np.array([ways[w][k]["times"] for w in names]); x = np.arange(3) + off
        ax.plot(x, v[:, 0], "-", color=COLOR[k], lw=2); ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.2); ax.plot(x, v[:, 0], "o", color=COLOR[k], ms=8, label=LABEL[k])
        for q, w in zip(x, v[:, 0]): ax.text(q + .06, w + .02, f"{w:.2f}倍", fontsize=10)
    ax.axhline(2, color=INK, ls=":", lw=1.2, label="ちょうど2倍"); ax.set_xticks(range(3)); ax.set_xticklabels(["2粒→4粒", "3粒→6粒", "4粒→8粒"]); ax.set_xlim(-.4, 2.5); ax.set_ylim(1, 3)
    ax.set_ylabel("20年後の端が何倍になるか"); ax.set_title("もとの粒が少ないほど、倍にした効き目は大きい（100回）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a3635_by_base_seeds.png", SRC + "。縦の細い線は平均の幅。縦の軸は1倍から")

    # 図3：1回ごとの3粒と6粒（まれに遠く）
    fig, ax = plt.subplots(figsize=(6.6, 5.6)); a, b = (R["far"][j][1][:, -1] for j in (0, 1)); r = b <= a; L = 100 * np.ceil(max(a.max(), b.max()) / 100)
    ax.scatter(a[~r], b[~r], s=16, color=LIGHT, label=f"6粒のほうが遠い回（{int((~r).sum())}回）"); ax.scatter(a[r], b[r], s=24, color=BROWN, label=f"6粒のほうが近いか同じ回（{int(r.sum())}回）")
    ax.plot([0, L], [0, L], ":", color=INK, lw=1.2, label="同じ遠さ"); ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect("equal"); ax.set_xlabel("3粒のときの端（m）"); ax.set_ylabel("6粒のときの端（m）")
    ax.set_title("まれに遠くへ飛ぶ形の1回ごとの端（400回）"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a3635_far_per_run.png", SRC + "。同じ番号の回どうしを組にした")


if __name__ == "__main__":
    main()
