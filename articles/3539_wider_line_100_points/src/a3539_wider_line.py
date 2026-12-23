"""3539 線の幅を片側1から5に広げると、100個の点でいちばん多く乗る線の点の数は、平均何個から何個になるのか？（一直線に並ぶ点）

共通の場（場の種3537）の架空の図を使う。幅と点の数を変えた確かめと、いちばん多く乗る線が入れかわるかも数える。
"""
import json
import common
from common import *

REMAKES = (353701, 353702, 353703, 353704, 353705)
EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SRC = "出典：作成者が置いた架空の図（%s）。%s"


def bd(v, scale=1.0):
    return dict(zip(("mean", "low", "high"), band(v, scale)))


def pct(v):
    return bd(np.asarray(v, float), 100)


def times(a, b, paired=True):
    return dict(zip(("ratio", "low", "high"), ratio_band(a, b, paired)))


def flat(prefix, d):
    return {prefix + "_" + k: v for k, v in d.items()}


def span(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], (float, np.floating)) else str(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def without_c(count, points):
    """同じ図を、C の版と numpy の版の両方で数えて、全部同じかを見る"""
    a = count(points); keep = fast_lib(); common._LIB = False; b = count(points); common._LIB = keep
    return {"charts": len(points), "points": int(points.shape[1]), "all_equal": bool(all(np.array_equal(x, y) for x, y in zip(a, b)))}


def bars(ax, x, rows, key, fmt="%.2f", lift=0., **st):
    """平均の棒と幅（細い線）と値"""
    m = np.array([r[key + "_mean"] for r in rows]); lo = np.array([r[key + "_low"] for r in rows]); hi = np.array([r[key + "_high"] for r in rows])
    ax.bar(x, m, yerr=[m - lo, hi - m], error_kw=EB, **st)
    for a, v, h in zip(x, m, hi):
        ax.text(a, h + lift, fmt % round_half_up(v, int(fmt[2])), ha="center", va="bottom", fontsize=9)


def chart(ax, p, title, color=BLUE, ring=None, size=16):
    """点の図の見本。ring の点を INK の丸で囲む"""
    ax.scatter(p[:, 0], p[:, 1], s=size, color=color, zorder=3, label="点")
    if ring is not None:
        ax.scatter(p[ring, 0], p[ring, 1], s=size * 4, facecolor="none", edgecolor=INK, lw=1, zorder=4)
    ax.set_xlim(-15, SIDE + 15); ax.set_ylim(-15, SIDE + 15); ax.set_aspect("equal"); ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000]); ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(True)


WS = (.5, 1., 2., 3., 4., 5., 10.)


def tops(n, charts, ws=WS, seed=FIELD_SEED):
    return scan(random_points(seed, n, charts), ws, want3=False)[1]


def pair_row(n, charts, a, b):
    """幅が片側1と5のときの、いちばん多く乗る線の点の数"""
    return {"points": n, "charts": charts, **flat("w1", bd(a)), **flat("w5", bd(b)), **flat("up", bd(b - a)), **flat("times", times(b, a)), **flat("same_pct", pct(a == b))}


def best_lines(p):
    x, y = on_line(p, 1.), on_line(p, 5.); return x, y, bool((y[x == x.max()] == y.max()).any())


def main():
    out = start_results(); t = tops(100, CHARTS); a, b = t[:, 1], t[:, 5]; r = pair_row(100, CHARTS, a, b); out["main"] = r
    by_w = [{"width": w, **flat("top", bd(t[:, q])), **flat("times", times(t[:, q], a))} for q, w in enumerate(WS)]; out["by_width"] = by_w
    out["charts_by_top"] = {"w1": {str(k): int(v) for k, v in enumerate(np.bincount(a)) if v}, "w5": {str(k): int(v) for k, v in enumerate(np.bincount(b)) if v}}
    by_n = []
    for n, c in ((20, 10000), (50, 10000), (200, CHARTS_200)):
        z = tops(n, c, (1., 5.)); by_n.append(pair_row(n, c, z[:, 0], z[:, 1]))
    by_n.insert(2, r); out["by_points"] = by_n
    P = random_points(FIELD_SEED, 100, 3000); ok = np.array([best_lines(p)[2] for p in P]); out["best_at_1_also_best_at_5_pct"] = {"charts": 3000, **pct(ok)}
    out["without_c"] = [without_c(lambda p: (scan(p, WS, want3=False, plain=not common._LIB)[1], [best_lines(q)[2] for q in p]), random_points(FIELD_SEED, n, 20)) for n in (50, 100)]
    rem = []
    for s in REMAKES:
        z = tops(100, CHARTS, (1., 5.), s); q = pair_row(100, CHARTS, z[:, 0], z[:, 1]); rem.append({"seed": s, "w1": q["w1_mean"], "w5": q["w5_mean"], "up": q["up_mean"], "times": q["times_ratio"]})
    out["remake"] = span(rem); finish(out, "a3539_main.json")
    wcsv(RES / "by_width.csv", by_w); wcsv(RES / "by_points.csv", by_n); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "charts.csv", [{"chart": c + 1, **{"top_width_%g" % w: int(t[c, q]) for q, w in enumerate(WS)}} for c in range(CHARTS)])

    # 図1：幅と点の数
    src = SRC % ("乱数の種 3537", "細い線は平均の確かさの幅（95%）"); fig, ax = plt.subplots(figsize=(8.6, 4.4)); m = [q["top_mean"] for q in by_w]
    ax.errorbar(WS, m, [[q["top_mean"] - q["top_low"] for q in by_w], [q["top_high"] - q["top_mean"] for q in by_w]], color=BLUE, marker="o", lw=1.8, label="いちばん多く乗る線の点の数（平均）", **EB)
    for w, v in zip(WS, m):
        ax.text(w + .12, v - .55, "%.2f" % round_half_up(v, 2), fontsize=9.5)
    ax.set_xlim(0, 10.8); ax.set_ylim(0, 11); ax.set_xticks([.5, 1, 2, 3, 4, 5, 10]); ax.set_xticklabels(["0.5", "1", "2", "3", "4", "5", "10"]); ax.set_xlabel("線の幅（片側）"); ax.set_ylabel("点の数（個）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("幅を5倍にしても、乗る点は5倍にならない（点は100個）"); save(fig, "a3539_by_width.png", src + "。10,000枚")

    # 図2：点の数ごと
    fig, axes = plt.subplots(1, 4, figsize=(10.6, 4), sharey=True)
    for ax, q in zip(axes, by_n):
        ax.bar([0, 1], [q["w1_mean"], q["w5_mean"]], yerr=[[q["w1_mean"] - q["w1_low"], q["w5_mean"] - q["w5_low"]], [q["w1_high"] - q["w1_mean"], q["w5_high"] - q["w5_mean"]]], error_kw=EB, color=BLUE, width=.6, label="平均の点の数")
        for k, v in enumerate((q["w1_mean"], q["w5_mean"])):
            ax.text(k, v + .25, "%.2f" % round_half_up(v, 2), ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["片側1", "片側5"]); ax.set_title("%d個%s\n%.2f倍" % (q["points"], "（主）" if q is r else "", round_half_up(q["times_ratio"], 2)), fontsize=11.5); ax.set_ylim(0, 12.6); ax.set_xlabel("線の幅")
    axes[0].set_ylabel("いちばん多く乗る線の点の数（個）"); axes[0].legend(frameon=False, loc="upper left", fontsize=9.5); fig.suptitle("点が少ない図では、幅を広げてもあまり増えない", y=1.06)
    save(fig, "a3539_by_points.png", src + "。200個は5,000枚、ほかは10,000枚", y=-.04)

    # 図3：図ごとの点の数
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5), sharex=True, sharey=True)
    for ax, v, w in ((axes[0], a, 1), (axes[1], b, 5)):
        z = np.bincount(v, minlength=14)[:14] / CHARTS * 100; ax.bar(range(14), z, color=BLUE, width=.7, label="幅は片側%d" % w)
        for k, u in enumerate(z):
            if u:
                ax.text(k, u + 1, "%.2f" % round_half_up(u, 2), ha="center", fontsize=9)
        ax.set_ylabel("図の割合（%）"); ax.set_ylim(0, 80); ax.legend(frameon=False)
    axes[1].set_xticks(range(3, 14)); axes[1].set_xlim(2.4, 13.6); axes[1].set_xlabel("いちばん多く乗る線の点の数（個）"); axes[0].set_title("いちばん多く乗る線の点の数の散らばり（点は100個）"); save(fig, "a3539_charts_by_top.png", SRC % ("乱数の種 3537", "10,000枚"))

    # 図4：線が入れかわる見本
    c = int(np.nonzero(~ok)[0][0]); p = P[c]; x, y, _ = best_lines(p); i, j = pairs(100); fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    out["sample"] = {"chart": c + 1, "top_w1": int(x.max()), "same_line_at_w5": int(y[x == x.max()].max()), "top_w5": int(y.max())}
    for ax, v, w in ((axes[0], x, 1.), (axes[1], y, 5.)):
        k = int(np.argmax(v)); ax.axline(p[i[k]], p[j[k]], color=INK, lw=.9, zorder=1); chart(ax, p, "幅は片側%d：%d点が乗る" % (w, v[k]), ring=far_from_lines(p, np.array([k]))[0] <= w)
    h = [plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=4, label="点（100個）"), plt.Line2D([], [], color=INK, marker="o", mfc="none", ls="", ms=8, label="線に乗る点"), plt.Line2D([], [], color=INK, lw=.9, label="いちばん多く乗る線の1つ")]
    fig.legend(handles=h, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.07)); save(fig, "a3539_sample.png", SRC % ("乱数の種 3537", "%d枚目の図。左右とも同じ点" % (c + 1)), y=-.08)
    finish(out, "a3539_main.json"); print(json.dumps({k: out[k] for k in out if k not in ("field_check",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
