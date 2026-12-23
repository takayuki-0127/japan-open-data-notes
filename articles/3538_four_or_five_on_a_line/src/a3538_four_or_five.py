"""3538 でたらめに置いた50個の点で、1本の線に4点以上、5点以上が乗る図は、それぞれ何%あるのか？（一直線に並ぶ点）

共通の場（場の種3537）の架空の図を使う。点の数と線の幅を変えた確かめも数える。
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


def row(n, charts=CHARTS, w=WIDTH, seed=FIELD_SEED):
    top = scan(random_points(seed, n, charts), (w,), want3=False)[1][:, 0]
    return {"points": n, "width": float(w), "charts": charts, **flat("four", pct(top >= 4)), **flat("five", pct(top >= 5)), **flat("six", pct(top >= 6)), **flat("top", bd(top))}, top


def lines4(points):
    """1枚ごとの、4点以上が乗る違う線の本数"""
    return np.array([len(distinct_lines(p, 4)[1]) for p in points])


def main():
    out = start_results(); r, top = row(50); out["main"] = r; P = random_points(); num = lines4(P)
    out["lines4"] = {**flat("per_chart", bd(num)), **flat("two_or_more_pct", pct(num >= 2)), "charts_by_lines": np.bincount(num).tolist()}
    out["charts_by_top"] = {str(k): int((top == k).sum()) for k in range(int(top.min()), int(top.max()) + 1)}
    out["without_c"] = [without_c(lambda p: (scan(p, plain=not common._LIB)[1], lines4(p)), random_points(FIELD_SEED, n, 20)) for n in (50, 100)]
    by_n = [r if n == 50 else row(n, c)[0] for n, c in ((20, 10000), (30, 10000), (40, 10000), (50, 10000), (60, 5000), (70, 5000), (100, 3000))]
    by_w = [r if w == 1. else row(50, w=w)[0] for w in (.5, 1., 2., 3.)]; out["by_points"] = by_n; out["by_width"] = by_w
    rem = []
    for s in REMAKES:
        q = row(50, seed=s)[0]; z = lines4(random_points(s)); rem.append({"seed": s, "four": q["four_mean"], "five": q["five_mean"], "six": q["six_mean"], "lines4_per_chart": float(z.mean()), "two_or_more": float(100 * (z >= 2).mean())})
    out["remake"] = span(rem); finish(out, "a3538_main.json")
    wcsv(RES / "by_points.csv", by_n); wcsv(RES / "by_width.csv", by_w); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "charts.csv", [{"chart": c + 1, "top": int(top[c]), "lines4": int(num[c])} for c in range(CHARTS)])

    # 図1：点の数
    src = SRC % ("乱数の種 3537", "細い線は平均の確かさの幅（95%）"); T = "点の数しだいで、4点も5点も、まれにも当たり前にもなる"
    def two(ax, rows, lab, xl):
        k = np.arange(len(rows)); bars(ax, k - .2, rows, "four", "%.1f", 1, color=BLUE, width=.38, label="4点以上が乗る図"); bars(ax, k + .2, rows, "five", "%.1f", 1, color=LIGHT, edgecolor=BLUE, hatch="///", width=.38, label="5点以上が乗る図")
        ax.set_xticks(k); ax.set_xticklabels(lab); ax.set_xlabel(xl); ax.set_ylabel("図の割合（%）"); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, loc="upper left")
    fig, ax = plt.subplots(figsize=(9.6, 4.4)); two(ax, by_n, ["%d個%s" % (q["points"], "（主）" if q is r else "") for q in by_n], "図に置いた点の数（横の間隔は等しくない）"); ax.set_title(T); ax.texts[len(by_n)].set_text("%.2f" % round_half_up(by_n[0]["five_mean"], 2))
    save(fig, "a3538_by_points.png", src + "。幅は片側1。60・70個は5,000枚、100個は3,000枚、ほかは10,000枚")

    # 図2：幅
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); two(ax, by_w, ["片側0.5", "片側1（主）", "片側2", "片側3"], "線の幅"); ax.set_title("点が50個のままでも、線の幅で割合は大きく変わる"); save(fig, "a3538_by_width.png", src + "。点は50個、10,000枚")

    # 図3：見本
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.4))
    for ax, k in zip(axes, (4, 5)):
        c = int(np.nonzero(top == k)[0][0]); p = P[c]; m, at = distinct_lines(p, k); i, j = pairs(50); ax.axline(p[i[at[0]]], p[j[at[0]]], color=INK, lw=.9, zorder=1)
        chart(ax, p, "%d枚目：1本の線に%d点" % (c + 1, k), ring=m[0], size=16)
    h = [plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=4, label="点（50個）"), plt.Line2D([], [], color=INK, marker="o", mfc="none", ls="", ms=8, label="線に乗る点"), plt.Line2D([], [], color=INK, lw=.9, label="いちばん多く乗る線の1つ")]
    fig.legend(handles=h, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.07)); save(fig, "a3538_sample.png", SRC % ("乱数の種 3537", "幅は片側1。4点・5点が乗る図の、それぞれ始めの1枚"), y=-.08)

    # 図4：4点以上の違う線の本数
    fig, ax = plt.subplots(figsize=(8.4, 4)); b = np.bincount(np.minimum(num, 8), minlength=9) / CHARTS * 100; ax.bar(range(9), b, color=BLUE, width=.7, label="4点以上が乗る違う線の本数")
    for k, v in enumerate(b):
        ax.text(k, v + .4, "%.1f" % round_half_up(v, 1), ha="center", fontsize=9)
    ax.set_xticks(range(9)); ax.set_xticklabels(["%d本" % k for k in range(8)] + ["8本以上"]); ax.set_xlabel("1枚の図にある、4点以上が乗る違う線"); ax.set_ylabel("図の割合（%）"); ax.set_ylim(0, 32); ax.legend(frameon=False); ax.set_title("4点以上が乗る線は、1枚に2本以上あることの方が多い（50個、片側1）", fontsize=12)
    save(fig, "a3538_lines_per_chart.png", SRC % ("乱数の種 3537", "点は50個、幅は片側1、10,000枚"), y=-.03)
    out["charts_by_lines4_pct"] = [float(v) for v in b]; finish(out, "a3538_main.json"); print(json.dumps({k: out[k] for k in out if k not in ("field_check",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
