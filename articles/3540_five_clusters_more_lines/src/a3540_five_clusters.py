"""3540 同じ50個の点でも、5か所にかたまって散らばると、でたらめに散らばる図より、3点の並びは何倍になり、5点以上が乗る線のある図は何ポイント増えるのか？（一直線に並ぶ点）

共通の場（場の種3537）の架空の図と、場面の種 3540 で置いたかたまった点の図を比べる。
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


def compare(a, b, spots, spread):
    """でたらめな図 a とかたまった図 b の、3点の並びの数（tri）と、いちばん多く乗る線の点の数（top）"""
    (ta, pa), (tb, pb) = a, b; d = lambda k: dict(zip(("mean", "low", "high"), gap100(pb >= k, pa >= k)))
    return {"spots": spots, "spread": float(spread), "charts": len(tb), **flat("triples", bd(tb)), **flat("times", times(tb, ta, False)), **flat("five", pct(pb >= 5)), **flat("five_up", d(5)), **flat("four", pct(pb >= 4)), **flat("four_up", d(4)),
            "q10": int(q_inv(tb, .1)), "q50": int(q_inv(tb, .5)), "q90": int(q_inv(tb, .9)), **flat("fewer_than_random_mean_pct", pct(tb < ta.mean()))}


def gap100(a, b):
    """別々の図どうしの、割合の差（ポイント）と幅"""
    a, b = np.asarray(a, float), np.asarray(b, float); m = a.mean() - b.mean(); h = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)); return float(100 * m), float(100 * (m - h)), float(100 * (m + h))


def count(points):
    t, top = scan(points, plain=fast_lib() is False); return t[:, 0], top[:, 0]


def main():
    out = start_results(); P, G = random_points(), clustered_points([3540, 1]); a, b = count(P), count(G); r = compare(a, b, 5, 80.)
    out["random"] = {**flat("triples", bd(a[0])), **flat("five", pct(a[1] >= 5)), **flat("four", pct(a[1] >= 4)), "q10": int(q_inv(a[0], .1)), "q50": int(q_inv(a[0], .5)), "q90": int(q_inv(a[0], .9))}; out["main"] = r; out["over_280_charts"] = {"random": int((a[0] >= 280).sum()), "clustered": int((b[0] >= 280).sum())}
    out["without_c"] = [without_c(count, v[:20]) for v in (P, G)]
    vary = lambda k, sd: compare(a, count(clustered_points([3540, 2, k, int(sd)], k, sd, charts=4000)), k, sd)
    by_sd = [r if sd == 80 else vary(5, sd) for sd in (30., 50., 80., 120., 200., 400.)]; by_k = [r if k == 5 else vary(k, 80.) for k in (1, 2, 3, 5, 10, 25)]; out["by_spread"] = by_sd; out["by_spots"] = by_k
    rem = []
    for s in REMAKES:
        x = count(random_points(s)); q = compare(x, count(clustered_points([s, 1])), 5, 80.); rem.append({"seed": s, "random": float(x[0].mean()), "clustered": q["triples_mean"], "times": q["times_ratio"], "five_random": float(100 * (x[1] >= 5).mean()), "five_clustered": q["five_mean"], "five_up": q["five_up_mean"]})
    out["remake"] = span(rem); finish(out, "a3540_main.json")
    wcsv(RES / "by_spread.csv", by_sd); wcsv(RES / "by_spots.csv", by_k); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "charts.csv", [{"chart": c + 1, "triples_random": int(a[0][c]), "top_random": int(a[1][c]), "triples_clustered": int(b[0][c]), "top_clustered": int(b[1][c])} for c in range(CHARTS)])

    # 図1：見本（3点の並びの数が、それぞれの真ん中の図）
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.7)); pick = []
    for ax, p, v, q, c, n in ((axes[0], P, a, out["random"], BLUE, "でたらめ"), (axes[1], G, b, r, ORANGE, "5か所にかたまる")):
        k = int(np.nonzero(v[0] == q["q50"])[0][0]); pick.append(k + 1); chart(ax, p[k], "%s（%d枚目）\n3点の並び%d本" % (n, k + 1, v[0][k]), color=c, size=16)
    h = [plt.Line2D([], [], color=c, marker="o", ls="", ms=5, label=n) for c, n in ((BLUE, "でたらめに散らばる50個"), (ORANGE, "5か所にかたまる50個"))]
    fig.legend(handles=h, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.06)); save(fig, "a3540_sample.png", SRC % ("乱数の種 3537・3540", "3点の並びの数が真ん中の値になる図の、始めの1枚。幅は片側1"), y=-.07); out["sample_charts"] = pick

    # 図2：図ごとの3点の並び
    src = "乱数の種 3537・3540"; fig, ax = plt.subplots(figsize=(8.6, 4.2)); e = np.arange(20, 281, 5)
    for v, c, n in ((a[0], BLUE, "でたらめ"), (b[0], ORANGE, "5か所にかたまる")):
        ax.hist(np.minimum(v, 279), e, weights=np.full(CHARTS, 100 / CHARTS), color=c, alpha=.65, label="%s（平均%.1f本）" % (n, round_half_up(v.mean(), 1)))
    ax.set_xlim(20, 282); ax.set_xticks([50, 100, 150, 200, 250]); ax.set_xlabel("1枚の図の、3点の並びの数（本。280本以上は右端に入れた）"); ax.set_ylabel("図の割合（%）"); ax.legend(frameon=False); ax.set_title("かたまる図は3点の並びが多く、図ごとの振れも大きい")
    save(fig, "a3540_charts.png", SRC % (src, "点は50個、幅は片側1、どちらも10,000枚"), y=-.03)

    # 図3：散らばりとか所の数
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7), sharey="row"); fig.subplots_adjust(hspace=.32, wspace=.08)
    for col, (rows, key, lab) in enumerate(((by_sd, "spread", "かたまりの散らばり（標準偏差。5か所）"), (by_k, "spots", "かたまりの数（か所。標準偏差80）"))):
        k = np.arange(len(rows)); ax, bx = axes[0, col], axes[1, col]; bars(ax, k, [{"times_mean": q["times_ratio"], "times_low": q["times_low"], "times_high": q["times_high"]} for q in rows], "times", "%.2f", .05, color=ORANGE, width=.62, label="かたまる図"); ax.axhline(1, color=BLUE, lw=1.6, label="でたらめな図（1倍）")
        bars(bx, k, rows, "five", "%.1f", 1, color=ORANGE, edgecolor="white", hatch="///", width=.62, label="かたまる図"); bx.axhline(out["random"]["five_mean"], color=BLUE, lw=1.6, label="でたらめな図（%.2f%%）" % round_half_up(out["random"]["five_mean"], 2))
        for z in (ax, bx):
            z.set_xticks(k); z.set_xticklabels(["%d%s" % (q[key], "（主）" if q is r else "") for q in rows]); z.legend(frameon=False, fontsize=9.5)
        ax.set_ylim(0, 5); bx.set_ylim(0, 108); bx.set_xlabel(lab)
    axes[0, 0].set_ylabel("3点の並びの数（何倍か）"); axes[1, 0].set_ylabel("5点以上が乗る線のある図（%）"); fig.suptitle("ゆるく広がるほど、か所が多いほど、でたらめな図との差は小さくなる", y=.95)
    save(fig, "a3540_by_layout.png", SRC % (src, "点は50個、幅は片側1。（主）は10,000枚、ほかは4,000枚。細い線は平均の確かさの幅（95%）"), y=.02)
    finish(out, "a3540_main.json"); print(json.dumps({k: out[k] for k in out if k not in ("field_check",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
