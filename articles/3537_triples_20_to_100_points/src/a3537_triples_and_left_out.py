"""3537 でたらめに置いた点が20個から100個へ5倍になると、3点がほぼ一直線に並ぶ組は何倍になり、どの組にも入らない点は20個・50個・100個のとき何%ずつ残るのか？（一直線に並ぶ点）

共通の場（場の種3537）の架空の図を使う。幅・点の数・散らばり方を変えた確かめも数える。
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


def lonely(points, w=WIDTH):
    """3点の並びのどれにも入らない点の数［図］"""
    out = np.zeros(len(points), int); n = points.shape[1]; i, j = pairs(n)
    for c, p in enumerate(points):
        a, k = triples(p, w); s = np.zeros(n, bool); s[i[a]] = s[j[a]] = s[k] = True; out[c] = n - s.sum()
    return out


def row(n, points, w=WIDTH):
    t = scan(points, (w,))[0][:, 0]; x = lonely(points, w)
    return {"points": n, "width": float(w), "charts": len(points), **flat("triples", bd(t)), "formula": float(triple_formula(n, w)), "per_point": float(3 * t.mean() / n), **flat("left_pct", pct(x / n)),
            "left_total": int(x.sum()), "points_total": int(len(points) * n), **flat("no_triple_charts_pct", pct(t == 0))}, t, x


def main():
    out = start_results(); keep = {n: row(n, random_points(FIELD_SEED, n)) for n in (20, 50, 100)}; r, t, x = [{n: keep[n][k] for n in keep} for k in range(3)]
    out["main"] = {str(n): r[n] for n in r}
    out["times_20_to_100"] = times(t[100], t[20]); out["times_formula"] = float(triple_formula(100) / triple_formula(20)); out["times_20_to_50"] = times(t[50], t[20])
    out["without_c"] = [without_c(lambda p: (*scan(p, plain=not common._LIB), lonely(p)), random_points(FIELD_SEED, n, 20)) for n in (20, 50, 100)]
    more = [row(n, random_points(FIELD_SEED, n, 5000))[0] for n in (30, 40, 70)]; by_n = sorted(list(r.values()) + more, key=lambda q: q["points"]); out["by_points"] = by_n
    by_w, tw = [], []
    for w in (.2, .5, 1., 2.):
        z = {n: row(n, random_points(FIELD_SEED, n, 3000), w) for n in (20, 50, 100)} if w != 1. else keep
        by_w += [z[n][0] for n in z]; tw.append({"width": w, **times(z[100][1], z[20][1])})
    out["by_width"] = by_w; out["times_by_width"] = tw
    g = {n: row(n, clustered_points([3537, 1, n], n=n, charts=3000)) for n in (20, 50, 100)}; out["clustered"] = [g[n][0] for n in g]; out["clustered_times"] = times(g[100][1], g[20][1], False)
    rem = []
    for s in REMAKES:
        z = {n: row(n, random_points(s, n)) for n in (20, 50, 100)}
        rem.append({"seed": s, "times": times(z[100][1], z[20][1])["ratio"], **{"triples_%d" % n: z[n][0]["triples_mean"] for n in z}, **{"left_pct_%d" % n: z[n][0]["left_pct_mean"] for n in z}})
    out["remake"] = span(rem); finish(out, "a3537_main.json")
    wcsv(RES / "by_points.csv", by_n); wcsv(RES / "by_width.csv", by_w); wcsv(RES / "clustered.csv", out["clustered"]); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "charts.csv", [{"chart": c + 1, **{"triples_%d" % n: int(t[n][c]) for n in t}, **{"left_%d" % n: int(x[n][c]) for n in x}} for c in range(2000)])
    p1 = random_points(FIELD_SEED, 100, 1)[0]; wcsv(DATA / "chart1_points.csv", [{"point": k + 1, "x": float(a), "y": float(b)} for k, (a, b) in enumerate(p1)])

    # 図1：入らない点
    src = SRC % ("乱数の種 3537", "細い線は平均の確かさの幅（95%）"); fig, ax = plt.subplots(figsize=(8.6, 4.4)); k = np.arange(len(by_n))
    bars(ax, k, by_n, "left_pct", "%.2f", .6, color=BLUE, width=.62, label="どの3点の並びにも入らない点"); ax.texts[-1].set_text("0.0002")
    ax.set_xticks(k); ax.set_xticklabels(["%d個" % q["points"] for q in by_n]); ax.set_xlabel("図に置いた点の数（横の間隔は等しくない）"); ax.set_ylabel("入らない点の割合（%）"); ax.set_ylim(0, 70); ax.legend(frameon=False)
    ax.set_title("幅が片側1なら、50個で大半の点がどこかの並びに入る"); save(fig, "a3537_left_out.png", src + "。30・40・70個は5,000枚、ほかは10,000枚")

    # 図2：幅を変えたときの入らない点
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4), sharey=True)
    for ax, n in zip(axes, (20, 50, 100)):
        q = [z for z in by_w if z["points"] == n]; bars(ax, np.arange(4), q, "left_pct", "%.2f", .8, color=BLUE, width=.62, label="入らない点")
        ax.set_xticks(range(4)); ax.set_xticklabels(["0.2", "0.5", "1（主）", "2"]); ax.set_title("点が%d個" % n, fontsize=12); ax.set_xlabel("線の幅（片側）"); ax.set_ylim(0, 104)
    axes[2].texts[2].set_text("0.0002"); axes[2].texts[3].set_text("0"); axes[0].set_ylabel("入らない点の割合（%）"); axes[2].legend(frameon=False); fig.suptitle("幅を狭くすると、100個でも入らない点が残る", y=1.02)
    save(fig, "a3537_by_width.png", src + "。幅1は10,000枚、ほかは3,000枚", y=-.03)

    # 図3：3点の並びの数と式
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); q = [r[n] for n in (20, 50, 100)]; k = np.arange(3); bars(ax, k - .19, q, "triples", "%.1f", 6, color=BLUE, width=.36, label="数えた値"); ax.bar(k + .19, [z["formula"] for z in q], color=GRAY, width=.36, label="式の値")
    for a, z in zip(k, q):
        ax.text(a + .19, z["formula"] + 6, "%.1f" % round_half_up(z["formula"], 1), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(k); ax.set_xticklabels(["20個", "50個", "100個"]); ax.set_xlabel("図に置いた点の数"); ax.set_ylabel("1枚あたりの3点の並び（本）"); ax.set_ylim(0, 580); ax.legend(frameon=False, loc="upper left"); ax.set_title("3点の並びの数は、式の値とほぼ同じ")
    save(fig, "a3537_triples_formula.png", src + "。幅は片側1、10,000枚の平均")

    # 図4：1枚目の図の見本
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, n in zip(axes, (20, 50, 100)):
        p = p1[:n]; i, j = pairs(n); a, m = triples(p); s = np.zeros(n, bool); s[i[a]] = s[j[a]] = s[m] = True
        for z in np.unique(a):
            ax.plot(p[[i[z], j[z]], 0], p[[i[z], j[z]], 1], color=INK, lw=.5, alpha=.6 if n < 100 else .25, zorder=1)
        chart(ax, p, "%d個：3点の並び%d本、入らない点%d個" % (n, len(a), n - s.sum()), ring=s, size=12)
    h = [plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=4, label="点"), plt.Line2D([], [], color=INK, marker="o", mfc="none", ls="", ms=8, label="3点の並びに入る点"), plt.Line2D([], [], color=INK, lw=.8, label="3点の並び（両端を結ぶ）")]
    fig.legend(handles=h, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.07)); save(fig, "a3537_sample.png", SRC % ("乱数の種 3537", "1枚目の図の始めの20・50・100個。幅は片側1"), y=-.08)
    print(json.dumps({k: out[k] for k in out if k not in ("by_points", "by_width")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
