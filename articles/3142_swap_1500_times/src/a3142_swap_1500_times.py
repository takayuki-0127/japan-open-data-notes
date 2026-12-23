"""記事3142：丸を1,500回入れかえると、線20本・40本・60本の交差は元の何%まで減るか"""
NO = 3142
import csv, json
import numpy as np
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, FIELD_SEED, FIELD_EXPECTED, UNIT, links_random, links_groups,
                    links_center, start_places, tries, spots_circle, spots_grid, make_table, crossings, codes, count_pairs, improve,
                    mean_band, ratio_band, q_inv, round_half_up, field_check, rounded)

SEEDS = (314101, 314102, 314103, 314104, 314105)          # 場の作り直し5通り
SRC = "出典：作成者が置いた架空のデータ（記事%d、乱数の種 3141）。" % NO


def r4(x):
    return round_half_up(x, 4)


def show(x, nd=1):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def mean3(v):
    """平均と幅の下・上"""
    return [r4(x) for x in mean_band(v)]


def ratio3(a, b, k=1.0):
    """合計どうしの割り算と幅の下・上。k=100 なら%"""
    return [r4(k * x) for x in ratio_band(a, b)]


def less3(a, b):
    """a は b より何%少ないか、と幅の下・上"""
    r, lo, hi = ratio_band(a, b)
    return [r4(100 * (1 - r)), r4(100 * (1 - hi)), r4(100 * (1 - lo))]


def points(v, qs=(.1, .5, .9)):
    return [r4(q_inv(v, q)) for q in qs]


def pct(mask):
    return r4(100 * float(np.mean(mask)))


def expect(T, m):
    """式：でたらめな m 本の交差の平均＝線の組の数×（同じ見込みで選んだ2組の線が交わる割合）"""
    x = T["cross"]; k = len(x)
    return m * (m - 1) / 2 * float(x.sum()) / (k * (k - 1))


def span(v):
    return [min(v), max(v)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def write_json(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def draw_links(ax, S, E1, p1, color):
    """1枚の図を描き、交差に小さい×を付ける。付けた×の数（2本の線の組ごとに1つ）を返す"""
    Z = S / UNIT; T = make_table(S); c = codes(E1[None], p1[None], T)[0]; n = 0
    A, B = Z[p1[E1[:, 0]]], Z[p1[E1[:, 1]]]
    for a, b in zip(A, B):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.1, zorder=1)
    for i in range(len(E1)):
        for j in range(i):
            if T["cross"][c[i], c[j]]:
                d, e = B[i] - A[i], B[j] - A[j]; w = A[j] - A[i]
                t = (w[0] * e[1] - w[1] * e[0]) / (d[0] * e[1] - d[1] * e[0]); x = A[i] + t * d; n += 1
                ax.plot(*x, marker="x", ms=3.6, mew=.8, color=INK, zorder=2)
    ax.scatter(*Z.T, s=95, color=INK, zorder=3); ax.set_aspect("equal"); ax.axis("off"); ax.margins(.06)
    return n


LINE_SET = (20, 40, 60)
RESTARTS = tuple(range(314200, 314210))                 # 始めの並びと試す順を替える10通り


def one(m, seed=FIELD_SEED, S=None, marks=(1500,), equal=True):
    """始めと、marks の回数だけ試したあとの交差の数［図］"""
    T = make_table(spots_circle() if S is None else S); E, p = links_random(m, seed=seed), start_places(seed=seed)
    q = improve(E, p, T, *tries(moves=max(marks), seed=seed), marks=marks, equal=equal)
    return {0: crossings(E, p, T), **{t: crossings(E, z, T) for t, z in q.items()}}, q


def draw_key(fig, *lines):
    """見本の図の凡例（線の色と、交差の印）"""
    h = [plt.Line2D([], [], color=c, lw=1.6, label=nm) for c, nm in lines] + [plt.Line2D([], [], color=INK, marker="x", ms=5, ls="none", label="交差")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=10, bbox_to_anchor=(.5, .07))


def main():
    out = {"field_check": check_field(), "main": {}, "cases": {}}; C = make_table(spots_circle()); keep = {}
    for m in LINE_SET:
        c, q = one(m, marks=(1500, 3000, 6000)); keep[m] = c, q; x, y = c[0], c[1500]
        out["main"][str(m)] = {"start": mean3(x), "start_formula": r4(expect(C, m)), "after_1500": mean3(y), "left_pct": ratio3(y, x, 100), "fewer": mean3(x - y), "zero_figures_pct": pct(y == 0), "after_min_max": [int(y.min()), int(y.max())],
                               "per_figure_left_pct_p10_p50_p90": points(100 * y / x), "per_figure_left_pct_min_max": points(100 * y / x, (0, 1)), "after_p10_p50_p90": points(y)}
        d = out["cases"][str(m)] = {"moves3000": ratio3(c[3000], x, 100), "moves6000": ratio3(c[6000], x, 100)}
        d["only_when_fewer"] = ratio3(one(m, equal=False)[0][1500], x, 100); g = one(m, S=spots_grid())[0]; d["grid"] = ratio3(g[1500], g[0], 100)
        E = links_random(m); L = np.stack([crossings(E, improve(E, start_places(seed=s), C, *tries(seed=s), marks=(1500,))[1500], C) for s in RESTARTS])
        d["best_of_10"] = ratio3(L.min(0), x, 100); d["best_of_10_count"] = mean3(L.min(0)); d["one_of_10_range_pct"] = span([ratio3(k, x, 100)[0] for k in L])
        d["best_of_10_fewer_than_main_pct"] = pct(L.min(0) < y); d["best_of_10_minus_main"] = mean3(L.min(0) - y); d["within_figure_max_minus_min"] = mean3(L.max(0) - L.min(0))
    rk = {str(m): [] for m in LINE_SET}
    for s in SEEDS:
        for m in LINE_SET:
            c = one(m, seed=s)[0]; rk[str(m)].append(ratio3(c[1500], c[0], 100)[0])
    out["remake_left_pct"] = rk; out["remake_range"] = {k: span(v) for k, v in rk.items()}
    write_json(out)
    write_csv(RES / "cases.csv", [{"lines": m, "case": k, "left_pct": v[0], "low": v[1], "high": v[2]} for m in LINE_SET for k, v in [("main", out["main"][str(m)]["left_pct"])] + [(k, out["cases"][str(m)][k]) for k in ("moves3000", "moves6000", "only_when_fewer", "best_of_10", "grid")]])
    write_csv(DATA / "crossings_per_figure.csv", [{"figure": i + 1, **{f"lines{m}_{nm}": int(keep[m][0][t][i]) for m in LINE_SET for t, nm in ((0, "start"), (1500, "after1500"))}} for i in range(1000)])

    # 図1：始めと後の交差の数
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    for i, m in enumerate(LINE_SET):
        for d, k, col, nm in ((-.2, "start", ORANGE, "でたらめな始めの並び"), (.2, "after_1500", BLUE, "1,500回入れかえた後")):
            b = out["main"][str(m)][k]; ax.bar(i + d, b[0], width=.38, color=col, label=nm if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4)
            ax.text(i + d, b[2] + 8, show(b[0]) + (f"\n（元の{show(out['main'][str(m)]['left_pct'][0])}%）" if d > 0 else ""), ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"線{m}本" for m in LINE_SET]); ax.set_ylim(0, 540); ax.set_ylabel("交差の数（か所、1,000枚の平均）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("線が多いほど、残る割合も減る数も大きい"); save(fig, f"a{NO}_start_after.png", SRC + "丸20個・円の上。細い縦線は95%の幅", y=-.02)

    # 図2：1枚目の見本
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 5)); E = links_random(); c, q = keep[40]
    for ax, z, t, col, nm in ((axs[0], start_places(), 0, ORANGE, "始め"), (axs[1], q[1500], 1500, BLUE, "1,500回後")):
        n = draw_links(ax, spots_circle(), E[0], z[0], col); assert n == c[t][0]; ax.set_title(f"{nm}：交差{n}か所", fontsize=12)
    fig.suptitle("1枚目の図（線40本）。つながりは同じで、丸の置き場所だけが違う", fontsize=13, y=.97); draw_key(fig, (ORANGE, "線（でたらめな始めの並び）"), (BLUE, "線（1,500回入れかえた後）")); save(fig, f"a{NO}_sample.png", SRC + "丸20個・円の上", y=.07)

    # 図3：試し方を変える
    ks = (("main", "主な決まり（1,500回）"), ("moves6000", "6,000回まで試す"), ("only_when_fewer", "減るときだけ動かす"), ("best_of_10", "10通り試して\nいちばん少ない図"), ("grid", "円でなく格子に並べる"))
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    for ax, m in zip(axs, LINE_SET):
        for i, (k, nm) in enumerate(ks):
            b = out["main"][str(m)]["left_pct"] if k == "main" else out["cases"][str(m)][k]; ax.barh(-i, b[0], height=.6, color=BLUE, label="入れかえた後" if i == 0 else None); ax.plot(b[1:], [-i, -i], color=INK, lw=1.3); ax.text(b[2] + .9, -i, f"{show(b[0], 2)}%", va="center", fontsize=10)
        ax.set_xlim(0, 56); ax.set_title(f"線{m}本", fontsize=12); ax.set_xlabel("残る交差（元の何%）")
    axs[0].legend(frameon=False, fontsize=10, loc="center right"); axs[0].set_yticks([-i for i in range(5)]); axs[0].set_yticklabels([k[1] for k in ks]); fig.suptitle("1,500回後の値は、いちばん少ない数ではない", fontsize=13, y=1.0)
    save(fig, f"a{NO}_other_ways.png", SRC + "細い横線は95%の幅。格子の「元」は格子の始めの並び", y=-.03)
    print("all_equal", out["field_check"]["all_equal"]); print(json.dumps({k: x for k, x in out.items() if k != "field_check"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
