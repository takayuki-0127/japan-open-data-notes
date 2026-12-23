"""記事3144：同じ40本のつながりを格子に並べると、円の上より交差は何割少ないか。重なりと丸の上の数え方で変わる分"""
NO = 3144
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


SHIFTS = (.05, .1, .2)


def shifted(w, *more):
    """格子の各丸を、縦横それぞれ ±w の中ででたらめにずらした場所（どの図でも同じずらし方）"""
    u = np.random.default_rng([NO, int(round(w * 100)), *more]).random((20, 2))
    return spots_grid() + np.rint((u - .5) * 2 * w * 1e6).astype(np.int64)


def draw_key(fig, *lines):
    """見本の図の凡例（線の色と、交差の印）"""
    h = [plt.Line2D([], [], color=c, lw=1.6, label=nm) for c, nm in lines] + [plt.Line2D([], [], color=INK, marker="x", ms=5, ls="none", label="交差")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=10, bbox_to_anchor=(.5, .07))


def main():
    out = {"field_check": check_field()}; C, G = make_table(spots_circle()), make_table(spots_grid()); E, p = links_random(), start_places(); a, b = tries()
    x, k = crossings(E, p, C), codes(E, p, G); y, l, o = count_pairs(k, G["cross"]), count_pairs(k, G["lap"]), G["over"][k].sum(1); d = 100 * (1 - y / x)
    out["main"] = {"circle": mean3(x), "grid": mean3(y), "less_pct": less3(y, x), "fewer": mean3(x - y), "grid_fewer_figures_pct": pct(y < x), "formula": {"circle": r4(expect(C, 40)), "grid": r4(expect(G, 40)), "less_pct": r4(100 * (1 - expect(G, 40) / expect(C, 40)))}, "per_figure_less_pct_p10_p50_p90": points(d), "per_figure_less_pct_min_max": points(d, (0, 1))}
    out["counting"] = {"lap": mean3(l), "over": mean3(o), "less_with_lap_pct": less3(y + l, x), "less_with_lap_and_over_pct": less3(y + l + o, x)}
    T5 = {w: make_table(shifted(w)) for w in SHIFTS}; z = {w: codes(E, p, T5[w]) for w in SHIFTS}
    out["shift"] = {f"{w:.2f}": {"grid": mean3(crossings(E, p, T5[w])), "lap": r4(count_pairs(z[w], T5[w]["lap"]).mean()), "over": r4(T5[w]["over"][z[w]].sum(1).mean()), "less_pct": less3(crossings(E, p, T5[w]), x), "less_formula_pct": r4(100 * (1 - expect(T5[w], 40) / expect(C, 40)))} for w in SHIFTS}
    # ずらし方を100通り替える（式の値だけ）
    f = np.array([100 * (1 - expect(make_table(shifted(.05, i)), 40) / expect(C, 40)) for i in range(1, 101)])
    out["shift_005_100ways_formula_less_pct"] = {"mean": r4(f.mean()), "min_max": [r4(f.min()), r4(f.max())], "p10_p50_p90": points(f)}

    # 1,500回入れかえた後
    go = lambda T: improve(E, p, T, a, b, marks=(1500,))[1500]
    u = crossings(E, go(C), C); q = go(G); kc = codes(E, q, G); v, vl, vo = count_pairs(kc, G["cross"]), count_pairs(kc, G["lap"]), G["over"][kc].sum(1)
    H = dict(G, cross=G["cross"] | G["lap"]); s = crossings(E, go(H), H); j = crossings(E, go(T5[.05]), T5[.05])
    out["after_1500"] = {"circle": mean3(u), "grid": mean3(v), "less_pct": less3(v, u), "grid_lap": mean3(vl), "grid_over": mean3(vo), "less_with_lap_pct": less3(v + vl, u), "less_with_lap_and_over_pct": less3(v + vl + vo, u),
                         "lap_as_crossing": {"grid": mean3(s), "less_pct": less3(s, u)}, "shift_0.05": {"grid": mean3(j), "less_pct": less3(j, u)}}
    # 置き方を変える
    out["cases"] = {}
    for nm, m, n, r, c in (("lines20", 20, 20, 4, 5), ("lines60", 60, 20, 4, 5), ("nodes12_3x4", 40, 12, 3, 4), ("nodes30_5x6", 40, 30, 5, 6), ("nodes40_5x8", 40, 40, 5, 8), ("grid2x10", 40, 20, 2, 10)):
        e, h, T, D = links_random(m, n), start_places(n), make_table(spots_grid(r, c)), make_table(spots_circle(n)); g, w = crossings(e, h, T), crossings(e, h, D); t = count_pairs(codes(e, h, T), T["lap"])
        out["cases"][nm] = {"circle": mean3(w), "grid": mean3(g), "lap": mean3(t), "less_pct": less3(g, w), "less_with_lap_pct": less3(g + t, w)}
    out["remake"] = []
    for i in SEEDS:
        e, h = links_random(seed=i), start_places(seed=i); a2, b2 = tries(seed=i); w, g, t = crossings(e, h, C), crossings(e, h, G), crossings(e, h, T5[.05])
        w2, g2 = (crossings(e, improve(e, h, T, a2, b2, marks=(1500,))[1500], T) for T in (C, G)); out["remake"].append({"seed": i, "less_pct": less3(g, w)[0], "less_shift_0.05_pct": less3(t, w)[0], "less_after_1500_pct": less3(g2, w2)[0]})
    out["remake_range"] = {n: span([r[n] for r in out["remake"]]) for n in ("less_pct", "less_shift_0.05_pct", "less_after_1500_pct")}
    write_json(out)
    M, K, A = out["main"], out["counting"], out["after_1500"]
    ways = [("start", "cross_only", M["less_pct"]), ("start", "with_lap", K["less_with_lap_pct"]), ("start", "with_lap_and_over", K["less_with_lap_and_over_pct"])] + [("start", f"shift_{w:.2f}", out["shift"][f"{w:.2f}"]["less_pct"]) for w in SHIFTS]
    ways += [("after_1500", "cross_only", A["less_pct"]), ("after_1500", "with_lap", A["less_with_lap_pct"]), ("after_1500", "with_lap_and_over", A["less_with_lap_and_over_pct"]), ("after_1500", "lap_as_crossing", A["lap_as_crossing"]["less_pct"]), ("after_1500", "shift_0.05", A["shift_0.05"]["less_pct"])]
    write_csv(RES / "ways_of_counting.csv", [{"when": s0, "way": w, "less_pct": r[0], "low": r[1], "high": r[2]} for s0, w, r in ways])
    write_csv(DATA / "crossings_per_figure.csv", [{"figure": i + 1, "circle": int(x[i]), "grid": int(y[i]), "grid_lap": int(l[i]), "grid_over": int(o[i]), "circle_after1500": int(u[i]), "grid_after1500": int(v[i])} for i in range(len(x))])

    # 図1：見本
    fig, axs = plt.subplots(1, 2, figsize=(10, 5), gridspec_kw={"width_ratios": (1, 1.15)})
    for ax, S, val, nm in ((axs[0], spots_circle(), x[0], "円の上"), (axs[1], spots_grid(), y[0], "格子")):
        n = draw_links(ax, S, E[0], p[0], ORANGE); assert n == val; ax.set_title(f"{nm}：交差{n}か所" + (f"（ほかに重なり{l[0]}、丸の上{o[0]}か所）" if nm == "格子" else ""), fontsize=11.5)
    fig.suptitle("1枚目の図。つながりは同じ40本で、並べ方だけが違う", fontsize=13, y=.97); draw_key(fig, (ORANGE, "線（でたらめな始めの並び）")); save(fig, f"a{NO}_sample.png", SRC + "3本が1点で会う所は、交差の印が重なる", y=.07)

    # 図2：数え方で変わる
    rows = (("交差だけ（主）", M["less_pct"], ORANGE), ("重なりも足す", K["less_with_lap_pct"], ORANGE), ("重なりと丸の上も足す", K["less_with_lap_and_over_pct"], ORANGE), ("丸を縦横±0.05の中でずらす", out["shift"]["0.05"]["less_pct"], ORANGE),
            ("交差だけ", A["less_pct"], BLUE), ("重なりも足す", A["less_with_lap_pct"], BLUE), ("重なりと丸の上も足す", A["less_with_lap_and_over_pct"], BLUE), ("重なりも交差に数えて減らす", A["lap_as_crossing"]["less_pct"], BLUE), ("丸を±0.05の中でずらした場所", A["shift_0.05"]["less_pct"], BLUE))
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    for i, (nm, r, col) in enumerate(rows):
        t = -i - (.5 if i > 3 else 0); ax.barh(t, r[0], height=.64, facecolor="white", edgecolor=col, lw=2.2, label={0: "でたらめな始めの並びどうし", 4: "1,500回入れかえた後どうし"}.get(i)); ax.plot(r[1:], [t, t], color=INK, lw=1.4); ax.text(max(r[2], 0) + 1.2, t, f"{show(r[0])}%" if r[0] > 0 else f"{show(-r[0])}%多い", va="center", fontsize=10.5)
    ax.set_yticks([-i - (.5 if i > 3 else 0) for i in range(len(rows))]); ax.set_yticklabels([r[0] for r in rows]); ax.axvline(0, color=INK, ls=":", lw=1.4); ax.set_xlim(-12, 104); ax.set_xlabel("格子の交差は、円の上より何%少ないか"); ax.legend(frameon=False, fontsize=10, loc="upper right"); ax.set_title("格子で少ない割合は、重なりの数え方と丸のわずかなずれで変わる")
    save(fig, f"a{NO}_ways.png", SRC + "丸20個・線40本。細い横線は95%の幅。0より左は、格子の方が多い", y=-.02)

    # 図3：円と格子、始めと後
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, (c1, g1, col, nm) in enumerate(((M["circle"], M["grid"], ORANGE, "始め"), (A["circle"], A["grid"], BLUE, "1,500回後"))):
        for d1, r, fc, w in ((-.2, c1, col, "円の上"), (.2, g1, "white", "格子")):
            ax.bar(i + d1, r[0], width=.36, facecolor=fc, edgecolor=col, lw=2.2, label=f"{nm}・{w}"); ax.plot([i + d1] * 2, r[1:], color=INK, lw=1.4); ax.text(i + d1, r[2] + 4, show(r[0]), ha="center", fontsize=11)
    ax.set_xticks((0, 1)); ax.set_xticklabels(("でたらめな始めの並び", "1,500回入れかえた後")); ax.set_ylim(0, 245); ax.set_ylabel("交差の数（か所、1,000枚の平均）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("同じ40本のつながりの交差（重なりは数えない）")
    save(fig, f"a{NO}_circle_grid.png", SRC + "丸20個・線40本。細い縦線は95%の幅", y=-.02)
    print("all_equal", out["field_check"]["all_equal"]); print(json.dumps({n: t for n, t in out.items() if n != "field_check"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
