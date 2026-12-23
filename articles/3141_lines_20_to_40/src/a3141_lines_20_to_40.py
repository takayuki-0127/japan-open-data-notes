"""記事3141：線を20本から40本に増やすと、交差の数は平均何倍になるか。式の値と、1枚ごとの倍率の散らばり"""
NO = 3141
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


LINE_SET = (10, 20, 30, 40, 60, 80)


def times(m2, m1, n=20, S=None, seed=FIELD_SEED):
    """線 m1 本と m2 本の交差の数［図］。m1 本は m2 本の頭"""
    T = make_table(spots_circle(n) if S is None else S); p = start_places(n, seed)
    return crossings(links_random(m1, n, seed), p, T), crossings(links_random(m2, n, seed), p, T)


def draw_key(fig, *lines):
    """見本の図の凡例（線の色と、交差の印）"""
    h = [plt.Line2D([], [], color=c, lw=1.6, label=nm) for c, nm in lines] + [plt.Line2D([], [], color=INK, marker="x", ms=5, ls="none", label="交差")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=10, bbox_to_anchor=(.5, .07))


def main():
    out = {"field_check": check_field()}
    C = make_table(spots_circle()); p = start_places(); v = {m: crossings(links_random(m), p, C) for m in LINE_SET}
    f = {m: expect(C, m) for m in LINE_SET}
    out["by_lines"] = {str(m): {"mean": mean3(v[m]), "formula": r4(f[m]), "p10_p50_p90": points(v[m])} for m in LINE_SET}
    out["line_pairs"] = {str(m): m * (m - 1) // 2 for m in LINE_SET}
    out["main"] = {"times_40_over_20": ratio3(v[40], v[20]), "formula": r4(f[40] / f[20])}
    out["other_lines"] = {"60_over_40": {"times": ratio3(v[60], v[40]), "formula": r4(f[60] / f[40])}, "80_over_40": {"times": ratio3(v[80], v[40]), "formula": r4(f[80] / f[40])}}

    # 1枚ごとの倍率
    q = v[40] / v[20]; F = f[40] / f[20]
    out["per_figure"] = {"min_p10_p50_p90_max": points(q, (0, .1, .5, .9, 1)), "within_10pct_of_formula_pct": pct(np.abs(q / F - 1) <= .1), "under_3_pct": pct(q < 3), "over_5_pct": pct(q > 5),
                         "corr_with_20lines": r4(np.corrcoef(v[20], q)[0, 1])}
    o = np.argsort(v[20], kind="stable").reshape(5, -1)            # 20本のときの交差が少ない順に200枚ずつ
    rows = [{"group": i + 1, "cross20_min": int(v[20][k].min()), "cross20_max": int(v[20][k].max()), "cross20_mean": r4(v[20][k].mean()), "cross40_mean": r4(v[40][k].mean()),
             "times": ratio3(v[40][k], v[20][k])[0], "times_low": ratio3(v[40][k], v[20][k])[1], "times_high": ratio3(v[40][k], v[20][k])[2]} for i, k in enumerate(o)]
    out["by_cross20"] = rows; write_csv(RES / "by_cross20.csv", rows)

    # 置き方を変える
    G = spots_grid(); out["cases"] = {}
    for nm, kw in (("nodes10", {"n": 10}), ("nodes40", {"n": 40}), ("grid", {"S": G})):
        a, b = times(40, 20, **kw); out["cases"][nm] = {"lines20": mean3(a), "lines40": mean3(b), "times": ratio3(b, a)}
    a, b = tries(); w = {}
    for m in (20, 40):
        e = links_random(m); w[m] = crossings(e, improve(e, p, C, a, b, marks=(1500,))[1500], C)
    out["after_1500"] = {"lines20": mean3(w[20]), "lines40": mean3(w[40]), "times": ratio3(w[40], w[20])}
    out["remake"] = [{"seed": s, "times": ratio3(*times(40, 20, seed=s)[::-1])[0]} for s in SEEDS]; out["remake_range"] = span([x["times"] for x in out["remake"]])
    write_json(out)
    write_csv(DATA / "crossings_per_figure.csv", [{"figure": i + 1, **{f"lines{m}": int(v[m][i]) for m in LINE_SET}, "times_40_over_20": r4(q[i])} for i in range(len(q))])

    # 図1：見本
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 5)); E = links_random()
    for ax, m in zip(axs, (20, 40)):
        n = draw_links(ax, spots_circle(), E[0, :m], p[0], ORANGE); assert n == v[m][0]; ax.set_title(f"線{m}本：交差{n}か所", fontsize=12)
    fig.suptitle(f"1枚目の図。線は2倍、交差は{show(q[0], 2)}倍", fontsize=13, y=.97); draw_key(fig, (ORANGE, "線（でたらめな始めの並び）"))
    save(fig, f"a{NO}_sample.png", SRC + "丸20個、円の上", y=.07)

    # 図2：線の数と交差
    fig, ax = plt.subplots(figsize=(8.4, 4.9)); x = np.arange(2, 85)
    ax.plot(x, x * (x - 1) / 6 * f[40] / 260, color=GRAY, lw=2, label="式の値（線の組の数に比例）")
    ax.plot(LINE_SET, [v[m].mean() for m in LINE_SET], "o", ms=8, color=ORANGE, label="数えた値（1,000枚の平均）"); ax.vlines(LINE_SET, [q_inv(v[m], .1) for m in LINE_SET], [q_inv(v[m], .9) for m in LINE_SET], color=INK, lw=1.3, label="1枚ごとの10%点〜90%点")
    for m in LINE_SET:
        ax.annotate(show(v[m].mean()), (m, v[m].mean()), xytext=(-9, 6), textcoords="offset points", ha="right", fontsize=10.5)
    ax.set_xlim(0, 86); ax.set_ylim(0, 1000); ax.set_xticks(LINE_SET); ax.set_xlabel("線の数（丸20個・円の上）"); ax.set_ylabel("交差の数（か所）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("でたらめな並びの交差は、線の組の数の式どおりに増える"); save(fig, f"a{NO}_by_lines.png", SRC, y=-.02)

    # 図3：1枚ごとの倍率
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); ax.hist(q, bins=np.arange(2.4, 9.01, .2), color=ORANGE, edgecolor="white", label="1枚ごとの倍率（1,000枚）")
    ax.axvline(F, color=GRAY, lw=2.2, label=f"式の値（{show(F, 2)}倍）"); lo, hi = q_inv(q, .1), q_inv(q, .9)
    for t, nm in ((lo, "10%点"), (hi, "90%点")):
        ax.axvline(t, color=INK, ls=":", lw=1.5); ax.text(t + (.05 if t == hi else -.05), ax.get_ylim()[1] * .97, f"{nm}\n{show(t, 2)}倍", ha="left" if t == hi else "right", va="top", fontsize=10)
    ax.set_xlabel("線40本の交差÷線20本の交差（同じ図に20本足す）"); ax.set_ylabel("図の枚数"); ax.legend(frameon=False, loc="center right"); ax.set_title("平均は約4.1倍でも、1枚ごとには3倍台から5倍台まで散らばる")
    save(fig, f"a{NO}_per_figure.png", SRC + "丸20個・円の上", y=-.02)
    print("all_equal", out["field_check"]["all_equal"]); print(json.dumps({k: x for k, x in out.items() if k != "field_check"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
