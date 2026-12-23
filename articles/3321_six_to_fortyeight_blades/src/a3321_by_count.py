"""3321 重さが平均100・散らばり1の羽根をでたらめな順に付けると、残るかたよりの平均は、6枚・24枚・48枚でそれぞれいくつなのか？（羽根の並べ順）

答えは式で決まる。数えた値を式と照らし合わせ、付け方を変えたとき・全部の重さで割ったとき・1組ごとの振れを数える。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空のデータ（乱数の種 3321）"
REMAKE = tuple(332101 + i for i in range(5))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pct(v):
    """割合（%）と幅"""
    return mean_band(100.0 * v)


def ends(v):
    """組ごとの値の10%点・真ん中・90%点"""
    return [float(x) for x in np.quantile(v, (.1, .5, .9))]


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


COUNTS = (6, 12, 24, 48)


def point_formula(q, n):
    """式：でたらめに付けたかたよりの、小さい方から q の割合にあたる値（超える割合の式を逆に解いたもの）"""
    return SD * math.sqrt(-n * math.log(1 - q))


def main():
    out = {"field_check": checked()}
    W = make_blades(); o = {n: offset(W[:, :n]) for n in COUNTS}; a = {n: offset(alike_groups(W[:, :n])) for n in COUNTS}
    rows = []
    for n in COUNTS:
        m, b, e = mean_band(o[n]), mean_band(a[n]), ends(o[n])
        rows.append({"blades": n, "formula": mixed_formula(n), "mixed": m[0], "mixed_low": m[1], "mixed_high": m[2], "alike": b[0], "alike_low": b[1], "alike_high": b[2],
                     "point10": e[0], "point50": e[1], "point90": e[2], "formula_point10": point_formula(.1, n), "formula_point90": point_formula(.9, n),
                     "pct_of_all_weight": 100 * m[0] / (MEAN * n), "alike_pct_of_all_weight": 100 * b[0] / (MEAN * n)})
    out["by_count"] = rows
    out["times"] = {"24_over_6": ratio_band(o[24], o[6]), "48_over_24": ratio_band(o[48], o[24]), "formula_24_over_6": mixed_formula(24) / mixed_formula(6),
                    "formula_48_over_24": mixed_formula(48) / mixed_formula(24), "alike_48_over_6": ratio_band(a[48], a[6]), "alike_24_over_6": ratio_band(a[24], a[6])}
    out["set_by_set"] = {"48_smaller_than_6_pct": pct(o[48] < o[6]), "24_smaller_than_6_pct": pct(o[24] < o[6]), "alike_48_smaller_than_6_pct": pct(a[48] < a[6])}
    # ---- 羽根の重さの形 ----
    shapes = []
    for sh, nm in (("hill", "左右対称の山の形"), ("flat", "均しい"), ("tail", "重い側に長い")):
        V = W if sh == "hill" else make_blades(shape=sh)
        for n in COUNTS:
            m = mean_band(offset(V[:, :n])); shapes.append({"shape": nm, "blades": n, "mixed": m[0], "low": m[1], "high": m[2], "formula": mixed_formula(n)})
    out["shapes"] = shapes
    # ---- 作りどおりの確かめ：全部を5重くする、散らばりを2倍にする ----
    A = W[:, :BLADES]
    out["by_construction"] = {"same_when_all_5_heavier": bool(np.abs(offset(A + 5) - o[24]).max() < 1e-9),
                              "spread_doubled_mean": float(offset(MEAN + 2 * (A - MEAN)).mean())}
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        V = make_blades(s); v = {n: offset(V[:, :n]) for n in COUNTS}
        remake.append({"seed": s} | {f"mixed_{n}": float(v[n].mean()) for n in COUNTS} | {"24_over_6": float(v[24].mean() / v[6].mean()), "48_over_24": float(v[48].mean() / v[24].mean())}
                      | {f"alike_{n}": float(offset(alike_groups(V[:, :n], 2, s)).mean()) for n in COUNTS} | {"48_smaller_than_6_pct": float(100 * (v[48] < v[6]).mean())})
    out["remake"] = remake
    json.dump(out, open(RES / "a3321_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_count.csv", rows); write_csv(RES / "shapes.csv", shapes); write_csv(RES / "remake.csv", remake)
    edge = np.arange(0, 24.01, .5); h = {n: np.histogram(o[n], edge)[0] / SETS * 100 for n in (6, 24, 48)}
    write_csv(DATA / "set_by_set.csv", [{"from": float(edge[i]), "to": float(edge[i + 1])} | {f"pct_{n}": float(h[n][i]) for n in h} for i in range(len(edge) - 1)])

    # ---- 図1：枚数と、2つの付け方 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(4); w = .36
    for k, c, off, nm in (("mixed", ORANGE, -w / 2, "でたらめに付ける"), ("alike", BLUE, w / 2, "似た2枚を向かい合わせ")):
        ax.bar(x + off, [r[k] for r in rows], w, color=c, label=nm)
        for i, r in enumerate(rows):
            ax.errorbar(i + off, r[k], yerr=err((r[k], r[k + "_low"], r[k + "_high"])), fmt="none", ecolor=INK, lw=1, capsize=2)
            ax.text(i + off, r[k + "_high"] + .13, two(r[k]), ha="center", fontsize=9.5)
    for i, r in enumerate(rows): ax.plot([i - w - .03, i + .03], [r["formula"]] * 2, color=GRAY, lw=2.2, label="でたらめの式の値" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}枚" for n in COUNTS]); ax.set_ylim(0, 7.1); ax.set_ylabel("かたよりの平均（1枚の散らばりが1）")
    ax.set_title("枚数を増やすと、でたらめでは増え、似た2枚の向かい合わせでは減る"); ax.legend(loc="upper left", fontsize=9.5, frameon=False)
    save(fig, "a3321_by_count.png", SRC + "。20,000組の平均、細い線は95%の幅", y=-.01)

    # ---- 図2：1組ごとの振れ ----
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, n in zip(axes, (6, 24, 48)):
        r = rows[COUNTS.index(n)]; ax.bar(edge[:-1], h[n], .5, align="edge", color=ORANGE, ec="white", lw=.5)
        ax.axvline(r["mixed"], color=INK, lw=1.4); ax.plot([r["point10"], r["point90"]], [19.5] * 2, color=INK, lw=1.2, marker="|", ms=8)
        ax.text(17.8, 11, f"{n}枚　平均 {two(r['mixed'])}\n10%点 {two(r['point10'])}〜90%点 {two(r['point90'])}", ha="right", va="center", fontsize=10)
        ax.set_ylim(0, 21.5); ax.set_xlim(0, 18); ax.set_ylabel("組の割合（%）")
    axes[2].set_xlabel("1組ごとのかたより（0.5きざみ）"); axes[0].set_title("でたらめに付けた組は、同じ枚数でもかたよりが大きく振れる")
    save(fig, "a3321_set_by_set.png", SRC + "。縦の線は平均、横の線は10%点から90%点", y=.02)

    # ---- 図3：全部の重さで割る ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, k, yl, tt, top in ((axes[0], "mixed", "かたよりの平均", "大きさで見る", 7.2), (axes[1], "pct_of_all_weight", "かたよりの平均÷全部の重さ（%）", "全部の重さで割って見る", .43)):
        v = [r[k] for r in rows]; ax.bar(x, v, .6, color=ORANGE); ax.set_ylim(0, top)
        for i, q in enumerate(v): ax.text(i, q + top * .015, two(q, 2 if k == "mixed" else 3) + ("" if k == "mixed" else "%"), ha="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{n}枚" for n in COUNTS]); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
    fig.suptitle("でたらめに付けたとき：割って見ると、枚数が多いほど小さい", y=.97); fig.tight_layout()
    save(fig, "a3321_share_of_weight.png", SRC + "。全部の重さは100×枚数とした", y=-.01)


if __name__ == "__main__":
    main()
