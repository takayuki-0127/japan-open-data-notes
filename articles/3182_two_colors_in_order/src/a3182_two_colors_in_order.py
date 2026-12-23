"""3182 同じ場所に重なる2色を5,000個ずつ色の順に打つと、先に打った色の見える面積は、後の色の何割なのか（点の重なり）

2色とも同じ1つの山から取り、先の色を全部打ってから後の色を打つ。面積の比は近い式の値と、200枚で数えた値を並べる。見える点の割合は数えて出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hill, make_order, one_hill, paint, mean_band, ratio_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    HILL, SIZE, RES, DATA, BLUE, ORANGE, GRAY, INK)

N = 5000                                 # それぞれの色の点の数
REDO = [FIELD_SEED * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚。どちらの色も広がり60画素"


def f4(x, nd=4):
    """図の数字（四捨五入で小数 nd 桁）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def tidy(o):
    """json や csv に書く前に、小数を四捨五入で6桁にそろえる"""
    if isinstance(o, dict): return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tidy(v) for v in o]
    return round_half_up(float(o), 6) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o


def write_csv(path, rows):
    """行の並びを csv に書く。［平均, 幅の下, 幅の上］は3列に広げる"""
    flat = []
    for r in rows:
        q = {}
        for k, v in tidy(r).items(): q.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]} if isinstance(v, list) else {k: v})
        flat.append(q)
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(flat[0]) + "\n")
        for q in flat: h.write(",".join(str(v) for v in q.values()) + "\n")


def write_json(name, out):
    """共通の場の確かめの値を頭に付けて json に書く"""
    raw = field_check(); got = rounded(raw)
    fc = {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ：", "全部一致" if fc["all_equal"] else "違いあり")
    with open(RES / name, "w", encoding="utf-8") as h: json.dump({"field_check": fc, **tidy(out)}, h, ensure_ascii=False, indent=1)


def spread_of(rows):
    """作り直しの行の並びから、項目ごとの［最小, 最大］（幅のある項目は平均だけを見る）"""
    return {k: [f(r[k][0] if isinstance(r[k], list) else r[k] for r in rows) for f in (min, max)] for k in rows[0] if k != "seed"}


def thin(n, x0, s, r):
    """画素ごとの、その画素を覆う点の数の見込み（中心の横の位置 x0、広がり s の山に半径 r の点が n 個。端からはみ出た分も足す）"""
    g = np.arange(SIZE) + .5; f = lambda c: sum(np.exp(-((g - c + k * SIZE) / s) ** 2 / 2) for k in (-1, 0, 1))
    return n * np.pi * r * r / (2 * np.pi * s * s) * f(SIZE / 2)[:, None] * f(x0)[None, :]


def formula(n1, n2, mix=False, gap=0, r=3, s2=HILL):
    """近い式：2つの色の見える面積（画素）。点が置かれる見込みの濃さが、点1つの中では変わらないとみなす"""
    a, b = thin(n1, (SIZE - gap) / 2, HILL, r), thin(n2, (SIZE + gap) / 2, s2, r)
    if mix: t = -np.expm1(-a - b) / (a + b); return float((a * t).sum()), float((b * t).sum())
    return float((np.exp(-b) * -np.expm1(-a)).sum()), float(-np.expm1(-b).sum())


def places(q, w, n1, n2, mix, gap=0):
    """1枚分の点の場所（打つ順）と、先の色かどうか。mix=True なら2色をでたらめな順に混ぜて打つ"""
    n = n1 + n2; xy = one_hill(q, n); xy[:n1, 0] -= gap / 2; xy[n1:, 0] += gap / 2
    k = np.argsort(w[:n]) if mix else np.arange(n); return xy[k], k < n1


def colors(z, o, n1, n2, mix=False, gap=0, r=3):
    """図ごとの、先の色・後の色の見える面積（画素）と、少しでも見える点の%"""
    out = []
    for q, w in zip(z, o):
        xy, f = places(q, w, n1, n2, mix, gap); t = paint(xy, r)["seen"]; out.append((t[f].sum(), t[~f].sum(), 100 * (t[f] > 0).mean(), 100 * (t[~f] > 0).mean()))
    return np.array(out, float).T


def row(v, n1, n2, mix=False, gap=0, r=3):
    f = formula(n1, n2, mix, gap, r)
    return {"n_first": n1, "n_after": n2, "mixed": int(mix), "gap": gap, "radius": r, "ratio": list(ratio_band(v[0], v[1])), "ratio_formula": f[0] / f[1], "area_first": list(mean_band(v[0])), "area_after": list(mean_band(v[1])),
            "area_first_formula": f[0], "area_after_formula": f[1], "seen_first_pct": list(mean_band(v[2])), "seen_after_pct": list(mean_band(v[3]))}


def main():
    z, o = make_hill(), make_order(); A = colors(z, o, N, N); B = colors(z, o, N, N, True); run = lambda *k: row(colors(z, o, *k), *k)
    main_, mixed = row(A, N, N), row(B, N, N, True)
    by_n = [run(n, n) for n in (500, 1000, 2000)] + [main_, run(10000, 10000)]
    by_gap = [main_] + [run(N, N, False, g) for g in (20, 60, 120)]
    by_r = [run(N, N, False, 0, 1), main_, run(N, N, False, 0, 5)]
    uneven = [run(8000, 2000), run(2000, 8000)]
    diff = {"seen_after_minus_first": list(mean_band(A[3] - A[2])), "seen_after_over_first": list(ratio_band(A[3], A[2])), "mixed_seen_after_minus_first": list(mean_band(B[3] - B[2]))}
    with open(DATA / "area_by_figure.csv", "w", encoding="utf-8") as h:
        h.write("figure,order_first_px,order_after_px,mixed_first_px,mixed_after_px\n")
        for i in range(len(z)): h.write(f"{i + 1},{A[0][i]:.0f},{A[1][i]:.0f},{B[0][i]:.0f},{B[1][i]:.0f}\n")
    z0, o0 = z[0].copy(), o[0].copy(); del z, o
    redo = []
    for k in REDO: v = colors(make_hill(k), make_order(k), N, N); redo.append({"seed": k, "ratio": list(ratio_band(v[0], v[1])), "seen_first_pct": list(mean_band(v[2])), "seen_after_pct": list(mean_band(v[3]))})
    write_json("a3182_main.json", {"main": {**main_, **diff}, "mixed": mixed, "by_count": by_n, "by_gap": by_gap, "by_radius": by_r, "uneven": uneven, "redo": redo, "redo_range": spread_of(redo)})
    for name, rows in (("by_count", by_n), ("by_gap", by_gap), ("by_radius", by_r), ("order_and_uneven", [main_, mixed] + uneven), ("redo", redo)): write_csv(RES / f"{name}.csv", rows)

    # ---- 図1：順ごとの面積と見える点 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.7)); x = np.arange(2)
    for ax, ks, sc, lab, ti, nd in ((axes[0], ("area_first", "area_after"), 1e4, "見える面積（万画素）", "見える面積", 2), (axes[1], ("seen_first_pct", "seen_after_pct"), 1, "少しでも見える点（%）", "少しでも見える点の割合", 2)):
        for j, (k, c, l) in enumerate(zip(ks, (BLUE, ORANGE), ("先の色（5,000個）", "後の色（5,000個）"))):
            for i, r in enumerate((main_, mixed)):
                m, lo, hi = (v / sc for v in r[k]); p = i + (j - .5) * .36; ax.bar(p, m, .34, color=c, label=l if i == 0 else None); ax.errorbar(p, m, yerr=[[m - lo], [hi - m]], color=INK, lw=1.2, capsize=3)
                ax.text(p, m + (.12 if sc > 1 else 1.6), f4(m, nd) + ("" if sc > 1 else "%"), ha="center", va="bottom", fontsize=10.5)
        ax.set_xticks(x); ax.set_xticklabels(["色の順に打つ", "2色をでたらめな順に\n混ぜて打つ"]); ax.set_ylabel(lab); ax.set_title(ti, fontsize=12); ax.set_ylim(0, 6.3 if sc > 1 else 100)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.03)); fig.suptitle("5,000個ずつを同じ場所に色の順に打つと、先の色の面積は後の色の3割弱", fontsize=13)
    fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "a3182_order_vs_mixed.png", SRC, y=-.04)

    # ---- 図2：点の数・ずれ・件数の配分ごとの比 ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), gridspec_kw={"width_ratios": (5, 4, 3)}, sharey=True)
    G = ((by_n, [f"{r['n_first']:,}" for r in by_n], "それぞれの色の点の数", "中心が同じ・同じ件数"), (by_gap, [f"{r['gap']}" for r in by_gap], "2色の中心のずれ（画素）", "5,000個ずつ"),
         ([uneven[1], main_, uneven[0]], ["2,000と\n8,000", "5,000と\n5,000", "8,000と\n2,000"], "先の色と後の色の件数", "合わせて10,000個"))
    for ax, (rows, tick, xl, ti) in zip(axes, G):
        for i, r in enumerate(rows):
            m, lo, hi = r["ratio"]; ax.bar(i, m, .6, color="white", edgecolor=INK, lw=1.4, label="数えた値" if i == 0 else None); ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=INK, lw=1.2, capsize=3)
            ax.plot(i, r["ratio_formula"], "D", color=GRAY, ms=6, label="式の値" if i == 0 else None); ax.text(i, m + .035, f4(m, 2), ha="center", fontsize=10.5, fontweight="bold" if r is main_ else "normal")
        ax.axhline(1, color=INK, ls=":", lw=1.2, label="面積が並ぶ所（1倍）"); ax.set_xticks(range(len(rows))); ax.set_xticklabels(tick, fontsize=9.5); ax.set_xlabel(xl); ax.set_title(ti, fontsize=11.5); ax.set_ylim(0, 1.2)
    axes[0].set_ylabel("先の色の面積÷後の色の面積（倍）"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.04)); fig.suptitle("先の色の面積の比は、点の数・中心のずれ・件数の配分で変わる", fontsize=13)
    fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "a3182_ratio_by_condition.png", SRC + "。先の色を全部打ってから後の色を打つ", y=-.05)

    # ---- 図3：打った図の見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5)); rgb = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in ("#ffffff", BLUE, ORANGE)])
    for ax, mix, ti in zip(axes, (False, True), ("色の順に打つ", "2色をでたらめな順に混ぜて打つ")):
        xy, f = places(z0, o0, N, N, mix); w = paint(xy)["owner"]; ax.imshow(rgb[np.where(w < 0, 0, np.where(f[w], 1, 2))].reshape(SIZE, SIZE, 3), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ti, fontsize=12)
        for s in ax.spines.values(): s.set_visible(True); s.set_color(GRAY)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], labels=["先の色（5,000個）", "後の色（5,000個）"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .0))
    fig.subplots_adjust(left=.01, right=.99, top=.93, bottom=.08, wspace=.05); save(fig, "a3182_sample.png", "出典：作成者が置いた架空の場（乱数の種 3177）。1枚目の図。画素をそのまま見せた図", y=0)


if __name__ == "__main__":
    main()
