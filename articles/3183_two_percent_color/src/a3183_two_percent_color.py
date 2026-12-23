"""3183 全体の2%しかない色の点を最後にまとめて打つと、98対2の件数の比は、見える面積の比では何対1になり、でたらめな順に打つと何対1になるのか（点の重なり）

合わせて10,000個を、2%の色を最後に・最初に・でたらめな順に打ち、色ごとの見える面積と、見える点の割合を200枚で数える。2%の色の場所・広がり・点の数を変えても並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hill, make_order, one_hill, paint, mean_band, ratio_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    HILL, SIZE, RES, DATA, BLUE, ORANGE, GRAY, INK)

MANY, FEW, GAP = 9800, 200, 20           # 98%の色・2%の色の点の数と、2つの中心の横のずれ（画素）
REDO = [FIELD_SEED * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚"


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


def places(q, w, n1, n2, order, gap=GAP, s2=HILL):
    """1枚分の点の場所（打つ順）と、98%の色かどうか。order は last＝2%の色を最後に、first＝最初に、mix＝でたらめな順"""
    n = n1 + n2; xy = one_hill(q, n)
    if order == "first":                 # 初めの n2 点を2%の色に使う
        f = np.arange(n) >= n2; xy[:, 0] += np.where(f, -gap / 2, gap / 2); return xy, f
    xy[n1:] = one_hill(q[n1:], n2, s2); xy[:n1, 0] -= gap / 2; xy[n1:, 0] += gap / 2
    k = np.argsort(w[:n]) if order == "mix" else np.arange(n); return xy[k], k < n1


def colors(z, o, n1, n2, order, gap=GAP, s2=HILL):
    """図ごとの、98%の色・2%の色の見える面積（画素）と、少しでも見える点の%"""
    out = []
    for q, w in zip(z, o):
        xy, f = places(q, w, n1, n2, order, gap, s2); t = paint(xy)["seen"]; out.append((t[f].sum(), t[~f].sum(), 100 * (t[f] > 0).mean(), 100 * (t[~f] > 0).mean()))
    return np.array(out, float).T


def row(v, n1, n2, order, gap=GAP, s2=HILL):
    a, b = formula(n1, n2, order == "mix", gap, 3, s2) if order != "first" else first_formula(n1, n2, gap)
    return {"n_many": n1, "n_few": n2, "order": order, "gap": gap, "spread_few": s2, "ratio": list(ratio_band(v[0], v[1])), "ratio_formula": a / b, "area_many": list(mean_band(v[0])), "area_few": list(mean_band(v[1])),
            "area_many_formula": a, "area_few_formula": b, "seen_many_pct": list(mean_band(v[2])), "seen_few_pct": list(mean_band(v[3]))}


def first_formula(n1, n2, gap):
    """近い式：2%の色を最初に打つとき（色の役を入れかえるだけ。左右は対称）"""
    b, a = formula(n2, n1, False, gap); return a, b


def main():
    z, o = make_hill(), make_order(); V = {k: colors(z, o, MANY, FEW, k) for k in ("last", "mix", "first")}; M = {k: row(v, MANY, FEW, k) for k, v in V.items()}
    run = lambda *k: row(colors(z, o, *k), *k); both = lambda n1, n2, g, s2: [run(n1, n2, k, g, s2) for k in ("last", "mix")]
    main2 = [M["last"], M["mix"]]; where = [both(MANY, FEW, 0, HILL), main2] + [both(MANY, FEW, g, HILL) for g in (60, 120, 200)] + [both(MANY, FEW, GAP, s) for s in (20, 90)]
    size = [both(n * 98 // 100, n * 2 // 100, GAP, HILL) for n in (1000, 5000)] + [main2, both(19600, 400, GAP, HILL)]
    mixes = [r[1]["ratio"][0] for r in where]
    with open(DATA / "area_by_figure.csv", "w", encoding="utf-8") as h:
        h.write("figure," + ",".join(f"{k}_many_px,{k}_few_px" for k in V) + "\n")
        for i in range(len(z)): h.write(f"{i + 1}," + ",".join(f"{v[0][i]:.0f},{v[1][i]:.0f}" for v in V.values()) + "\n")
    z0, o0 = z[0].copy(), o[0].copy(); del z, o
    redo = []
    for s in REDO:
        zz, oo = make_hill(s), make_order(s); q = {"seed": s}
        for k in ("last", "mix"): v = colors(zz, oo, MANY, FEW, k); q.update({k + "_ratio": list(ratio_band(v[0], v[1])), k + "_seen_few_pct": list(mean_band(v[3]))})
        redo.append(q)
    write_json("a3183_main.json", {"count_ratio": MANY / FEW, **{"main_" + k: v for k, v in M.items()}, "mix_ratio_range_over_places": [min(mixes), max(mixes)], "by_place": where, "by_count": size, "redo": redo, "redo_range": spread_of(redo)})
    write_csv(RES / "by_order.csv", list(M.values())); write_csv(RES / "by_place.csv", sum(where, [])); write_csv(RES / "by_count.csv", sum(size, [])); write_csv(RES / "redo.csv", redo)

    # ---- 図1：順ごとの面積の比と、見える点 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.9)); ks = ("last", "mix", "first"); tick = ["2%の色を\n最後にまとめて", "でたらめな順", "2%の色を\n最初にまとめて"]; ax = axes[0]
    for i, k in enumerate(ks):
        m, lo, hi = M[k]["ratio"]; ax.bar(i, m, .56, color="white", edgecolor=INK, lw=1.4); ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=INK, lw=1.2, capsize=4); ax.text(i, hi + 3, f4(m, 2) + "対1", ha="center", fontsize=11)
    ax.axhline(49, color=GRAY, lw=2, label="件数の比（49対1）"); ax.set_ylim(0, 160); ax.set_ylabel("98%の色の面積÷2%の色の面積"); ax.set_title("見える面積の比", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax = axes[1]
    for j, (k, c, l) in enumerate((("seen_many_pct", BLUE, "98%の色（9,800個）"), ("seen_few_pct", ORANGE, "2%の色（200個）"))):
        for i, q in enumerate(ks): m, lo, hi = M[q][k]; p = i + (j - .5) * .38; ax.bar(p, m, .36, color=c, label=l if i == 0 else None); ax.errorbar(p, m, yerr=[[m - lo], [hi - m]], color=INK, lw=1.2, capsize=3); ax.text(p, m + 1.5, f4(m, 1), ha="center", fontsize=10)
    ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("少しでも見える点（%）"); ax.set_title("少しでも見える点の割合", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2, columnspacing=1)
    for ax in axes: ax.set_xticks(range(3)); ax.set_xticklabels(tick, fontsize=10)
    fig.suptitle("最後に打つと2%の色は多く見え、最初に打つと少なく見える（中心のずれ20画素の場）", fontsize=13); fig.tight_layout(); save(fig, "a3183_by_order.png", SRC + "。どちらの色も広がり60画素")

    # ---- 図2：2%の色の場所と広がり ----
    fig, ax = plt.subplots(figsize=(9.6, 5.1)); name = ["中心が同じ", "20画素ずれる（主な場）", "60画素ずれる", "120画素ずれる", "200画素ずれる", "20画素ずれ・2%の色が狭い（広がり20画素）", "20画素ずれ・2%の色が広い（広がり90画素）"]
    for i, (a, b) in enumerate(where):
        for r, m, l in ((a, "s", "2%の色を最後にまとめて"), (b, "o", "でたらめな順")):
            v, lo, hi = r["ratio"]; ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="none", color=INK, lw=1.2, capsize=3); ax.plot(v, i, m, mfc="white", mec=INK, mew=1.6, ms=8, zorder=3, label=l if i == 0 else None)
        ax.text(a["ratio"][0], i - .26, f4(a["ratio"][0], 1), ha="center", va="bottom", fontsize=9.5); ax.text(b["ratio"][0] + (0 if abs(a["ratio"][0] - b["ratio"][0]) > 8 else 5), i - .26, f4(b["ratio"][0], 1), ha="center", va="bottom", fontsize=9.5, fontweight="bold", bbox=dict(fc="white", ec="none", pad=.8))
    ax.axvline(49, color=GRAY, lw=2, label="件数の比（49対1）", zorder=0); ax.set_yticks(range(7)); ax.set_yticklabels(name); ax.set_ylim(6.6, -.75); ax.set_xlim(0, 150); ax.set_xlabel("98%の色の面積÷2%の色の面積（何対1）")
    ax.set_title("でたらめな順でも、2%の色の場所と広がりで比は大きく動く"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.35, -.13), ncol=3); save(fig, "a3183_by_place.png", SRC + "。太字はでたらめな順", y=-.06)

    # ---- 図3：打った図の見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5)); rgb = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in ("#ffffff", BLUE, ORANGE)])
    for ax, k, ti in zip(axes, ("last", "mix"), ("2%の色を最後にまとめて打つ", "でたらめな順に打つ")):
        xy, f = places(z0, o0, MANY, FEW, k); w = paint(xy)["owner"]; ax.imshow(rgb[np.where(w < 0, 0, np.where(f[w], 1, 2))].reshape(SIZE, SIZE, 3), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ti, fontsize=12)
        for s in ax.spines.values(): s.set_visible(True); s.set_color(GRAY)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], labels=["98%の色（9,800個）", "2%の色（200個）"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .0))
    fig.subplots_adjust(left=.01, right=.99, top=.93, bottom=.08, wspace=.05); save(fig, "a3183_sample.png", "出典：作成者が置いた架空の場（乱数の種 3177）。1枚目の図、中心のずれ20画素。画素をそのまま見せた図", y=0)


if __name__ == "__main__":
    main()
