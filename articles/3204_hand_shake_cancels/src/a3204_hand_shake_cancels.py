"""3204 手のぶれで長くなる分と、点の間で落とす曲がりの分が打ち消し合う、点の間隔はいくつか（曲がった線の長さ）

手のぶれの乱数は、間隔ごとに別の種（3204 と間隔の番号）から引く。ぶれの大きさを変えても同じ乱数を使う。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_lines, length, walk, boot_band, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, STRENGTH, WEAK, FADE, DATA, RES, BLUE, PINK, INK)

NO = 3204
SEEDS = (320101, 320102, 320103, 320104, 320105)       # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
LAY = [("主な線", {}), ("弱い線（強さ0.12）", dict(strength=WEAK)), ("強さ0.17", dict(strength=.17)), ("強さ0.27", dict(strength=.27)),
       ("細かいほど弱い線", dict(fade=FADE)), ("曲がりを10段で止める", dict(levels=10)), ("曲がりを12段まで重ねる（1,000本）", dict(levels=12, lines=1000))]


def show(v, nd=2, plus=False):
    """図の数字（四捨五入。割合の計算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    s = f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")
    return "＋" + s if plus and v > 0 else s


def times(b, k=1.0, minus=0.0):
    """（値, 下, 上）から minus を引いて k 倍した並び"""
    return [k * (x - minus) for x in b]


def three(v):
    """線ごとの値の［10%点, 真ん中, 90%点］"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def flat3(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def span(vals):
    return [min(vals), max(vals)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3201）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def crossings(P):
    """1本の線が自分と交わる所の数（となり合う線分どうしは数えない）"""
    a, d = P[:-1], np.diff(P, axis=0); n = len(a); total = 0
    for s in range(0, n, 256):
        i = np.arange(s, min(s + 256, n)); w = a[None] - a[i][:, None]; e = d[i][:, None]
        den = e[..., 0] * d[None, :, 1] - e[..., 1] * d[None, :, 0]
        with np.errstate(all="ignore"):
            t = (w[..., 0] * d[None, :, 1] - w[..., 1] * d[None, :, 0]) / den; u = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / den
        total += int(((t > 0) & (t < 1) & (u > 0) & (u < 1) & (np.arange(n)[None] > i[:, None] + 1)).sum())
    return total


def crossing_table(m=30):
    """最初の m 本で、自分と交わる線の数と、1本あたりの交わる所の数の平均"""
    rows = []
    for name, v, step in (("主な線", {}, 1), ("主な線の、16個に1個の点だけ", {}, 16), ("弱い線（強さ0.12）", dict(strength=WEAK), 1), ("細かいほど弱い線", dict(fade=FADE), 1)):
        c = np.array([crossings(P[::step]) for P in make_lines(lines=m, **v)])
        rows.append({"case": name, "lines": m, "crossing_lines": int((c > 0).sum()), "mean_crossings": float(c.mean())})
    return rows


def rows_h(ax, names, vals, color, nd=2, unit="", dy=0.0, h=.62, label=None, inside=False):
    """横の棒と幅の線、数字"""
    y = np.arange(len(names))[::-1] + dy; top = max(v[2] for v in vals)
    for i, (yy, v) in enumerate(zip(y, vals)):
        ax.barh(yy, v[0], color=color, height=h, label=label if i == 0 else None); ax.plot(v[1:], [yy, yy], color=INK, lw=1.2)
        if inside: ax.text(v[1] - top * .01, yy, show(v[0], nd) + unit, va="center", ha="right", fontsize=8.5, color="white")
        else: ax.text(v[2] + top * .012, yy, show(v[0], nd) + unit, va="center", fontsize=8.5)
    ax.set_yticks(np.arange(len(names))[::-1]); ax.set_yticklabels(names, fontsize=9)

GAPS = (1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50)      # 点の間隔
SIZES = (0, 1, 2, 3, 5)                                               # 手のぶれの大きさ（縦横それぞれの標準偏差）
MAIN = 3


def traced(X, gap, sizes):
    """間隔 gap で置いた点（両端も）に、縦横それぞれのぶれを足して結んだ長さ（ぶれの大きさごと）"""
    c, _, P = walk(X, gap, True); z = np.random.default_rng([NO, GAPS.index(gap)]).standard_normal(P.shape); on = np.arange(P.shape[1] - 1) < (c + 1)[:, None]
    return [(np.hypot(*np.moveaxis(np.diff(P + s * z, axis=1), 2, 0)) * on).sum(1) for s in sizes]


def meet(y, gaps):
    """本当の長さとの比 y（間隔の順）が1を上から下へ初めて横切る間隔（となりの2つの間をまっすぐ結ぶ）"""
    i = np.flatnonzero((y[:-1] >= 1) & (y[1:] < 1))
    return float("nan") if not len(i) else float(gaps[i[0]] + (y[i[0]] - 1) / (y[i[0]] - y[i[0] + 1]) * (gaps[i[0] + 1] - gaps[i[0]]))


def meet_band(T, M, gaps):
    """2,000本の合計で打ち消し合う間隔と、線を選び直した幅"""
    return list(boot_band(lambda *v: meet(np.array(v[1:]) / v[0], gaps), T, *M))


def per_line(T, M, gaps):
    """線ごとに打ち消し合う間隔"""
    v = np.array([meet(M[:, i] / T[i], gaps) for i in range(len(T))]); return v


def main():
    out = {"field_check": check_field()}; X = make_lines(); T = length(X); G = np.array(GAPS, float); M = np.array([traced(X, d, SIZES) for d in GAPS]); three0 = SIZES.index(MAIN)
    out["by_size"] = [{"size": s, "gap": meet_band(T, M[:, j], G)} for j, s in enumerate(SIZES) if s]
    v = per_line(T, M[:, three0], G); ok = v[~np.isnan(v)]
    out["main"] = {"gap": out["by_size"][2]["gap"], "per_line": three(ok), "no_answer_lines": int(np.isnan(v).sum())}
    out["by_gap"] = [{"gap": float(d), "plain_pct": times(ratio_band(M[k, 0], T), 100, 1), "shaken_pct": times(ratio_band(M[k, three0], T), 100, 1), "added_pct": times(ratio_band(M[k, three0] - M[k, 0], T), 100),
                      "all_sizes_pct": {str(s): 100 * float(M[k, j].sum() / T.sum() - 1) for j, s in enumerate(SIZES)}} for k, d in enumerate(GAPS)]
    k6 = GAPS.index(6); e = 100 * (M[k6, three0] / T - 1); out["per_line_at_6_pct"] = {"swing": three(e), "within_2_pct": float(100 * (np.abs(e) <= 2).mean())}
    one = X[:1].copy(); P0 = walk(one, 6, True)[2][0]; n = walk(one, 6)[0][0] + 2; P0 = P0[:n]
    P3 = P0 + MAIN * np.random.default_rng([NO, k6]).standard_normal((M.shape[2], walk(X, 6)[0].max() + 2, 2))[0, :n]; first = X[0].copy(); del X
    use = GAPS[3:13]; H = np.array(use, float); out["cases"] = []
    for name, lay in LAY:
        Y = make_lines(**lay); t = length(Y); R = np.array([traced(Y, d, (MAIN,))[0] for d in use]); w = per_line(t, R, H)
        out["cases"].append({"case": name, "lines": len(Y), "true_mean": float(t.mean()), "gap": meet_band(t, R, H), "per_line": three(w[~np.isnan(w)]), "no_answer_lines": int(np.isnan(w).sum()),
                             "at_5_pct": times(ratio_band(R[use.index(5)], t), 100, 1), "at_10_pct": times(ratio_band(R[use.index(10)], t), 100, 1)}); del Y
    out["remake"] = []
    for s in SEEDS:
        Y = make_lines(s); t = length(Y); out["remake"].append({"seed": s, "gap": meet_band(t, np.array([traced(Y, d, (MAIN,))[0] for d in use]), H)}); del Y
    out["remake_range"] = span([r["gap"][0] for r in out["remake"]]); out["crossings"] = crossing_table()
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": r["case"], "lines": r["lines"], "true_mean": r["true_mean"], **flat3("gap", r["gap"]), **flat3("at_5_pct", r["at_5_pct"]), **flat3("at_10_pct", r["at_10_pct"])} for r in out["cases"]])
    write_csv(RES / "by_size.csv", [{"size": r["size"], **flat3("gap", r["gap"])} for r in out["by_size"]])
    write_csv(DATA / "by_gap.csv", [{"gap": r["gap"], **flat3("plain_pct", r["plain_pct"]), **flat3("shaken_pct", r["shaken_pct"]), **flat3("added_pct", r["added_pct"])} for r in out["by_gap"]])

    # 図1：1本目の線の一部をなぞる
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True); m = 34
    for ax, P, col, lab in ((axes[0], P0, BLUE, "間隔6で置いた点を結んだ線"), (axes[1], P3, PINK, "同じ点に、大きさ3のぶれを足した線")):
        ax.plot(*first[:260].T, color=INK, lw=.7, label="元の線"); ax.plot(*P[:m].T, color=col, lw=1.4, marker="o", ms=3.5, label=lab); ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0)); ax.set_xlabel("横の場所")
    axes[0].set_ylabel("縦の場所"); fig.suptitle("点の間で曲がりを落とすと短くなり、点がぶれると長くなる（1本目の線のはじめ）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_one_line.png", SRC + f"置いた点は、はじめの{m}個")

    # 図2：間隔ごとのずれ
    fig, ax = plt.subplots(figsize=(9, 4.8)); r2 = [r for r in out["by_gap"] if 3 <= r["gap"] <= 20]; x = [r["gap"] for r in r2]
    ax.plot(x, [r["plain_pct"][0] for r in r2], color=BLUE, marker="o", label="ぶれなし"); ax.plot(x, [r["shaken_pct"][0] for r in r2], color=PINK, marker="s", label="1点ごとに大きさ3のぶれ")
    ax.axhline(0, color=INK, ls=":", lw=1); g = out["main"]["gap"][0]; ax.axvline(g, color=INK, ls=":", lw=1); ax.text(g + .25, 32, f"間隔{show(g)}で\n本当の長さと同じ", fontsize=10)
    for r in r2:
        if r["gap"] not in (3, 5, 10, 20): continue
        near = r["gap"] == 5; box = dict(facecolor="white", edgecolor="none", pad=.4)
        ax.text(r["gap"] + (-.2 if near else .2), r["shaken_pct"][0] + (-5 if near else 3), show(r["shaken_pct"][0], 1, True) + "%", fontsize=9, color=PINK, ha="right" if near else "left", bbox=box)
        ax.text(r["gap"] + .1, r["plain_pct"][0] - 8.5, show(r["plain_pct"][0], 1, True) + "%", fontsize=9, color=BLUE, ha="center" if r["gap"] != 5 else "right")
    ax.set_xlabel("点の間隔"); ax.set_ylabel("本当の長さとのずれ（%）"); ax.set_ylim(-52, 74); ax.set_xlim(2, 21.5); ax.set_xticks([3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20]); ax.legend(frameon=False, fontsize=9.5); ax.set_title("間隔がせまいと長く、広いと短く出る（曲がりの強さ0.22）"); fig.tight_layout()
    save(fig, f"a{NO}_by_gap.png", SRC + "2,000本の合計どうしの割合")

    # 図3：ぶれの大きさ
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for s, st, mk in ((1, ":", "o"), (2, "-.", "s"), (3, "-", "D"), (5, "--", "^")):
        ax.plot(G, [r["all_sizes_pct"][str(s)] for r in out["by_gap"]], color=PINK, ls=st, marker=mk, ms=4.5, label=f"ぶれ{s}：間隔{show(out['by_size'][[1, 2, 3, 5].index(s)]['gap'][0])}")
    ax.axhline(0, color=INK, ls=":", lw=1); ax.set_xscale("log"); ax.set_xticks([1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50]); ax.set_xticklabels(["1.5", "2", "3", "4", "5", "6", "8", "10", "15", "20", "30", "50"]); ax.minorticks_off(); ax.set_ylim(-55, 105); ax.set_xlabel("点の間隔（等しい倍率で並ぶ目盛り）"); ax.set_ylabel("本当の長さとのずれ（%）")
    ax.legend(frameon=False, fontsize=9.5, title="ぶれの大きさと、打ち消し合う間隔", title_fontsize=9.5); ax.set_title("ぶれが大きいほど、打ち消し合う間隔は広くなる"); fig.tight_layout()
    save(fig, f"a{NO}_by_size.png", SRC + "2,000本の合計どうしの割合。105%より上は描いていない")

    # 図4：線の置き方
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); rows_h(ax, [r["case"] for r in out["cases"]], [r["gap"] for r in out["cases"]], PINK, 2, label="大きさ3のぶれ")
    ax.set_xlim(0, 15.5); ax.set_xlabel("打ち消し合う点の間隔"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("同じぶれでも、線が違えば打ち消し合う間隔は変わる"); fig.tight_layout()
    save(fig, f"a{NO}_cases.png", SRC + "細い線は幅")


if __name__ == "__main__":
    main()
