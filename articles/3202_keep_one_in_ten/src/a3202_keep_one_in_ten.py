"""3202 点を10分の1に間引いたとき、等しい間隔と離れの大きい点とで、長さは元の何%になるか（曲がった線の長さ）

場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_lines, length, even_keep, big_order, big_keep, pick, gap_band, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, STRENGTH, WEAK, FADE, DATA, RES, ORANGE, GREEN, INK)

NO = 3202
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

STEPS = (2, 5, 10, 20, 50)                 # 何個に1個残すか
SEARCH = range(20, 140, 5)                 # 離れの大きい点だけで同じ長さになる数を探す刻み


def arc_keep(X, m):
    """線に沿った長さで等しい間隔に m 個の点を置き直す"""
    s = np.hypot(*np.moveaxis(np.diff(X, axis=1), 2, 0)); s = np.concatenate([np.zeros((len(X), 1)), np.cumsum(s, 1)], 1)
    return np.array([np.stack([np.interp(np.linspace(0, s[i, -1], m), s[i], X[i, :, j]) for j in (0, 1)], -1) for i in range(len(X))])


def compare(X, step, order):
    """step 個に1個と、同じ数の離れの大きい点の、長さの割合（元の%）と差（ポイント）"""
    T = length(X); e = even_keep(X.shape[1], step); a, b = length(pick(X, e)), length(pick(X, big_keep(X, len(e), order)))
    return {"step": step, "points": len(e), "even_pct": times(ratio_band(a, T), 100), "big_pct": times(ratio_band(b, T), 100), "gap_points": times(gap_band(b, T, a, T), 100),
            "even_per_line": three(100 * a / T), "big_per_line": three(100 * b / T), "big_not_longer_lines": int((b <= a).sum())}


def main():
    out = {"field_check": check_field()}; X = make_lines(); T = length(X); o = big_order(X)
    out["by_points"] = [compare(X, s, o) for s in STEPS]; out["main"] = out["by_points"][2]; out["true_mean"] = float(T.mean())
    out["arc_even_pct"] = times(ratio_band(length(arc_keep(X, 206)), T), 100)
    e = float(length(pick(X, even_keep(2049))).mean() / T.mean()); found = [float(length(pick(X, big_keep(X, m, o))).mean() / T.mean()) for m in SEARCH]
    i = next(k for k, v in enumerate(found) if v >= e)
    out["same_length"] = {"points": float(np.interp(e, found, list(SEARCH))), "below": [SEARCH[i - 1], 100 * found[i - 1]], "above": [SEARCH[i], 100 * found[i]]}
    first = X[0].copy(); ke, kb = even_keep(2049), big_keep(X[:1], 206, o[:1])[0]; del X, o
    out["cases"] = []
    for name, v in LAY:
        Y = make_lines(**v); out["cases"].append({"case": name, "lines": len(Y), **compare(Y, 10, big_order(Y))}); del Y
    out["remake"] = []
    for s in SEEDS:
        Y = make_lines(s); r = compare(Y, 10, big_order(Y)); out["remake"].append({"seed": s, **{k: r[k] for k in ("even_pct", "big_pct", "gap_points")}}); del Y
    out["remake_range"] = {k: span([r[k][0] for r in out["remake"]]) for k in ("even_pct", "big_pct", "gap_points")}; out["crossings"] = crossing_table()
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = ("even_pct", "big_pct", "gap_points")
    write_csv(RES / "cases.csv", [{"case": r["case"], "lines": r["lines"], "points": r["points"], **{k2: v2 for k in keys for k2, v2 in flat3(k, r[k]).items()}} for r in out["cases"]])
    write_csv(DATA / "by_points.csv", [{"step": r["step"], "points": r["points"], **{k2: v2 for k in keys for k2, v2 in flat3(k, r[k]).items()}} for r in out["by_points"]])
    write_csv(DATA / "same_length_search.csv", [{"points": m, "big_pct": 100 * v} for m, v in zip(SEARCH, found)])

    # 図1：1本の線の一部
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True); cut = 256
    for ax, k, col, lab in ((axes[0], ke, ORANGE, "10個に1個残した線"), (axes[1], kb, GREEN, "離れの大きい点を残した線")):
        ax.plot(*first[:cut + 1].T, color=INK, lw=.7, label="元の線"); j = k[k <= cut]; ax.plot(*first[j].T, color=col, lw=1.6, marker="o", ms=4, label=lab)
        ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0)); ax.set_xlabel("横の場所")
    axes[0].set_ylabel("縦の場所"); fig.suptitle("同じ206個でも、残す点の場所が違う（1本目の線の、はじめの8分の1）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_one_line.png", SRC + "線1本の全体で206個ずつ残した")

    # 図2：残す点の数ごとの長さ
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for dx, k, col, lab in ((-.2, "even_pct", ORANGE, "等しい間隔で残す"), (.2, "big_pct", GREEN, "離れの大きい点を残す")):
        for i, r in enumerate(out["by_points"]):
            ax.bar(i + dx, r[k][0], width=.38, color=col, label=lab if i == 0 else None); ax.plot([i + dx] * 2, r[k][1:], color=INK, lw=1.2); ax.text(i + dx, r[k][1] - 1.5, show(r[k][0], 1), ha="center", va="top", fontsize=9, color="white")
    ax.axhline(100, color=INK, ls=":", lw=1, label="元の長さ"); ax.set_xticks(range(5)); ax.set_xticklabels([f"{r['points']:,}個\n（{r['step']}個に1個）" for r in out["by_points"]]); ax.set_ylim(0, 122); ax.set_ylabel("元の長さの何%か"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.set_title("離れの大きい点を残す方が長さは残るが、元の長さには戻らない"); fig.tight_layout()
    save(fig, f"a{NO}_by_points.png", SRC + "2,000本の合計どうしの割合（曲がりの強さ0.22）")

    # 図3：線の置き方
    fig, ax = plt.subplots(figsize=(9, 5)); names = [r["case"] + (f"\n（{r['points']}個）" if r["points"] != 206 else "") for r in out["cases"]]
    rows_h(ax, names, [r["even_pct"] for r in out["cases"]], ORANGE, 2, "%", .2, .38, "等しい間隔で残す", True); rows_h(ax, names, [r["big_pct"] for r in out["cases"]], GREEN, 2, "%", -.2, .38, "離れの大きい点を残す", True)
    ax.set_xlim(0, 104); ax.axvline(100, color=INK, ls=":", lw=1); ax.set_xlabel("10分の1に間引いた線の長さ（元の%）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0)); fig.suptitle("曲がりの弱い線では、2つの間引き方の差は小さい", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_cases.png", SRC + "細い線は幅。点線は元の長さ")


if __name__ == "__main__":
    main()
