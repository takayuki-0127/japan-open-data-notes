"""3203 同じ数の点を残す2つの間引き方で、元の線からいちばん離れる距離は何倍違うか（曲がった線の長さ）

場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_lines, length, even_keep, big_order, big_keep, pick, off_chord, mean_band, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, STRENGTH, WEAK, FADE, DATA, RES, ORANGE, GREEN, INK)

NO = 3203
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


def away(X, idx):
    """元の点から、その点をはさむ残した2点の線分までの距離［線×点］"""
    N, n, _ = X.shape; idx = np.broadcast_to(idx, (N, idx.shape[-1])); on = np.zeros((N, n), np.int64); np.put_along_axis(on, idx, 1, 1)
    g = np.minimum(np.cumsum(on, 1) - 1, idx.shape[1] - 2)
    return off_chord(X, pick(X, np.take_along_axis(idx, g, 1)), pick(X, np.take_along_axis(idx, g + 1, 1)))


def compare(X, step, order):
    """step 個に1個（等しい間隔）と、同じ数の離れの大きい点の、いちばん離れる距離と、距離の平均"""
    e = even_keep(X.shape[1], step); g = big_keep(X, len(e), order); A = away(X, e); a, u = A.max(1), A.mean(1); del A; B = away(X, g); b, v = B.max(1), B.mean(1); del B
    r = {"step": step, "points": len(e), "even_far": list(mean_band(a)), "big_far": list(mean_band(b)), "ratio": list(ratio_band(a, b)), "per_line_ratio": three(a / b), "per_line_min": float((a / b).min()),
         "even_nearer_lines": int((a < b).sum()), "even_mean": list(mean_band(u)), "big_mean": list(mean_band(v)), "mean_ratio": list(ratio_band(u, v))}
    return r, a, b


def main():
    out = {"field_check": check_field()}; X = make_lines(); o = big_order(X); out["by_points"] = []
    for s in STEPS:
        r, a, b = compare(X, s, o); out["by_points"].append(r)
        if s == 10: out["main"] = r; far = (a, b)
    T = length(X); e = length(pick(X, even_keep(2049))); g = length(pick(X, big_keep(X, 206, o))); out["length_left_pct"] = {"even": times(ratio_band(e, T), 100), "big": times(ratio_band(g, T), 100)}
    first = X[0].copy(); ke, kb = even_keep(2049), big_keep(X[:1], 206, o[:1])[0]; where = [int(away(X[:1], k)[0].argmax()) for k in (ke, kb)]; del X, o
    out["line1"] = {"even_far": float(far[0][0]), "big_far": float(far[1][0])}; out["cases"] = []
    for name, v in LAY:
        Y = make_lines(**v); r = compare(Y, 10, big_order(Y))[0]; out["cases"].append({"case": name, "lines": len(Y), **r}); del Y
    out["remake"] = []
    for s in SEEDS:
        Y = make_lines(s); r = compare(Y, 10, big_order(Y))[0]; out["remake"].append({"seed": s, **{k: r[k] for k in ("even_far", "big_far", "ratio", "mean_ratio")}}); del Y
    out["remake_range"] = {k: span([r[k][0] for r in out["remake"]]) for k in ("even_far", "big_far", "ratio", "mean_ratio")}; out["crossings"] = crossing_table()
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = ("even_far", "big_far", "ratio", "mean_ratio"); wide = lambda r: {k2: v2 for k in keys for k2, v2 in flat3(k, r[k]).items()}
    write_csv(RES / "cases.csv", [{"case": r["case"], "lines": r["lines"], "points": r["points"], **wide(r)} for r in out["cases"]])
    write_csv(DATA / "by_points.csv", [{"step": r["step"], "points": r["points"], **wide(r)} for r in out["by_points"]])
    write_csv(DATA / "far_by_line.csv", [{"line": i + 1, "even_far": float(a), "big_far": float(b)} for i, (a, b) in enumerate(zip(*far))])

    # 図1：1本目の線の、いちばん離れる所
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.4)); half = 13
    for ax, k, w, col, lab, d in ((axes[0], ke, where[0], ORANGE, "10個に1個残した線", far[0][0]), (axes[1], kb, where[1], GREEN, "離れの大きい点を残した線", far[1][0])):
        c = first[w]; i = np.searchsorted(k, w, side="right") - 1; A, B = first[k[i]], first[k[i + 1]]; t = np.clip(((c - A) @ (B - A)) / ((B - A) @ (B - A)), 0, 1); foot = A + t * (B - A); lo, hi = max(w - 60, 0), min(w + 60, 2048)
        ax.plot(*first[lo:hi + 1].T, color=INK, lw=.8, label="元の線"); j = k[(k >= lo) & (k <= hi)]; ax.plot(*first[j].T, color=col, lw=1.8, marker="o", ms=4, label=lab)
        ax.plot(*np.array([c, foot]).T, color=INK, lw=2.2, ls=":", label=f"いちばん離れる所 {show(d)}"); ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half); ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0)); ax.set_xlabel("横の場所")
    axes[0].set_ylabel("縦の場所"); fig.suptitle("間引いた線が、元の線からいちばん離れる所（1本目の線。左右で場所が違い、縮尺は同じ）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, f"a{NO}_one_line.png", SRC + "どちらも線1本の全体で206個残した", y=-.03)

    # 図2：いちばん離れる距離と、距離の平均
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3)); m = out["main"]
    for ax, a, b, r, tt, top in ((axes[0], m["even_far"], m["big_far"], m["ratio"], "いちばん離れる所", 9), (axes[1], m["even_mean"], m["big_mean"], m["mean_ratio"], "離れの平均", 1.3)):
        for i, (v, col, lab) in enumerate(((a, ORANGE, "等しい間隔で残す"), (b, GREEN, "離れの大きい点を残す"))):
            ax.bar(i, v[0], width=.55, color=col, label=lab); ax.plot([i] * 2, v[1:], color=INK, lw=1.2); ax.text(i, v[2] + top * .015, show(v[0]), ha="center", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["等しい間隔", "離れの大きい点"]); ax.set_ylim(0, top); ax.set_title(f"{tt}：{show(r[0])}倍の差", fontsize=11); ax.set_ylabel("元の線からの距離")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(.5, .97)); fig.suptitle("差が大きく出るのは、平均でなくいちばん離れる所", y=1.03, fontsize=13); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, f"a{NO}_far_and_mean.png", SRC + "2,000本の平均、206個ずつ残した。左右で縦軸の目盛りが違う")

    # 図3：残す点の数
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.4, 1]}); ax = axes[0]; lab5 = [f"{r['points']:,}個" for r in out["by_points"]]
    for dx, k, col, lab in ((-.2, "even_far", ORANGE, "等しい間隔で残す"), (.2, "big_far", GREEN, "離れの大きい点を残す")):
        for i, r in enumerate(out["by_points"]):
            ax.bar(i + dx, r[k][0], width=.38, color=col, label=lab if i == 0 else None); ax.plot([i + dx] * 2, r[k][1:], color=INK, lw=1.2); ax.text(i + dx, r[k][2] + .4, show(r[k][0]), ha="center", fontsize=8.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab5); ax.set_ylabel("いちばん離れる距離"); ax.set_xlabel("残す点の数"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("いちばん離れる距離の平均", fontsize=11); ax = axes[1]
    for i, r in enumerate(out["by_points"]):
        ax.bar(i, r["ratio"][0], width=.55, color="white", edgecolor=INK); ax.plot([i] * 2, r["ratio"][1:], color=INK, lw=1.2); ax.text(i, r["ratio"][2] + .08, show(r["ratio"][0]), ha="center", fontsize=9)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.set_xticks(range(5)); ax.set_xticklabels(lab5, fontsize=9.5); ax.set_xlabel("残す点の数"); ax.set_ylabel("何倍か（等しい間隔÷離れの大きい点）"); ax.set_title("2つの間引き方の比", fontsize=11)
    fig.suptitle("残す点が少ないほど、倍の差は縮む", y=1.01, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_by_points.png", SRC + "2,000本。右の点線は1倍")

    # 図4：線の置き方
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); names = [r["case"] + (f"\n（{r['points']}個）" if r["points"] != 206 else "") for r in out["cases"]]; y = np.arange(len(names))[::-1]
    for yy, r in zip(y, out["cases"]):
        ax.barh(yy, r["ratio"][0], color="white", edgecolor=INK, height=.6, label="等しい間隔÷離れの大きい点" if yy == y[0] else None); ax.plot(r["ratio"][1:], [yy, yy], color=INK, lw=1.2); ax.text(r["ratio"][2] + .05, yy, show(r["ratio"][0]) + "倍", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.axvline(1, color=INK, ls=":", lw=1); ax.set_xlim(0, 5.4); ax.set_xlabel("いちばん離れる距離が何倍か"); ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0)); fig.suptitle("どの置き方でも等しい間隔の方が遠く、倍は置き方で変わる", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_cases.png", SRC + "細い線は幅、点線は1倍")


if __name__ == "__main__":
    main()
