"""3201 物差しの長さを100から5に縮めると、同じ曲がった線は何%長く測れるか（曲がった線の長さ）

場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_lines, length, walk, ruler, growth_formula, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, STRENGTH, WEAK, FADE, DATA, RES, BLUE, GRAY, INK)

NO = 3201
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

ALL = (200, 100, 50, 25, 20, 12.5, 10, 6.25, 5, 2.5, 1.25)
HALF = ((200, 100), (100, 50), (50, 25), (25, 12.5), (12.5, 6.25), (10, 5), (5, 2.5), (2.5, 1.25))


def grow(short, long):
    """long の物差しの長さから short の物差しの長さへ、何%伸びたか"""
    return times(ratio_band(short, long), 100, 1)


def main():
    out = {"field_check": check_field()}; X = make_lines(); T = length(X); L = {r: ruler(X, r) for r in ALL}; a, b = L[100], L[5]
    g, f = growth_formula(STRENGTH, 100, 5); q = 100 * (b / a - 1)
    out["main"] = {"mean_100": float(a.mean()), "mean_5": float(b.mean()), "growth_pct": grow(b, a), "per_line_pct": three(q), "per_line_min_max": span(q.tolist()),
                   "formula_step": g, "formula_pct": 100 * (f - 1), "gap_to_formula_points": grow(b, a)[0] - 100 * (f - 1)}
    out["by_ruler"] = [{"ruler": r, "mean": float(L[r].mean()), "share_of_true_pct": times(ratio_band(L[r], T), 100), "formula_from_100": float(a.mean() * growth_formula(STRENGTH, 100, r)[1])} for r in ALL]
    out["true_mean"] = float(T.mean())
    out["halving"] = [{"from": p, "to": s, "growth_pct": grow(L[s], L[p]), "formula_pct": 100 * (growth_formula(STRENGTH, p, s)[1] - 1)} for p, s in HALF]
    n1, n5 = walk(X, 100)[0], walk(X, 5)[0]; out["rest_dropped_pct"] = grow(n5 * 5., n1 * 100.)
    out["rest_mean"] = {"100": float((a - n1 * 100.).mean()), "5": float((b - n5 * 5.).mean())}
    P100, P20 = (walk(X[:1], r, True)[2][0] for r in (100, 20)); first = X[0].copy(); head = {r: float(L[r][0]) for r in (100, 20)}; del X
    out["cases"] = []; out["halving_cases"] = {}
    for name, v in LAY:
        Y = make_lines(**v); t = length(Y); m = {r: ruler(Y, r) for r in (100, 10, 5)}
        out["cases"].append({"case": name, "lines": len(Y), "true_mean": float(t.mean()), "growth_pct": grow(m[5], m[100]), "growth_10_to_5_pct": grow(m[5], m[10]),
                             "share_100_pct": times(ratio_band(m[100], t), 100), "share_5_pct": times(ratio_band(m[5], t), 100)})
        if name[:2] in ("主な", "弱い", "細か"):
            k = {r: ruler(Y, r) for r in (50, 25, 12.5, 6.25)}; k[100] = m[100]
            out["halving_cases"][name] = [grow(k[s], k[p]) for p, s in HALF[1:5]]
        del Y
    out["remake"] = []
    for s in SEEDS:
        Y = make_lines(s); out["remake"].append({"seed": s, "growth_pct": grow(ruler(Y, 5), ruler(Y, 100))})
    out["remake_range"] = span([r["growth_pct"][0] for r in out["remake"]]); out["crossings"] = crossing_table()
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": r["case"], "lines": r["lines"], "true_mean": r["true_mean"], **flat3("growth_pct", r["growth_pct"]), **flat3("growth_10_to_5_pct", r["growth_10_to_5_pct"])} for r in out["cases"]])
    write_csv(DATA / "by_ruler.csv", [{"ruler": float(r["ruler"]), "mean_length": r["mean"], **flat3("share_of_true_pct", r["share_of_true_pct"])} for r in out["by_ruler"]])
    write_csv(DATA / "halving.csv", [{"from": float(r["from"]), "to": float(r["to"]), **flat3("growth_pct", r["growth_pct"]), "formula_pct": r["formula_pct"]} for r in out["halving"]])

    # 図1：1本の線に2つの物差しを当てる
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, r, P in ((axes[0], 100, P100), (axes[1], 20, P20)):
        ax.plot(*first.T, color=INK, lw=.6, label="元の線"); ax.plot(*P.T, color=BLUE, lw=1.6, marker="o", ms=4 if r == 100 else 2.5, label=f"物差し{r}を順に当てた線")
        ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2); ax.set_title(f"測った長さ {show(head[r], 1)}", fontsize=11, loc="right"); ax.set_ylabel("縦の場所")
    axes[1].set_xlabel("横の場所"); fig.suptitle("短い物差しほど、小さな曲がりを拾う（2,000本のうちの1本目）", y=.99, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_one_line.png", SRC + "両端のまっすぐの距離は1,000")

    # 図2：物差しごとの長さ
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); use = [r for r in out["by_ruler"] if r["ruler"] in (100, 50, 20, 10, 5)]
    for i, r in enumerate(use):
        ax.bar(i, r["mean"], width=.6, color=BLUE, label="数えた長さ（2,000本の平均）" if i == 0 else None); ax.text(i, r["mean"] / 2, f"{show(r['mean'], 1)}\n本当の\n{show(r['share_of_true_pct'][0], 1)}%", ha="center", va="center", fontsize=9.5, color="white")
    ax.plot(range(5), [r["formula_from_100"] for r in use], color=GRAY, marker="D", ms=6, lw=0, label="式の値（物差し100の長さから）", zorder=6)
    ax.axhline(out["true_mean"], color=INK, ls=":", lw=1, label=f"本当の長さ {show(out['true_mean'], 1)}"); ax.set_xticks(range(5)); ax.set_xticklabels([f"物差し{r['ruler']}" for r in use]); ax.set_ylim(0, 3250); ax.set_ylabel("測った長さ")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); ax.set_title(f"物差しを100から5に縮めると、測った長さは{show(out['main']['growth_pct'][0], 1)}%伸びる（曲がりの強さ0.22）"); fig.tight_layout()
    save(fig, f"a{NO}_by_ruler.png", SRC + "2,000本の平均")

    # 図3：半分に縮めるごとの伸び
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True); ax = axes[0]; h = [r for r in out["halving"] if (r["from"], r["to"]) != (10, 5)]
    for i, r in enumerate(h):
        ax.bar(i, r["growth_pct"][0], width=.6, color=BLUE, label="数えた伸び" if i == 0 else None); ax.plot([i] * 2, r["growth_pct"][1:], color=INK, lw=1.2); ax.text(i, r["growth_pct"][0] / 2, show(r["growth_pct"][0]), ha="center", fontsize=9.5, color="white")
    ax.axhline(h[0]["formula_pct"], color=GRAY, ls="--", lw=1.4, label=f"式の値 {show(h[0]['formula_pct'])}%"); ax.set_xticks(range(len(h))); ax.set_xticklabels([f"{r['from']:g}→\n{r['to']:g}" for r in h], fontsize=9); ax.set_xlabel("物差しの長さ")
    ax.set_ylim(0, 13); ax.set_ylabel("半分に縮めたときの伸び（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); ax.set_title("主な線", fontsize=11)
    ax = axes[1]
    for (name, v), st, mk in zip(out["halving_cases"].items(), ("-", "--", ":"), "osD"):
        ax.plot(range(4), [x[0] for x in v], color=BLUE, ls=st, marker=mk, label=name)
        up = {"主": (.4,) * 4, "弱": (-.95, -.95, .4, .4), "細": (.4, .4, -.95, -.95)}[name[0]]
        for i, x in enumerate(v): ax.text(i, x[0] + up[i], show(x[0]), ha="center", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{p:g}→\n{s:g}" for p, s in HALF[1:5]], fontsize=9); ax.set_xlabel("物差しの長さ"); ax.set_xlim(-.4, 3.4); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3, columnspacing=1); ax.set_title("線の置き方を変える", fontsize=11)
    fig.suptitle("主な線は半分にするごとにほぼ同じ割合で伸び、細かいほど弱い線では伸びが小さくなる", y=1.01, fontsize=12.5); fig.tight_layout()
    save(fig, f"a{NO}_halving.png", SRC + "細い線は幅")

    # 図4：線の置き方
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); rows_h(ax, [r["case"] for r in out["cases"]], [r["growth_pct"] for r in out["cases"]], BLUE, 2, "%", label="物差しで測った長さの伸び")
    ax.set_xlim(0, 92); ax.set_xlabel("物差しを100から5に縮めたときの伸び（%）"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("伸びの大きさは、置いた曲がりの強さで大きく変わる"); fig.tight_layout()
    save(fig, f"a{NO}_cases.png", SRC + "細い線は幅")


if __name__ == "__main__":
    main()
