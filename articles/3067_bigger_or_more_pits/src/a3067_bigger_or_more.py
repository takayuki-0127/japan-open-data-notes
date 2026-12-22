"""3067 物がまばらな場所と多い場所とで、穴1つの広さを4倍にするのと穴の数を2倍にするのとでは、どちらが径15mの場所を何倍見つけやすいのか？（試し掘りの間隔）

物は場所の中に、1㎡あたり同じ多さででたらめに埋まっていると置く。穴1つから1つ以上出る割合は 1−exp(−物の多さ×穴の広さ)。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3067
SRC = "出典：作成者が置いた架空の土地（乱数の種 3057）"
REDO = [NO * 100 + k for k in range(1, 6)]      # 場を作り直す種（5通り）
EB = dict(ecolor=INK, elinewidth=1, capsize=3)
NEWSTYLE = dict(edgecolor=INK, linewidth=.8)


def rng(*k): return np.random.default_rng(list(k))
def pct(f): return 100.0 * f.mean(-1)             # 1回ごとの割合（%）
def band(v): return dict(zip(("mean", "lo", "hi"), mean_band(v)))
def ratio(x, y, k=1.0): return dict(zip(("mean", "lo", "hi"), boot_band(lambda a, b: k * a / b, x, y)))
def flat(name, r): return {f"{name}_{k}": v for k, v in r.items()}
def err(rs): v = np.array([r["mean"] for r in rs]); return v, np.array([[r["mean"] - r["lo"] for r in rs], [r["hi"] - r["mean"] for r in rs]])
def r_(x, nd=1): return f"{round_half_up(x, nd):.{nd}f}"
def span(rows, k): return {"min": min(r[k] for r in rows), "max": max(r[k] for r in rows)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows: f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check():
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


D = 15.0                                         # 場所の径（m）
DENS = (.02, .05, .1, .2, .3, .5, .6, float(np.log(2)), .8, 1., 1.5, 2., 3., 5.)   # 1㎡あたりの物の数
KS = ("base", "wide", "more", "wide2")           # もと／広さ4倍／数2倍／広さ2倍（掘る広さを数2倍とそろえた確かめ）
SHIFTS = ((.5, .5), (0., 0.))                    # もとの並びと、ますの真ん中


def out_share(l, area=1.0): return 1 - np.exp(-l * area)      # 1㎡に l 個のとき、広さ area の穴1つから1つ以上出る割合


def cell_shares(d):
    """20m四方の1ますを1,000×1,000に区切り、当たる穴が0・1・2個の割合。もと（324個）と数2倍（648個）"""
    g = (np.arange(1000) + .5) / 1000 * 20; a = np.zeros(3); b = np.zeros(3)
    for part in np.array_split(g, 10):
        q = np.stack(np.meshgrid(g, part), -1); n = [hit_count(q, d, 20., shift=s) for s in SHIFTS]
        a += np.bincount(n[0].ravel(), minlength=3)[:3]; b += np.bincount((n[0] + n[1]).ravel(), minlength=3)[:3]
    return a / a.sum(), b / b.sum()


def cell_hits(d):
    g = (np.arange(1000) + .5) / 1000 * 20; q = np.stack(np.meshgrid(g, g), -1)
    return [np.concatenate([hit_count(z, d, 20., shift=s) for z in np.array_split(q, 10)]) for s in SHIFTS]


def formula(w1, w2, l):
    p = out_share(l); f = lambda w, x: float((w * (1 - (1 - x) ** np.arange(len(w)))).sum())
    r = {"base": f(w1, p), "wide": f(w1, out_share(l, 4)), "more": f(w2, p), "wide2": f(w1, out_share(l, 2))}
    return {k: 100 * v for k, v in r.items()}


def cross(fn, lo=.1, hi=3.):
    """広さ4倍÷数2倍が1倍になる物の多さ（2つに分けて狭める）"""
    for _ in range(60):
        k = (lo + hi) / 2; lo, hi = (k, hi) if fn(k) > 1 else (lo, k)
    return float(lo)


def edge_areas():
    """穴を8×8に細かく分け、場所の中に入る広さ（㎡）を出す。もと・広さ4倍・数2倍の順（1ますを250×250に区切る）"""
    g = ((np.arange(1000) + .5) / 1000 * 20)[::4]; q = np.stack(np.meshgrid(g, g), -1); e = (np.arange(8) + .5) / 8 - .5; r = []
    for side, sh in ((1., SHIFTS[:1]), (2., SHIFTS[:1]), (1., SHIFTS)):
        A = 0
        for s in sh:
            dx, dy, _, _ = holes_near(q, 20., D / 2 + 2, shift=s)
            for ex in e:
                for ey in e: A = A + ((dx + ex * side) ** 2 + (dy + ey * side) ** 2 < D * D / 4).sum(-1) * side * side / 64
        r.append(A)
    return r


def counts(F, l, n1, n2):
    p = out_share(l); u = F["u"]
    return {"base": pct(found_by_count(n1, u, p)), "wide": pct(found_by_count(n1, u, out_share(l, 4))), "more": pct(found_by_count(n2, u, p)), "wide2": pct(found_by_count(n1, u, out_share(l, 2)))}


def main():
    out = {"field_check": check()}; F = make_field(); n1 = hit_count(F["xy"], D, 20.); n2 = n1 + hit_count(F["xy"], D, 20., shift=(0., 0.)); w1, w2 = cell_shares(D)
    out["hit"] = {"base_1plus_pct": band(pct(n1 > 0)), "more_1plus_pct": band(pct(n2 > 0)), "more_two_pct": band(pct(n2 == 2)), "cell_base": [float(x) for x in 100 * w1], "cell_more": [float(x) for x in 100 * w2]}
    out["dug"] = {"base_m2": 324, "wide_m2": 1296, "more_m2": 648, "wide2_m2": 648}; rows = []
    for l in DENS:
        c = counts(F, l, n1, n2); f = formula(w1, w2, l); r = {"per_m2": l, "out_1m2_pct": 100 * float(out_share(l)), "out_4m2_pct": 100 * float(out_share(l, 4))}
        for k in KS: r.update(flat(k, band(c[k]))); r[k + "_formula"] = f[k]
        for nm, a, b in (("wide_over_more", "wide", "more"), ("wide_over_base", "wide", "base"), ("more_over_base", "more", "base"), ("more_over_wide2", "more", "wide2")):
            r.update(flat(nm, ratio(c[a], c[b]))); r[nm + "_formula"] = f[a] / f[b]
        rows.append(r)
    out["by_density"] = rows; out["main"] = {"sparse": rows[2], "dense": rows[11]}
    fr = lambda l: (lambda f: f["wide"] / f["more"])(formula(w1, w2, l)); k = cross(fr); out["cross"] = {"per_m2": k, "out_1m2_pct": 100 * float(out_share(k))}
    A = edge_areas(); es = lambda l: [float(100 * (1 - np.exp(-l * a)).mean()) for a in A]; edge = []
    for l in (.1, .6, 2.):
        v = es(l); edge.append({"per_m2": l, "base": v[0], "wide": v[1], "more": v[2], "wide_over_more": v[1] / v[2], "wide_over_more_center_rule": fr(l)})
    lo, hi = .1, 3.
    for _ in range(25):
        z = (lo + hi) / 2; v = es(z); lo, hi = (z, hi) if v[1] > v[2] else (lo, z)
    out["edge"] = {"rows": edge, "cross_per_m2": lo}; dia = []
    for d in (10., 15., 20., 30.):
        a, b = cell_hits(d); b = a + b
        for l in (.1, .6, 2.):
            x, y = 100 * (1 - np.exp(-4 * l * a)).mean(), 100 * (1 - np.exp(-l * b)).mean(); dia.append({"diameter_m": d, "per_m2": l, "wide_formula": float(x), "more_formula": float(y), "wide_over_more_formula": float(x / y)})
    out["by_diameter"] = dia; redo = []
    for s in REDO:
        H = make_field(s); a = hit_count(H["xy"], D, 20.); b = a + hit_count(H["xy"], D, 20., shift=(0., 0.)); r = {"seed": s}
        for nm, l in (("sparse", .1), ("dense", 2.)):
            c = counts(H, l, a, b); r.update({f"{nm}_{q}": float(c[q].mean()) for q in KS[:3]}); r[nm + "_wide_over_more"] = float(c["wide"].mean() / c["more"].mean())
        redo.append(r)
    out["redo"] = {"rows": redo, "span": {q: span(redo, q) for q in list(redo[0])[1:]}}
    json.dump(out, open(RES / "a3067_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_density.csv", rows); wcsv(RES / "edge.csv", edge); wcsv(RES / "by_diameter.csv", dia); wcsv(RES / "redo.csv", redo)
    wcsv(DATA / "hits_per_site.csv", [{"holes_in_site": i, "base_324": int((n1 == i).sum()), "more_648": int((n2 == i).sum())} for i in range(3)])

    B = lambda r, k: {q: r[f"{k}_{q}"] for q in ("mean", "lo", "hi")}; X = [r["per_m2"] for r in rows]
    # 図1
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), sharey=True)
    for ax, r, tt in ((axes[0], rows[2], "まばらな場所（1㎡に0.1個）"), (axes[1], rows[11], "多い場所（1㎡に2個）")):
        v, e = err([B(r, k) for k in KS[:3]]); bs = ax.bar(range(3), v, .55, color=[BLUE, BROWN, GREEN], yerr=e, error_kw=EB, label=["もと（1㎡の穴を324個）", "広さ4倍（4㎡の穴を324個）", "数2倍（1㎡の穴を648個）"])
        q, = ax.plot(np.arange(3) + .17, [r[k + "_formula"] for k in KS[:3]], "D", color=GRAY, mec="white", ms=7, label="式の値")
        for i, z in enumerate(v): ax.text(i, z + 2, r_(z) + "%", ha="center")
        ax.set_xticks(range(3)); ax.set_xticklabels(["もと\n（掘る広さ324㎡）", "広さ4倍\n（掘る広さ1,296㎡）", "数2倍\n（掘る広さ648㎡）"], fontsize=9.5); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 90)
    axes[0].set_ylabel("径15mの場所が見つかる割合（%）"); axes[0].legend(frameon=False, loc="upper left", fontsize=9.5); fig.suptitle("置いた2つの多さでは、まばらなら広い穴、多ければ数の多い穴のほうが見つかる", y=1.0)
    save(fig, "a3067_sparse_vs_dense.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); v, e = err([B(r, "wide_over_more") for r in rows]); ls = np.geomspace(.02, 5, 200)
    ax.plot(ls, [fr(z) for z in ls], color=GRAY, lw=2, label="式の値"); ax.errorbar(X, v, yerr=e, fmt="o", color=BLUE, mfc=INK, mec=INK, ecolor=INK, elinewidth=1, capsize=3, ms=5, label="数えた値（5,000回の平均の比）")
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.annotate(f"入れかわる所：1㎡に約{r_(k, 2)}個\n（1㎡の穴1つから出る割合 約{r_(out['cross']['out_1m2_pct'], 0)}%）", (k, 1), (1.0, 1.32), arrowprops=dict(arrowstyle="-", color=INK, lw=.8), fontsize=10)
    ax.set_xscale("log"); t = [.02, .05, .1, .2, .5, 1, 2, 5]; ax.set_xticks(t); ax.set_xticklabels([f"{z:g}" for z in t]); ax.minorticks_off(); ax.set_ylim(0, 2.2); ax.set_xlabel("物の多さ（1㎡あたりの個数、等しい倍率の目盛り）"); ax.set_ylabel("広さ4倍÷数2倍（見つかる割合の比）")
    ax.text(.021, 1.06, "線より上：広さ4倍のほうが見つかる", fontsize=9.5); ax.text(.021, .9, "線より下：数2倍のほうが見つかる", fontsize=9.5); ax.set_title("物の多さで、広い穴と多い穴の順が入れかわる"); ax.legend(frameon=False, loc="lower left")
    save(fig, "a3067_ratio_by_density.png", SRC + "。径15mの場所。掘る広さの合計は、広さ4倍1,296㎡・数2倍648㎡で同じではない")
    # 図3
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); fm = [formula(w1, w2, z) for z in ls]
    for q, c, mk, st, nm in (("wide", BROWN, "o", "-", "広さ4倍"), ("more", GREEN, "s", "--", "数2倍")):
        ax.plot(ls, [z[q] / z["base"] for z in fm], color=c, ls=st, lw=1.6); v, e = err([B(r, q + "_over_base") for r in rows]); ax.errorbar(X, v, yerr=e, fmt=mk, color=c, ecolor=INK, elinewidth=1, capsize=3, ms=6, label=nm + "（点は数えた値、線は式）")
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xscale("log"); ax.set_xticks(t); ax.set_xticklabels([f"{z:g}" for z in t]); ax.minorticks_off(); ax.set_ylim(0, 4.6); ax.set_xlabel("物の多さ（1㎡あたりの個数、等しい倍率の目盛り）"); ax.set_ylabel("もと（1㎡の穴を324個）の何倍か")
    ax.set_title("広さの効き目は物が多いと消え、数の効き目は約2倍のまま残る"); ax.legend(frameon=False)
    save(fig, "a3067_times_of_base.png", SRC + "。径15mの場所。掘る広さの合計は、広さ4倍1,296㎡・数2倍648㎡で同じではない")


if __name__ == "__main__":
    main()
