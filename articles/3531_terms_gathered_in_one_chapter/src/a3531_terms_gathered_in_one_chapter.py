"""3531 章ごとに書き手を分けるとき、同じ用語が1つの章に集まる分け方にすると、ゆれる用語は何ポイント減り、いちばん多い言い方でない所の割合は何ポイント減るのか？（用語のゆれ）

共通の場（場の種3525）の書き手と好みはそのままにして、用語の出る章だけを変える。用語ごとに中心の章を1つ決め、
出る回数の8割をその章に、残り2割を20章全部に同じように散らす（場面の種3531）。合計の回数の平均は変えない。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, written, count_forms, wavering, to_fix, waver_pct, fix_pct, mean_band, ratio_band,
                    round_half_up, field_check, rounded, FIELD_EXPECTED, term_weight, DOCS, TERMS, CHAPTERS, PER_CHAPTER, TOP_LOW, TOP_HIGH, REST,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, BROWN)

SCENE = 3531
SRC = "出典：作成者が置いた架空の用語と文書（乱数の種 3525、集めた側の回数は 3531）"


def exact(rate, skew=1.0, per=PER_CHAPTER, low=TOP_LOW, high=TOP_HIGH, points=400):
    """ゆれた用語の割合の式の値（%。用語ごと）。rate(lam, p) は書き手ごとに、好きな言い方が f のとき
    言い方 k が出る平均回数を返す関数の並び。書き手どうしは別々なので、「言い方 k しか出ない割合」を掛け算で出す"""
    q = low + (high - low) * (np.arange(points) + .5) / points
    p = np.stack([q] + [(1 - q) * r for r in REST]); lam = per * term_weight(skew)[:, None]
    alls = [[[np.asarray(w(f, k)) for k in range(4)] for f in range(4)] for w in rate(lam, p)]
    none = 1.0; res = 1.0
    for a in alls:
        none = none * np.exp(-sum(a[0][k] for k in range(4)))
    for k in range(4):
        one = 1.0
        for a in alls:
            one = one * sum(p[f] * np.exp(-sum(a[f][j] for j in range(4) if j != k)) for f in range(4))
        res = res - one
    return (100 * (res + 3 * none)).mean(1)


def plain(chapters_each):
    """書き手ごとの受け持ちの章の数だけで決まる、いつもの書き方"""
    return lambda lam, p: [lambda f, k, m=m: lam * m * (f == k) for m in chapters_each]


def pct(b):
    """割合の三つ組（値・幅の下・幅の上）を % にする"""
    return tuple(100 * i for i in b)


def cut(a, b):
    """b に対して a が何%減ったか（平均どうしの割り算。値・幅の下・幅の上）"""
    r = ratio_band(a, b)
    return 100 * (1 - r[0]), 100 * (1 - r[2]), 100 * (1 - r[1])


def spread(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k][0] for r in rows), max(r[k][0] for r in rows)] for k in rows[0]}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def table(d):
    """条件ごとの三つ組を、csv の行にする"""
    out = []
    for name, v in d.items():
        r = {"condition": name}
        for k, b in v.items():
            r[k], r[k + "_low"], r[k + "_high"] = (float(i) for i in b)
        out.append(r)
    return out


def naive(uses, form_of):
    """1つの文書を、1か所ずつ順に書いて数える素朴な作り。form_of(用語, 章, 何回目) が言い方を返す"""
    wav = fix = 0
    for t in range(uses.shape[0]):
        seen = {}
        for c in range(uses.shape[1]):
            for j in range(int(uses[t, c])):
                k = int(form_of(t, c, j)); seen[k] = seen.get(k, 0) + 1
        wav += len(seen) >= 2; fix += sum(seen.values()) - max(seen.values(), default=0)
    return [int(wav), int(fix)]


def bars(ax, x, vals, colors, fmt, unit):
    """棒と幅の線と数字。vals は三つ組か1つの値"""
    v = [b[0] if isinstance(b, (tuple, list)) else b for b in vals]; top = max(v) or 1
    ax.bar(x, v, color=colors, width=0.6)
    for xi, b, vv in zip(x, vals, v):
        hi = vv
        if isinstance(b, (tuple, list)):
            ax.plot([xi, xi], [b[1], b[2]], color=INK, lw=1.2); hi = b[2]
        ax.text(xi, hi + top * 0.025, fmt.format(round_half_up(vv, 1) if ".1f" in fmt else round_half_up(vv, 2)) + unit, ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(x); ax.set_ylim(0, top * 1.18)


REMAKE = [352501, 352502, 352503, 352504, 352505]
VARIANTS = {   # 置き方を1つだけ変えた7通り
    "出やすさの偏りなし": dict(skew=0.0), "出やすさの偏りを弱く（−0.7乗）": dict(skew=0.7),
    "好まれる割合を全部50%": dict(low=.5, high=.5), "好まれる割合を80〜95%": dict(low=.8, high=.95),
    "1人が同じ用語を平均1回": dict(per=250), "1人が同じ用語を平均10回": dict(per=2500), "書き手の癖が3割の用語にある": dict(habit=.3)}


def gather(seed, near=.8, per=PER_CHAPTER, skew=1.0):
    """用語ごとに中心の章をでたらめに1つ決め、出る回数の near の割合をその章に集める（合計の平均は変えない）"""
    home = np.random.default_rng([seed, 0]).integers(0, CHAPTERS, (DOCS, TERMS)); lam = per * CHAPTERS * term_weight(skew)[None, :, None]
    part = np.where(np.arange(CHAPTERS) == home[..., None], near + (1 - near) / CHAPTERS, (1 - near) / CHAPTERS)
    return np.random.default_rng([seed, 1]).poisson(lam * part).astype(np.int32), home


def compare(c, c0):
    return {"waver_down": mean_band(waver_pct(c0) - waver_pct(c)), "fix_down": mean_band(fix_pct(c0) - fix_pct(c)),
            "base_waver": mean_band(waver_pct(c0)), "waver": mean_band(waver_pct(c)), "base_fix": mean_band(fix_pct(c0)), "fix": mean_band(fix_pct(c)),
            "waver_cut": cut(wavering(c).sum(1), wavering(c0).sum(1)), "fix_cut": cut(to_fix(c).sum(1), to_fix(c0).sum(1))}


def near_rate(near):
    """中心の章を受け持つ1人と、ほかの4人の、平均の回数"""
    a = 4 * (1 - near) / CHAPTERS
    return lambda lam, p: [lambda f, k: lam * CHAPTERS * (near + a) * (f == k)] + [lambda f, k: lam * CHAPTERS * a * (f == k)] * 4


def writers_seen(uses, writers=5):
    """用語ごとに、その用語を使った書き手の数"""
    w = np.arange(CHAPTERS) % writers
    return (np.stack([uses[:, :, w == j].sum(-1) for j in range(writers)], -1) > 0).sum(-1)


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field(); u, form = f["uses"], written(f); v, home = gather(SCENE); c0, c = count_forms(u, form), count_forms(v, form)
    g0, g = wavering(c0), wavering(c); x0, x = to_fix(c0), to_fix(c); m = compare(c, c0); n0, n = writers_seen(u), writers_seen(v)
    atb = lambda q, h: float(100 * np.take_along_axis(q, h[..., None], -1).sum() / q.sum())
    m.update({"base_uses": float(u.sum() / DOCS), "uses": float(v.sum() / DOCS), "uses_in_home_chapter_pct": atb(v, home),
              "base_fix_n": float(x0.sum() / DOCS), "fix_n": float(x.sum() / DOCS), "base_waver_terms": float(g0.sum() / DOCS), "waver_terms": float(g.sum() / DOCS),
              "one_writer_only_pct": [float(100 * (n0 == 1).mean()), float(100 * (n == 1).mean())], "all_five_writers_pct": [float(100 * (n0 == 5).mean()), float(100 * (n == 5).mean())],
              "docs_waver_not_down": int((waver_pct(c) >= waver_pct(c0)).sum()), "docs_fix_not_down": int((fix_pct(c) >= fix_pct(c0)).sum())})
    for a, b in ((0, 200), (200, 1000)):
        s = slice(a, b)
        m[f"terms_{a + 1}_{b}"] = {"waver": [float(100 * g0[:, s].mean()), float(100 * g[:, s].mean())],
                                  "fix": [float(100 * x0[:, s].sum() / c0[:, s].sum()), float(100 * x[:, s].sum() / c[:, s].sum())]}
    out["main"] = m
    base = exact(plain([4] * 5)).mean(); w = exact(near_rate(.8)).mean()
    out["formula"] = {"base_waver": base, "waver": w, "waver_down": base - w}
    # 集める割合を変える
    sw = {}
    for r in (0, .3, .5, .8, .9, .95, 1.0):
        d = compare(count_forms(gather(SCENE, r)[0], form), c0); d["formula_waver_down"] = (base - exact(near_rate(r)).mean(),) * 3; sw[f"{round(100 * r)}%"] = d
    out["by_near"] = sw
    # 人数・作り直し・置き方
    def run(field, seed, writers=5, **k):
        w = written(field, writers); return compare(count_forms(gather(seed, **k)[0], w), count_forms(field["uses"], w))
    out["writers"] = {"書き手2人": run(f, SCENE, 2), "書き手10人": run(f, SCENE, 10)}
    rows = [run(make_field(s), s + 100) for s in REMAKE]
    out["remake"] = {"rows": rows, "range": spread(rows)}
    out["variants"] = {n: run(make_field(**kw), SCENE, **{k: kw[k] for k in ("per", "skew") if k in kw}) for n, kw in VARIANTS.items()}
    out["naive_doc1"] = {"naive": naive(v[0], lambda t, ch, j: f["fav"][0, t, ch % 5]), "main": [int(g[0].sum()), int(x[0].sum())]}
    with open(RES / "a3531_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "by_near.csv", table(sw))
    keep = lambda d: {k: d[k] for k in rows[0]}
    wcsv(RES / "settings.csv", table({"主な場": keep(m), **out["writers"], **{f"作り直し{i + 1}": r for i, r in enumerate(rows)}, **out["variants"]}))
    wcsv(DATA / "by_document.csv", [{"document": i + 1, "waver_terms_spread": int(g0[i].sum()), "waver_terms_gathered": int(g[i].sum()), "to_fix_spread": int(x0[i].sum()),
                                     "to_fix_gathered": int(x[i].sum()), "uses_spread": int(u[i].sum()), "uses_gathered": int(v[i].sum())} for i in range(DOCS)])

    y1, y2 = "ゆれた用語の割合（用語1,000個のうち %）", "いちばん多い言い方でない所の割合\n（用語の延べ回数のうち %）"
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.3))
    bars(ax[0], [0, 1], [m["base_waver"], m["waver"]], [BLUE, ORANGE], "{:.2f}", "%"); bars(ax[1], [0, 1], [m["base_fix"], m["fix"]], [BLUE, ORANGE], "{:.2f}", "%")
    for a, y, t in ((ax[0], y1, f"ゆれた用語は {round_half_up(m['waver_down'][0], 2)} ポイント減"), (ax[1], y2, f"直す所の割合は {round_half_up(m['fix_down'][0], 2)} ポイント減")):
        a.set_xticklabels(["20章に\n同じように出る", "8割が\n1つの章に集まる"]); a.set_ylabel(y, linespacing=1.6); a.set_title(t, fontsize=12)
    hs = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Line2D([], [], color=INK, lw=1.2)]
    ax[1].legend(hs, ["同じように出る", "8割を集める", "95%の幅"], frameon=False, fontsize=9, loc="upper right"); fig.tight_layout()
    save(fig, "a3531_spread_and_gathered.png", SRC + "。5人・20章、文書200通りの平均")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True); xx = [float(k[:-1]) for k in sw]
    fx = np.linspace(0, 1, 41); ax[0].plot(100 * fx, [base - exact(near_rate(r), points=100).mean() for r in fx], ":", color=INK, lw=1.4, label="式の値")
    for a, w, t in ((ax[0], "waver_down", "ゆれた用語の割合"), (ax[1], "fix_down", "いちばん多い言い方でない所の割合")):
        a.plot(xx, [d[w][0] for d in sw.values()], "o" if w == "waver_down" else "-o", color=ORANGE, ms=7, lw=1, label="集めたときの減り（数えた値）")
        for q, d in zip(xx, sw.values()):
            if q in (30, 50, 80, 90): a.annotate(f"{q:.0f}%集める：{round_half_up(d[w][0], 2)}", (q, d[w][0]), xytext=(-8, 6), textcoords="offset points", ha="right", fontsize=9)
        a.set_title(t); a.set_xlabel("1つの章に集める割合（%）"); a.set_xlim(-3, 103); a.set_ylim(-1.5, 54); a.axhline(0, color=GRAY, lw=.8); a.legend(frameon=False, fontsize=9, loc="upper left")
    ax[0].set_ylabel("同じように出る場からの減り（ポイント）"); fig.suptitle("3割集めても、どちらも2ポイント台しか減らない", y=1.0); fig.tight_layout()
    save(fig, "a3531_by_near.png", SRC + "。文書200通りの平均")

    allv = {"主な場（5人・8割集める）": m, "3割だけ集める": sw["30%"], **out["writers"], **out["variants"]}; order = list(allv); yy = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for a, w, t in ((ax[0], "waver_down", "ゆれた用語の割合の減り（ポイント）"), (ax[1], "fix_down", "いちばん多い言い方でない所の割合の減り（ポイント）")):
        for i, (y, nm) in enumerate(zip(yy, order)):
            d = allv[nm][w]; a.plot([d[1], d[2]], [y, y], color=INK, lw=1.2); a.plot(d[0], y, "o", color=(ORANGE, BROWN)[i] if i < 2 else GRAY, ms=8)
            a.text(d[2] + .8, y, f"{round_half_up(d[0], 2):.2f}", va="center", fontsize=9)
        a.set_xlim(0, 36); a.set_xlabel(t); a.grid(axis="x", color="#e8e8e4", lw=.8); a.set_axisbelow(True)
    ax[0].set_yticks(yy); ax[0].set_yticklabels(order, fontsize=9.5)
    hs = [plt.Line2D([], [], marker="o", ls="", color=q, ms=8) for q in (ORANGE, BROWN, GRAY)] + [plt.Line2D([], [], color=INK, lw=1.2)]
    fig.legend(hs, ["主な場", "ほとんど減らない例", "人数・置き方を変えた確かめ", "95%の幅"], frameon=False, fontsize=9.5, ncol=4, loc="upper center", bbox_to_anchor=(.55, 1.05))
    fig.tight_layout(); save(fig, "a3531_settings.png", SRC + "。文書200通りの平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
