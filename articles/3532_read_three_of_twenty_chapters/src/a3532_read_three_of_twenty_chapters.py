"""3532 20章のうち3章だけを読んでゆれを探すと、文書全体でゆれている用語の何%が見つかり、それは直す所の何%にあたるのか？（用語のゆれ）

共通の場（場の種3525）の200通りの文書を使う。文書ごとに読む3章をでたらめに選び（場面の種3532）、
その3章の中で2つ以上の言い方が出た用語を「見つかった」とする。見つかった用語の、文書全体での直す所の合計も数える。
"""
import json, time
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, written, count_forms, wavering, to_fix, waver_pct, chapter_writer, mean_band, ratio_band, q_inv,
                    round_half_up, field_check, rounded, FIELD_EXPECTED, term_weight, DOCS, CHAPTERS, PER_CHAPTER, TOP_LOW, TOP_HIGH, REST,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, BROWN)

SCENE = 3532
SRC = "出典：作成者が置いた架空の用語と文書（乱数の種 3525、読む章の選び方は 3532）"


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


def pick(seed, n):
    """文書ごとに、読む n 章をでたらめに選ぶ［文書×章］"""
    return np.random.default_rng([seed, 0]).random((DOCS, CHAPTERS)).argsort(1).argsort(1) < n


def fixed(chapters):
    """どの文書でも同じ章を読む（1章目が0番）"""
    r = np.zeros((DOCS, CHAPTERS), bool); r[:, list(chapters)] = True
    return r


def read(uses, form, chosen):
    """見つかった用語・文書全体でゆれた用語・直す所"""
    c = count_forms(uses, form)
    return wavering(count_forms(np.where(chosen[:, None, :], uses, 0), form)), wavering(c), to_fix(c)


def measure(uses, form, chosen):
    h, g, x = read(uses, form, chosen)
    return {"found": pct(ratio_band(h.sum(1), g.sum(1))), "fix_covered": pct(ratio_band((x * h).sum(1), x.sum(1)))}


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field(); u, form = f["uses"], written(f); chosen = pick(SCENE, 3); h, g, x = read(u, form, chosen); m = measure(u, form, chosen)
    each, each_fix = 100 * h.sum(1) / g.sum(1), 100 * (x * h).sum(1) / x.sum(1)
    who = np.array([len(set(np.flatnonzero(r) % 5)) for r in chosen])
    m.update({"found_n": mean_band(h.sum(1)), "waver_n": mean_band(g.sum(1)), "fix_found_n": mean_band((x * h).sum(1)), "fix_n": mean_band(x.sum(1)),
              "missed_n": float((g & ~h).sum(1).mean()), "missed_fix_per_term": float((x * (g & ~h)).sum() / (g & ~h).sum()), "found_fix_per_term": float((x * h).sum() / h.sum()),
              "missed_one_place_pct": float(100 * ((x == 1) & g & ~h).sum() / (g & ~h).sum()), "found_one_place_pct": float(100 * ((x == 1) & h).sum() / h.sum()),
              "doc_found_q": [float(q_inv(each, a)) for a in (0, .1, .5, .9, 1)], "doc_fix_q": [float(q_inv(each_fix, a)) for a in (0, .1, .5, .9, 1)],
              "docs_zero_found": int((h.sum(1) == 0).sum()), "docs_fix_share_not_larger": int((each_fix <= each).sum()),
              "docs_by_writers": [int((who == k).sum()) for k in (1, 2, 3)],
              "found_by_writers": [100 * float(h[who == k].sum() / g[who == k].sum()) for k in (1, 2, 3)],
              "fix_by_writers": [100 * float((x * h)[who == k].sum() / x[who == k].sum()) for k in (1, 2, 3)]})
    for a, b in ((0, 200), (200, 1000)):
        s = slice(a, b); m[f"found_{a + 1}_{b}"] = pct(ratio_band(h[:, s].sum(1), g[:, s].sum(1)))
        m[f"fix_covered_{a + 1}_{b}"] = pct(ratio_band((x * h)[:, s].sum(1), x[:, s].sum(1)))
    out["main"] = m
    # 式の値：読む章を書き手の人数で場合分けする
    base = exact(plain([4] * 5)).mean(); e2, e3 = 100 * exact(plain([2, 1])).mean() / base, 100 * exact(plain([1, 1, 1])).mean() / base
    tot = comb(20, 3); p1, p2 = 5 * comb(4, 3) / tot, 5 * comb(4, 2) * 16 / tot
    out["formula"] = {"chance_1_2_3_writers_pct": [100 * p1, 100 * p2, 100 * (1 - p1 - p2)], "found_1_2_3_writers": [0.0, e2, e3], "found_random3": p2 * e2 + (1 - p1 - p2) * e3}
    # 読む章の決め方
    blk = f["fav"][:, :, np.arange(CHAPTERS) // 4]
    out["which"] = {"でたらめな3章（主）": measure(u, form, chosen), "1〜3章目（3人の章）": measure(u, form, fixed((0, 1, 2))), "1・2・6章目（2人の章）": measure(u, form, fixed((0, 1, 5))),
                    "1・6・11章目（同じ1人の章）": measure(u, form, fixed((0, 5, 10))),
                    "1人が4章続けて書く文書の1〜3章目": measure(u, blk, fixed((0, 1, 2))), "1人が4章続けて書く文書のでたらめな3章": measure(u, blk, chosen)}
    # 読む章の数
    out["by_chapters"] = {f"{n}章": measure(u, form, pick(SCENE, n)) for n in (1, 2, 3, 5, 10, 15, 20)}
    out["writers"] = {"書き手2人": measure(u, written(f, 2), chosen), "書き手10人": measure(u, written(f, 10), chosen)}
    rows = [measure(q["uses"], written(q), pick(s + 100, 3)) for s in REMAKE for q in (make_field(s),)]
    out["remake"] = {"rows": rows, "range": spread(rows)}
    out["variants"] = {n: measure(q["uses"], written(q), chosen) for n, kw in VARIANTS.items() for q in (make_field(**kw),)}
    # 1つ目の文書を1か所ずつ書いて数える（全体と、読んだ3章だけ）
    w = lambda t, ch, j: f["fav"][0, t, ch % 5]
    out["naive_doc1"] = {"naive": [naive(u[0], w)[0], naive(np.where(chosen[0], u[0], 0), w)[0]], "main": [int(g[0].sum()), int(h[0].sum())]}
    with open(RES / "a3532_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "which_chapters.csv", table(out["which"])); wcsv(RES / "by_chapters.csv", table(out["by_chapters"]))
    wcsv(RES / "settings.csv", table({"主な場": {k: m[k] for k in rows[0]}, **out["writers"], **{f"作り直し{i + 1}": r for i, r in enumerate(rows)}, **out["variants"]}))
    wcsv(DATA / "by_document.csv", [{"document": i + 1, "chapters_read": " ".join(str(k + 1) for k in np.flatnonzero(chosen[i])), "writers_read": int(who[i]), "waver_terms": int(g[i].sum()),
                                     "found_terms": int(h[i].sum()), "to_fix": int(x[i].sum()), "to_fix_of_found": int((x * h)[i].sum())} for i in range(DOCS)])

    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.4))
    bars(ax[0], [0, 1], [m["waver_n"], m["found_n"]], [BLUE, ORANGE], "{:.1f}", "個"); bars(ax[1], [0, 1], [m["fix_n"], m["fix_found_n"]], [BLUE, ORANGE], "{:,.1f}", "か所")
    ax[0].set_xticklabels(["文書全体で\nゆれた用語", "3章で\n見つかった用語"]); ax[1].set_xticklabels(["文書全体の\n直す所", "見つかった用語の\n直す所"])
    ax[0].set_ylabel("用語の数（1つの文書あたり、個）"); ax[1].set_ylabel("直す所（1つの文書あたり、か所）")
    ax[0].set_title(f"用語では {round_half_up(m['found'][0], 1)}% が見つかる"); ax[1].set_title(f"直す所では {round_half_up(m['fix_covered'][0], 1)}% にあたる")
    hs = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Line2D([], [], color=INK, lw=1.2)]
    ax[0].legend(hs, ["文書全体", "3章を読んで見つかった分", "95%の幅"], frameon=False, fontsize=9, loc="upper right"); fig.tight_layout()
    save(fig, "a3532_found_and_fix.png", SRC + "。5人・20章、文書200通りの平均")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True); jit = np.random.default_rng([SCENE, 1]).uniform(-.25, .25, DOCS)
    for a, v, me, t in ((ax[0], each, m["found_by_writers"], "見つかった用語（ゆれた用語のうち）"), (ax[1], each_fix, m["fix_by_writers"], "見つかった用語の直す所（全部の直す所のうち）")):
        a.plot(who + jit, v, "o", color=LIGHT, ms=4, label="文書1つずつ（200通り）")
        for k in (1, 2, 3): a.plot([k - .33, k + .33], [me[k - 1]] * 2, color=ORANGE, lw=3, label="まとめた割合" if k == 1 else None)
        a.set_xticks([1, 2, 3]); a.set_xticklabels([f"{k}人の章\n（{q}通り）" for k, q in zip((1, 2, 3), m["docs_by_writers"])]); a.set_title(t, fontsize=11.5); a.set_ylim(-3, 106)
        a.set_xlabel("読んだ3章を書いた人の数")
    ax[0].set_ylabel("割合（%）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.suptitle("3章とも同じ人の章だと、1つも見つからない", y=1.0); fig.tight_layout()
    save(fig, "a3532_by_writers_read.png", SRC)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); bc = out["by_chapters"]; xx = [int(k[:-1]) for k in bc]
    for a, w, t in ((ax[0], "found", "見つかった用語（ゆれた用語のうち）"), (ax[1], "fix_covered", "見つかった用語の直す所（全部の直す所のうち）")):
        v = [d[w][0] for d in bc.values()]
        a.vlines(xx, [d[w][1] for d in bc.values()], [d[w][2] for d in bc.values()], color=INK, lw=1.2, label="95%の幅", zorder=3); a.plot(xx, v, "-o", color=ORANGE, ms=7, lw=1, label="でたらめに選んで読む")
        for q, y in zip(xx, v): a.annotate(f"{round_half_up(y, 1)}%", (q, y), xytext=(7, -12), textcoords="offset points", fontsize=9) if q < 20 else a.annotate("100%", (q, y), xytext=(-4, 7), textcoords="offset points", ha="right", fontsize=9)
        a.set_xlim(0, 21); a.set_ylim(-9, 112); a.set_xticks([1, 3, 5, 10, 15, 20]); a.set_xlabel("読む章の数（20章のうち）"); a.set_title(t, fontsize=11.5)
    ax[0].set_ylabel("割合（%）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout()
    save(fig, "a3532_by_chapters.png", SRC + "。文書200通りの平均どうしの割り算")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
