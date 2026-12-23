"""3529 全部の用語の一覧があっても、書き手が使うたびに1割は一覧を見ないと、ゆれる用語は何%残り、直す所は何%残るのか？（用語のゆれ）

共通の場（場の種3525）の200通りの文書を使う。一覧は用語1,000個の全部に、いちばん好まれる言い方を1つずつ載せる。
使う1回ごとに1割で一覧を見ず、自分の好きな言い方を使う（場面の種3529）。一覧がないときを100%として、残る割合を数える。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, written, count_forms, wavering, to_fix, waver_pct, fix_pct, chapter_writer, mean_band, ratio_band,
                    round_half_up, field_check, rounded, FIELD_EXPECTED, term_weight, DOCS, PER_CHAPTER, TOP_LOW, TOP_HIGH, REST,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, BROWN)

SCENE = 3529
SRC = "出典：作成者が置いた架空の用語と文書（乱数の種 3525、一覧を見ない所は 3529）"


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


def with_list(uses, form, skipped):
    """一覧のとおり（言い方0番）に書き、見なかった分だけ自分の好きな言い方にしたときの、言い方ごとの回数"""
    c = count_forms(skipped, form); c[..., 0] += (uses - skipped).sum(-1)
    return c


def each_use(field, rate, seed):
    """使う1回ごとに rate の割合で一覧を見ない。見なかった回数［文書×用語×章］"""
    u = field["uses"]
    return np.random.default_rng([seed, 0]).binomial(u, rate).astype(np.int32)


def compare(c, c0):
    """一覧ありの c と、一覧なしの c0。残る割合は一覧なしを100%とする"""
    left = c[..., 1:].sum(-1); g = wavering(c)
    return {"waver": mean_band(waver_pct(c)), "waver_left": pct(ratio_band(g.sum(1), wavering(c0).sum(1))),
            "fix_n": mean_band(left.sum(1)), "fix_left": pct(ratio_band(left.sum(1), to_fix(c0).sum(1)))}


def see(rate):
    return lambda lam, p: [lambda f, k: lam * 4 * (rate * (f == k) + (1 - rate) * (k == 0))] * 5


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field(); u, form = f["uses"], written(f); c0 = count_forms(u, form)
    b = each_use(f, .1, SCENE); c = with_list(u, form, b); left = c[..., 1:].sum(-1); g = wavering(c); g0 = wavering(c0)
    m = compare(c, c0)
    m.update({"base_waver": mean_band(waver_pct(c0)), "base_fix_n": mean_band(to_fix(c0).sum(1)), "base_fix_pct": mean_band(fix_pct(c0)),
              "base_waver_terms": float(g0.sum(1).mean()), "waver_terms": float(g.sum(1).mean()),
              "skipped_pct_of_uses": float(100 * b.sum() / u.sum()), "skipped_n": float(b.sum() / DOCS),
              "skipped_but_same_as_list_pct": float(100 * (1 - left.sum() / b.sum())),
              "off_list_pct_of_uses": float(100 * left.sum() / u.sum()),
              "one_place_among_waver": pct(ratio_band((g & (left == 1)).sum(1), g.sum(1))),
              "waver_top200": [float(100 * x[:, :200].mean()) for x in (g0, g)], "waver_rest800": [float(100 * x[:, 200:].mean()) for x in (g0, g)],
              "base_off_list_n": float(c0[..., 1:].sum() / DOCS), "to_fix_by_common_n": float(to_fix(c).sum() / DOCS)})
    out["main"] = m
    base = exact(plain([4] * 5)).mean(); w = exact(see(.1)).mean()
    out["formula"] = {"base_waver": base, "waver": w, "waver_left": 100 * w / base,
                      "off_list_pct_of_uses": 100 * .1 * (1 - (TOP_LOW + TOP_HIGH) / 2)}
    # 見ない割合を変える
    sw = {}
    for r in (.01, .03, .05, .1, .2, .5, .7, .8, .9, 1.0):
        sw[f"{round(100 * r)}%"] = compare(with_list(u, form, each_use(f, r, SCENE)), c0)
        sw[f"{round(100 * r)}%"]["formula_waver_left"] = (100 * exact(see(r)).mean() / base,) * 3
    out["by_rate"] = sw
    # 見ない1割の散らばり方を変える
    one = chapter_writer() == 0; h = np.where(one, np.random.default_rng([SCENE, 1]).binomial(u, .5), 0).astype(np.int32)
    whole = np.where(np.random.default_rng([SCENE, 2]).random(u.shape) < .1, u, 0)
    out["by_pattern"] = {"どの1回も1割で見ない": compare(c, c0), "1人だけが半分見ない": compare(with_list(u, form, h), c0),
                         "章ごと用語ごとに丸ごと見ない": compare(with_list(u, form, whole), c0)}
    out["pattern_skipped_pct"] = [float(100 * x.sum() / u.sum()) for x in (b, h, whole)]
    # 作り直し5通りと、置き方を変えた7通り
    def run(field, seed):
        a = count_forms(field["uses"], written(field)); d = compare(with_list(field["uses"], written(field), each_use(field, .1, seed)), a)
        d["base_waver"] = mean_band(waver_pct(a)); d["base_fix_n"] = mean_band(to_fix(a).sum(1)); return d
    rows = [run(make_field(s), s + 100) for s in REMAKE]
    out["remake"] = {"rows": rows, "range": spread(rows)}
    out["variants"] = {n: run(make_field(**kw), SCENE) for n, kw in VARIANTS.items()}
    # 1つ目の文書を1か所ずつ書いて数える
    out["naive_doc1"] = {"naive": naive(u[0], lambda t, ch, j: form[0, t, ch] if j < b[0, t, ch] else 0),
                         "main": [int(g[0].sum()), int(to_fix(c)[0].sum())]}
    with open(RES / "a3529_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "by_rate.csv", table(sw)); wcsv(RES / "by_pattern.csv", table(out["by_pattern"]))
    wcsv(RES / "settings.csv", table({"主な場": {k: run_main for k, run_main in m.items() if k in rows[0]},
                                      **{f"作り直し{i + 1}": r for i, r in enumerate(rows)}, **out["variants"]}))
    wcsv(DATA / "by_document.csv", [{"document": i + 1, "waver_terms_no_list": int(g0[i].sum()), "waver_terms_list": int(g[i].sum()),
                                     "to_fix_no_list": int(to_fix(c0)[i].sum()), "off_list": int(left[i].sum())} for i in range(DOCS)])

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.3)); lab = ["一覧なし", "全部の一覧あり\n（1割は見ない）"]
    bars(ax[0], [0, 1], [m["base_waver"], m["waver"]], [BLUE, ORANGE], "{:.2f}", "%")
    bars(ax[1], [0, 1], [m["base_fix_n"], m["fix_n"]], [BLUE, ORANGE], "{:,.1f}", "か所")
    ax[0].set_ylabel("ゆれた用語の割合（用語1,000個のうち %）"); ax[1].set_ylabel("直す所（1つの文書あたり、か所）")
    ax[0].set_title(f"ゆれた用語は {round_half_up(m['waver_left'][0], 1)}% が残る"); ax[1].set_title(f"直す所は {round_half_up(m['fix_left'][0], 1)}% が残る")
    for a in ax: a.set_xticklabels(lab)
    hs = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Line2D([], [], color=INK, lw=1.2)]
    ax[1].legend(hs, ["一覧なし", "一覧あり", "95%の幅"], frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); save(fig, "a3529_with_and_without_list.png", SRC + "。5人・20章、文書200通りの平均")

    fig, ax = plt.subplots(figsize=(8.4, 4.8)); x = [float(k[:-1]) for k in sw]
    ax.plot(x, [v["formula_waver_left"][0] for v in sw.values()], ":", color=INK, lw=1.4, label="ゆれた用語（式の値）", zorder=1)
    ax.plot(x, [v["waver_left"][0] for v in sw.values()], "o", color=ORANGE, ms=8, label="ゆれた用語（数えた値）")
    ax.plot(x, [v["fix_left"][0] for v in sw.values()], "-o", color=ORANGE, mfc="white", ms=8, mew=1.6, lw=1, label="直す所（数えた値）")
    ax.axhline(100, color=GRAY, lw=1); ax.text(1, 101.5, "一覧がないとき＝100%", fontsize=9, color=INK)
    ax.set_xlabel("使うたびに、一覧を見ない割合（%）"); ax.set_ylabel("残る割合（一覧がないとき＝100%）")
    ax.set_xlim(0, 103); ax.set_ylim(0, 122); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("1割では直す所のほうがずっと少なく残り、\n見ない割合が9割になると逆になる", linespacing=1.4)
    save(fig, "a3529_by_rate.png", SRC + "。文書200通りの平均", y=-0.03)

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4)); p = out["by_pattern"]
    lab = ["どの1回も\n1割で見ない", "1人だけが\n半分見ない", "章ごと用語ごとに\n丸ごと見ない"]; col = [ORANGE, BROWN, BROWN]
    bars(ax[0], [0, 1, 2], [v["waver"] for v in p.values()], col, "{:.2f}", "%")
    bars(ax[1], [0, 1, 2], [v["fix_n"] for v in p.values()], col, "{:.1f}", "か所")
    ax[0].set_ylabel("ゆれた用語の割合（用語1,000個のうち %）"); ax[1].set_ylabel("直す所（1つの文書あたり、か所）")
    ax[0].set_title("ゆれた用語は減る"); ax[1].set_title("直す所はほぼ同じ")
    for a in ax: a.set_xticklabels(lab, fontsize=9.5)
    ax[0].set_ylim(0, 22); ax[1].set_ylim(0, 580)
    hs = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BROWN), plt.Line2D([], [], color=INK, lw=1.2)]
    ax[0].legend(hs, ["主な置き方", "散らばり方を変えた例", "95%の幅"], frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("見ない分はどれも全体の約1割で、散らばり方だけが違う", y=1.0); fig.tight_layout()
    save(fig, "a3529_by_pattern.png", SRC + "。文書200通りの平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
