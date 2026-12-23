"""3533 いちばん多い言い方にそろえるのと、最初に出た言い方にそろえるのとで、直す所の数は何割違うのか？（用語のゆれ）

共通の場（場の種3525）の文書を直さずに書き、用語ごとにそろえる先を決めて、その言い方でない所を数える。
そろえる先は3つ：いちばん多い言い方・最初に出た言い方・みんなの好みの言い方（いちばん好まれる言い方）。
"""
import json
from common import *

REMAKE = [352501, 352502, 352503, 352504, 352505]      # 場を作り直す種
VARIANTS = [                                           # 置き方を1つだけ変えた場
    ("出やすさの偏りなし", dict(skew=0.0)), ("出やすさの偏りを弱く（−0.7乗）", dict(skew=0.7)),
    ("好まれる割合を全部50%", dict(low=.5, high=.5)), ("好まれる割合を80〜95%", dict(low=.8, high=.95)),
    ("1人1用語 平均1回", dict(per=250)), ("1人1用語 平均10回", dict(per=2500)), ("用語の3割で書き手の癖", dict(habit=.3))]
SRC = "出典：作成者が置いた架空の文書200通り（乱数の種 3525）"


def pct(t, minus=0.0):
    """比と幅を%に直す"""
    return tuple(100 * (i - minus) for i in t)


def wcsv(path, rows):
    """辞書の並びを csv に書く。3つ並んだ値は _low・_high の列に分ける"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, tuple): d[k], d[k + "_low"], d[k + "_high"] = v
            else: d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in d.values()) + "\n")


def spread(rows, keys):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    return {k: [float(min(r[k][0] for r in rows)), float(max(r[k][0] for r in rows))] for k in keys}


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def lab(v, nd):
    """図の数字：計算の端数（小数10桁より下）を落としてから四捨五入する"""
    return round_half_up(round(float(v), 10), nd)


def err(t):
    """平均からの、幅の下と上の長さ"""
    return [[t[0] - t[1]], [t[2] - t[0]]]


def off(c, k):
    """k 番の言い方にそろえるとき、用語ごとに直す所の数"""
    return c.sum(-1) - np.take_along_axis(c, np.maximum(k, 0)[..., None], -1)[..., 0]


def three(u, form):
    """文書ごとの直す所：いちばん多い言い方・最初に出た言い方・みんなの好みの言い方にそろえる"""
    c = count_forms(u, form); k = first_form(u, form)
    return to_fix(c).sum(1), off(c, k).sum(1), off(c, np.zeros_like(k)).sum(1)


def compare(u, form):
    a, b, z = three(u, form)
    return {"fix_most": mean_band(a), "fix_first": mean_band(b), "fix_liked": mean_band(z),
            "first_more_pct": pct(ratio_band(b, a), 1), "liked_more_pct": pct(ratio_band(z, a), 1),
            "liked_minus_first_pt": pct(ratio_band(z - b.astype(float), a)), "docs_liked_worse": int((z > b).sum())}


def gather(seed, near=.8):
    """用語ごとに中心の章を1つ決め、出る回数の near の割合をその章に集める（合計の平均は変えない）"""
    home = np.random.default_rng([seed, 0]).integers(0, CHAPTERS, (DOCS, TERMS)); lam = PER_CHAPTER * CHAPTERS * term_weight()[None, :, None]
    part = np.where(np.arange(CHAPTERS) == home[..., None], near + (1 - near) / CHAPTERS, (1 - near) / CHAPTERS)
    return np.random.default_rng([seed, 1]).poisson(lam * part).astype(np.int32)


def follow(u, form):
    """直前の章に出た用語は、直前の章の言い方に合わせて書く"""
    form = form.copy()
    for c in range(1, u.shape[2]):
        form[:, :, c] = np.where(u[:, :, c - 1] > 0, form[:, :, c - 1], form[:, :, c])
    return form


def odd_first_writer(fav):
    """1人目だけ、半分の用語で、みんなの好みでない3つから同じ割合で選ぶ"""
    r = np.random.default_rng([3533, 5]); m = r.random((DOCS, TERMS)) < .5; fav = fav.copy()
    fav[..., 0] = np.where(m, r.integers(1, 4, m.shape), fav[..., 0]); return fav


def main():
    out = start(); f = make_field(); u = f["uses"]; form = written(f)
    main5 = compare(u, form); out["main"] = main5
    a, b, z = three(u, form); c = count_forms(u, form); g = wavering(c); gap = off(c, first_form(u, form)) - to_fix(c)
    q = 100 * (b / a - 1); out["wavering_pct"] = {"counted": mean_band(waver_pct(c)), "formula": formula_waver()}
    out["inside"] = {"wavering_terms_first_equals_most_pct": float(100 * ((gap == 0) & g).sum() / g.sum()),
                     "gap_from_top10_terms_pct": float(100 * gap[:, :10].sum() / gap.sum()),
                     "gap_from_top200_terms_pct": float(100 * gap[:, :200].sum() / gap.sum()),
                     "doc_more_pct_min_q10_q50_q90_max": [float(q_inv(q, i)) for i in (0, .1, .5, .9, 1)]}
    wcsv(DATA / "fix_by_document.csv", [{"document": i + 1, "most_common": int(a[i]), "first_form": int(b[i]), "liked_form": int(z[i])} for i in range(DOCS)])
    # 書き手の人数を変える
    people = [{"writers": w, **compare(u, written(f, w))} for w in range(2, 11)]
    out["writers"] = people; wcsv(RES / "writers.csv", people)
    # 文書の書かれ方を変える
    g2 = dict(f); g2["fav"] = odd_first_writer(f["fav"])
    cases = [{"case": n, **r} for n, r in (("用語が1つの章に8割集まる", compare(gather(3533), form)),
                                          ("1人目だけ半分の用語で好みが違う", compare(u, written(g2))),
                                          ("直前の章に合わせて書く", compare(u, follow(u, form))))]
    out["cases"] = cases; wcsv(RES / "cases.csv", cases)
    var = [{"variant": n, **compare(*(lambda h: (h["uses"], written(h)))(make_field(**kw)))} for n, kw in VARIANTS]
    out["variants"] = var; wcsv(RES / "variants.csv", var)
    rem = []
    for s in REMAKE:
        h = make_field(s); rem += [{"seed": s, "writers": w, **compare(h["uses"], written(h, w))} for w in (2, 5)]
    wcsv(RES / "remake.csv", rem); keys = ("first_more_pct", "liked_more_pct", "liked_minus_first_pt")
    out["remake_range"] = {str(w): spread([r for r in rem if r["writers"] == w], keys) for w in (2, 5)}
    finish(out, "a3533_main.json")

    # 図1：3つのそろえ方の直す所
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    for ax, r, t in ((axes[0], main5, "書き手5人（主な場）"), (axes[1], people[0], "書き手2人")):
        for i, (k, fc, ec, m) in enumerate((("fix_most", BLUE, BLUE, None), ("fix_first", ORANGE, ORANGE, "first_more_pct"), ("fix_liked", "white", ORANGE, "liked_more_pct"))):
            v = r[k]; ax.bar(i, v[0], color=fc, edgecolor=ec, lw=1.8, width=.6); ax.errorbar(i, v[0], yerr=err(v), color=INK, lw=1, capsize=3)
            ax.text(i, v[2] + 70, f"{lab(v[0], 1):,}か所" + (f"\n（+{lab(r[m][0], 1)}%）" if m else ""), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(3), ["いちばん多い\n言い方", "最初に出た\n言い方", "みんなの好みの\n言い方"], fontsize=9); ax.set_title(t)
    axes[0].set_ylabel("直す所の数（文書1つの平均）"); axes[0].set_ylim(0, 5900)
    h = [plt.Rectangle((0, 0), 1, 1, fc=x, ec=y, lw=1.8) for x, y in ((BLUE, BLUE), (ORANGE, ORANGE), ("white", ORANGE))]
    fig.legend(h, ["いちばん多い言い方にそろえる", "最初に出た言い方にそろえる", "みんなの好みの言い方にそろえる"], loc="lower center", bbox_to_anchor=(.5, -.1), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("最初に出た言い方とみんなの好み、どちらが少ないかは2人と5人で逆", y=1.01)
    save(fig, "a3533_three_targets.png", SRC + "。黒い細い線は95%の幅。（　）はいちばん多い言い方にそろえるときと比べた増え", y=-.12)

    # 図2：書き手の人数
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = [r["writers"] for r in people]
    for k, mfc, ls, lb in (("first_more_pct", ORANGE, "-", "最初に出た言い方にそろえる"), ("liked_more_pct", "white", "--", "みんなの好みの言い方にそろえる")):
        v = np.array([r[k] for r in people]); ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=1)
        ax.plot(x, v[:, 0], ls, color=ORANGE, marker="o", mfc=mfc, mew=1.8, ms=7, label=lb)
    ax.axhline(0, color=BLUE, lw=2, label="いちばん多い言い方にそろえる（もと＝0）")
    ax.set_ylim(-3, 60); ax.set_xticks(x); ax.set_xlabel("書き手の数（どれも同じ20章）"); ax.set_ylabel("直す所が何%多いか"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("書き手が増えると、2つのそろえ方の順番が入れかわる")
    save(fig, "a3533_by_writers.png", SRC + "。縦の細い線は95%の幅")

    # 図3：書かれ方・置き方を変える
    rows = [("主な場（5人）", main5, BLUE)] + [(f"作り直し{i + 1}", r, GRAY) for i, r in enumerate(r for r in rem if r["writers"] == 5)] + [(r["variant"], r, GRAY) for r in var] \
        + [("書き手2人", people[0], BROWN)] + [(r["case"], r, BROWN) for r in cases[::-1]]
    fig, ax = plt.subplots(figsize=(9, 6)); y = np.arange(len(rows))[::-1]
    for yi, (n, r, col) in zip(y, rows):
        v = r["first_more_pct"]; ax.barh(yi, v[0], color=ORANGE if col == BLUE else col, height=.62); ax.errorbar(v[0], yi, xerr=err(v), color=INK, lw=1, capsize=2.5)
        ax.text(v[2] + 4, yi, f"{lab(v[0], 1)}%", va="center", fontsize=8.5)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9); ax.set_xlim(0, 390); ax.set_xlabel("最初に出た言い方にそろえると、直す所が何%多いか")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=i) for i in (ORANGE, GRAY, BROWN)], ["主な場", "作り直し・置き方を変えた場", "差が小さい例・大きい例"], frameon=False, fontsize=9, loc="center right")
    ax.set_title("用語が1つの章に集まる文書では、差が何倍にもなる")
    save(fig, "a3533_by_setting.png", SRC + "。作り直しは種 352501〜352505、集まる文書と好みの違う1人目は種 3533。黒い線は95%の幅", y=0)


if __name__ == "__main__":
    main()
