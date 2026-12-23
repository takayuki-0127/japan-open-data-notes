"""3534 1人が同じ用語を平均3回使う書き手2人の文書で、ゆれた用語の割合を全部の用語で割るのと、2回以上出た用語だけで割るのとで
何ポイント違い、いちばん多い言い方でない所の割合では何ポイント違うのか？（用語のゆれ）

共通の場（場の種3525）の始めの8章を2人で書いた文書を使う。ゆれた用語の数・直す所の数は変えず、割る数だけを変える。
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


def divide(f, writers=2, chapters=8):
    """文書ごとに割ってから200通りで平均する。1回しか出ない用語は、延べ回数で割るときも除く"""
    u = f["uses"][:, :, :chapters]; form = f["fav"][:, :, chapter_writer(writers, chapters)]
    c = count_forms(u, form); n = c.sum(-1); g = wavering(c).sum(1); x = to_fix(c).sum(1)
    who = chapter_writer(writers, chapters)
    many = sum((u[:, :, who == j].sum(-1) > 0).astype(int) for j in range(writers)) >= 2      # 2人以上が使った用語
    al, used, two, both = (100 * g / d for d in (TERMS, (n >= 1).sum(1), (n >= 2).sum(1), many.sum(1)))
    fa, ft = 100 * x / n.sum(1), 100 * x / np.where(n >= 2, n, 0).sum(1)
    return {"waver_all": mean_band(al), "waver_used": mean_band(used), "waver_two_up": mean_band(two), "waver_two_people": mean_band(both),
            "waver_gap": mean_band(two - al), "fix_all": mean_band(fa), "fix_two_up": mean_band(ft), "fix_gap": mean_band(ft - fa),
            "terms_0": float((n == 0).sum(1).mean()), "terms_1": float((n == 1).sum(1).mean()), "terms_2up": float((n >= 2).sum(1).mean()),
            "terms_two_people": float(many.sum(1).mean()), "wavering_terms": float(g.mean()), "uses": float(n.sum(1).mean())}


def formula(writers, chapters):
    """ゆれた用語の割合の式の値：全部で割る・2回以上出た用語で割る（平均どうしの割り算）"""
    x = PER_CHAPTER * chapters * term_weight(); two = (1 - np.exp(-x) * (1 + x)).mean(); a = formula_waver(writers, chapters)
    return {"waver_all": a, "terms_2up": float(TERMS * two), "waver_two_up": float(a / two)}


def main():
    out = start(); f = make_field(); m = divide(f)
    q, w = (TOP_LOW + TOP_HIGH) / 2, (TOP_HIGH - TOP_LOW) ** 2 / 12      # 好まれる割合の平均と、散らばりの2乗
    apart = 100 * (1 - (q * q + w) - ((1 - q) ** 2 + w) * sum(r * r for r in REST))      # 2人の好みがちがう割合
    out["main"] = m; out["formula"] = {"2_writers_8_chapters": formula(2, 8), "2_writers_20_chapters": formula(2, 20), "two_people_differ": apart}
    length = [{"chapters": c, "uses_per_writer_term": .75 * c / 2, **divide(f, 2, c)} for c in range(2, 21, 2)]
    wcsv(DATA / "gap_by_length.csv", length); out["length_2_writers"] = length
    five = divide(f, 5, 20); out["five_writers_20_chapters"] = five; ten = divide(f, 10, 20); out["ten_writers_20_chapters"] = ten
    out["people_effect_pt"] = {k: five[k][0] - m[k][0] for k in ("waver_all", "waver_two_up")}
    var = [{"variant": n, **divide(make_field(**kw))} for n, kw in VARIANTS]; out["variants"] = var; wcsv(RES / "variants.csv", var)
    rem = [{"seed": s, **divide(make_field(s))} for s in REMAKE]; wcsv(RES / "remake.csv", rem)
    rem20 = [divide(make_field(s), 2, 20) for s in REMAKE]
    out["remake_range"] = spread(rem, ("waver_all", "waver_two_up", "waver_gap", "fix_all", "fix_two_up", "fix_gap")); out["remake_range_20_chapters"] = spread(rem20, ("waver_gap", "fix_gap"))
    finish(out, "a3534_main.json")

    # 図1：同じ文書を、割る数を変えて見る
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), gridspec_kw={"width_ratios": [4, 2.2]})
    for ax, ks, ls, t, yl in ((axes[0], ("waver_all", "waver_used", "waver_two_up", "waver_two_people"), ("全部の\n用語", "1回以上\n出た用語", "2回以上\n出た用語", "2人とも\n使った用語"), "ゆれた用語の割合", "割合（%、用語の数で割る）"),
                              (axes[1], ("fix_all", "fix_two_up"), ("全部の\n用語の回数", "2回以上出た\n用語の回数"), "いちばん多い言い方でない所の割合", "割合（%、延べ回数で割る）")):
        for i, k in enumerate(ks):
            v = m[k]; full = k.endswith("all"); sub = k in ("waver_used", "waver_two_people")
            ax.bar(i, v[0], width=.6, color=GREEN if full else "white", edgecolor=GREEN, lw=1.8, hatch="//" if sub else None); ax.errorbar(i, v[0], yerr=err(v), color=INK, lw=1, capsize=3)
            ax.text(i, v[2] + .7, f"{lab(v[0], 2):.2f}%", ha="center", fontsize=9.5)
        ax.set_xticks(range(len(ls)), ls, fontsize=9); ax.set_ylim(0, 50); ax.set_title(t, fontsize=12); ax.set_ylabel(yl)
    h = [plt.Rectangle((0, 0), 1, 1, fc=GREEN, ec=GREEN), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREEN, lw=1.8), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREEN, lw=1.8, hatch="//")]
    fig.legend(h, ["全部で割る", "2回以上出た用語だけで割る", "ほかの割り方"], loc="lower center", bbox_to_anchor=(.5, -.09), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("同じ文書でも、割る数でゆれた用語の割合だけが大きく動く（書き手2人・8章）", y=1.02); fig.tight_layout()
    save(fig, "a3534_same_documents.png", SRC + "。黒い細い線は95%の幅", y=-.11)

    # 図2：文書の長さ
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True); x = [r["chapters"] for r in length]
    for ax, a, b, g, t in ((axes[0], "waver_all", "waver_two_up", "waver_gap", "ゆれた用語の割合"), (axes[1], "fix_all", "fix_two_up", "fix_gap", "いちばん多い言い方でない所の割合")):
        ya, yb = [r[a][0] for r in length], [r[b][0] for r in length]
        ax.plot(x, yb, "--", color=GREEN, marker="o", mfc="white", mew=1.6, label="2回以上出た用語だけで割る"); ax.plot(x, ya, "-", color=GREEN, marker="o", label="全部で割る")
        for i in (3, 9):
            ax.text(x[i], max(ya[i], yb[i]) + 1.2, f"差{lab(length[i][g][0], 1 if g == 'waver_gap' else 2)}", ha="center", fontsize=9.5)
        ax.set_ylim(0, 45); ax.set_xticks(x); ax.set_xlabel("文書の章の数（書き手2人で半分ずつ）"); ax.set_title(t, fontsize=12)
    axes[0].set_ylabel("割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("文書が長くなると、割る数による差は縮む", y=1.0); fig.tight_layout()
    save(fig, "a3534_by_length.png", SRC + "。差の単位はポイント。8章は1人1用語 平均3回、20章は平均7.5回")

    # 図3：置き方を変える
    rows = [("主な場（2人・8章）", m)] + [(f"作り直し{i + 1}", r) for i, r in enumerate(rem)] + [(r["variant"], r) for r in var] + [("2人・20章", length[-1]), ("5人・20章", five)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), sharey=True); y = np.arange(len(rows))[::-1]
    for ax, k, t in ((axes[0], "waver_gap", "ゆれた用語の割合の差"), (axes[1], "fix_gap", "いちばん多い言い方でない所の割合の差")):
        for yi, (n, r) in zip(y, rows):
            v = r[k]; col = GREEN if n.startswith("主") else BROWN if n in ("2人・20章", "出やすさの偏りなし") else BLUE if n == "5人・20章" else GRAY
            ax.barh(yi, v[0], color=col, height=.62); ax.errorbar(v[0], yi, xerr=err(v), color=INK, lw=1, capsize=2); ax.text(v[2] + .4, yi, f"{lab(v[0], 2):.2f}", va="center", fontsize=8.5)
        ax.set_xlim(0, 28); ax.set_xlabel("2回以上で割った値−全部で割った値（ポイント）", fontsize=9.5); ax.set_title(t, fontsize=12)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=9)
    axes[1].legend([plt.Rectangle((0, 0), 1, 1, fc=i) for i in (GREEN, GRAY, BROWN, BLUE)], ["主な場（2人・8章）", "作り直し・置き方を変えた場", "差が縮む例", "5人・20章"], frameon=False, fontsize=9, loc="center right")
    fig.tight_layout(); save(fig, "a3534_by_setting.png", SRC + "。作り直しは種 352501〜352505。黒い線は95%の幅", y=0)


if __name__ == "__main__":
    main()
