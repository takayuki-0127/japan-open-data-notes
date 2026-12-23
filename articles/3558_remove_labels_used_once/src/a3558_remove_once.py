"""3558 1回しか使われていない札を消すと、札が1枚も残らない資料は、1件に札が1枚のときと2枚のときで何%ずつで、
そのうち消したせいでなくなった資料は何%ずつなのか？（自由な札）

共通の場（場の種3549）の札の1割を、めったに使われない言い方に変える。山の札を全部数え、1回だけの札を1度に消す。
"""
import json
from common import *

ART = 3558
REMAKE = [354901, 354902, 354903, 354904, 354905]      # 場を作り直す種
RARE, SHARE = 1000, .1                                 # めったに使われない言い方の数（中身ごと）と、それに変える札の割合
SRC = "出典：作成者が置いた架空の資料の山200通り（乱数の種 3549、めったに使われない言い方と2枚目は 3558）"
VARIANTS = [                                           # 置き方を1つだけ変えた場
    ("好みに偏りなし", dict(low=0, high=0)), ("好みの偏りを全部1", dict(low=1, high=1)), ("好みの偏りを全部2", dict(low=2, high=2)),
    ("1人で付ける", dict(taggers=1)), ("20人で付ける", dict(taggers=20)), ("人の癖なし", dict(habit=0)),
    ("中身の多さに偏りなし", dict(skew=0)), ("中身の多さの偏り1", dict(skew=1.0)),
    ("付け忘れ0%", dict(miss=0)), ("付け忘れ40%", dict(miss=.4)), ("言い方が全部6通り", dict(counts=(6,)))]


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


def spread(rows, main):
    """作り直し5通りの、いちばん小さい値と大きい値。主の値がその中にあるか"""
    out = {}
    for k in rows[0]:
        if k in main and isinstance(rows[0][k], tuple):
            v = [r[k][0] for r in rows]; out[k] = {"min": min(v), "max": max(v), "main": main[k][0], "main_inside": bool(min(v) <= main[k][0] <= max(v))}
    return out


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def lab(v, nd=1):
    """図の数字：計算の端数（小数10桁より下）を落としてから四捨五入する"""
    return f"{round_half_up(round(float(v), 10), nd):.{nd}f}"


def err(t):
    """平均からの、幅の下と上の長さ"""
    return [[t[0] - t[1]], [t[2] - t[0]]]


def runs(fn):
    """作り直し5通りと、置き方を変えた11通り"""
    rem = [{"seed": s, **fn(make_field(s), s + 100, {})} for s in REMAKE]
    var = [{"variant": n, **fn(make_field(**kw), ART, kw)} for n, kw in VARIANTS]
    return rem, var


def setting_rows(m, rem, var):
    return [("主な場", m)] + [(f"作り直し{i + 1}", r) for i, r in enumerate(rem)] + [(r["variant"], r) for r in var]


def second_content(f, rng, skew):
    """2枚目の札を付ける脇の中身（主な中身とは別。中身の多さどおり）"""
    x = pick_content(rng, (PILES, DOCS), skew); bad = x == f["content"]
    while bad.any(): x[bad] = pick_content(rng, int(bad.sum()), skew); bad = x == f["content"]
    return x


def rare_words(content, form, seed, share):
    """share の割合の札を、その中身の、めったに使われない言い方（出やすさは順位の−1乗）のどれかに変えた、札の言葉の番号"""
    rng = np.random.default_rng([seed, 0]); w = np.cumsum(1 / np.arange(1, RARE + 1)); w /= w[-1]
    x = rng.random(content.shape) < share; k = np.minimum(np.searchsorted(w, rng.random(content.shape)), RARE - 1)
    return content.astype(np.int64) * (FORMS + RARE) + np.where(x, FORMS + k, form)


def lost(words, has, limit=1):
    """使われた回数が limit 回以下の札を1度に消す。山ごとの、札のない資料・もともとない資料・消したせいの資料（%）、
    消えた札の種類の数・種類の割合（%）、消えた札の枚数の割合（%）、消えた枚数のうちめったに使われない言い方の割合（%）"""
    r = []
    for p in range(PILES):
        n = np.bincount(np.concatenate([w[p][h[p]] for w, h in zip(words, has)]), minlength=CONTENTS * (FORMS + RARE))
        keep = np.any([h[p] & (n[w[p]] > limit) for w, h in zip(words, has)], 0); had = np.any([h[p] for h in has], 0)
        gone = (n > 0) & (n <= limit); rare = np.arange(len(n)) % (FORMS + RARE) >= FORMS
        r.append((100 * (~keep).mean(), 100 * (~had).mean(), 100 * (had & ~keep).mean(), gone.sum(), 100 * gone.sum() / (n > 0).sum(), 100 * n[gone].sum() / n.sum(), 100 * n[gone & rare].sum() / max(n[gone].sum(), 1)))
    return np.array(r, float).T


NAMES = ("none", "never", "deleted", "kinds", "kinds_pct", "tags_pct", "rare_in_deleted")


def bands(prefix, r): return {f"{prefix}_{n}": mean_band(v) for n, v in zip(NAMES, r)}


def scene(f, seed, kw, full=False):
    rng = np.random.default_rng([seed, 0]); miss = kw.get("miss", MISS); habit = kw.get("habit", HABIT); c1 = f["content"]
    c2 = second_content(f, rng, kw.get("skew", SKEW)); f2 = choose(f, c2, f["who"], rng, habit); h1 = f["has"]; h2 = rng.random((PILES, DOCS)) >= miss
    w1 = rare_words(c1, f["own"], seed, SHARE); w2 = rare_words(c2, f2, seed + 50000, SHARE)
    one, two = lost([w1], [h1]), lost([w1, w2], [h1, h2]); d = {**bands("one", one), **bands("two", two)}
    if not full: return d
    d["kinds_pct_two_minus_one"] = mean_band(two[4] - one[4]); extra = {}
    extra["by_share"] = [{"rare_pct": 100 * s, "one_none": mean_band(a[0]), "one_deleted": mean_band(a[2]), "two_none": mean_band(b[0]), "two_deleted": mean_band(b[2])} for s, a, b in
                         ((s, lost([rare_words(c1, f["own"], seed, s)], [h1]), lost([rare_words(c1, f["own"], seed, s), rare_words(c2, f2, seed + 50000, s)], [h1, h2])) for s in (0, .05, .1, .2, .3))]
    extra["by_limit"] = [{"limit": l, "one_none": mean_band(a[0]), "one_deleted": mean_band(a[2]), "two_none": mean_band(b[0]), "two_deleted": mean_band(b[2])} for l, a, b in ((l, lost([w1], [h1], l), lost([w1, w2], [h1, h2], l)) for l in (1, 2, 5, 10))]
    extra["by_docs"] = [{"docs": k, "one_none": mean_band(a[0]), "one_deleted": mean_band(a[2]), "two_none": mean_band(b[0]), "two_deleted": mean_band(b[2])} for k, a, b in
                        ((k, lost([w1[:, :k]], [h1[:, :k]]), lost([w1[:, :k], w2[:, :k]], [h1[:, :k], h2[:, :k]])) for k in (1000, 2000, 3000, 5000))]
    same = rare_words(c1, choose(f, c1, f["who"], rng), seed + 60000, SHARE)
    d.update(bands("two_same_content", lost([w1, same], [h1, h2]))); d.update(bands("two_forget_together", lost([w1, w2], [h1, h1])))
    return d, extra


def main():
    out = start(); m, extra = scene(make_field(), ART, {}, True); out["main"] = m; out["formula_never"] = {"one": 100 * MISS, "two": 100 * MISS ** 2}; out.update(extra)
    rem, var = runs(scene); out["remake_range"] = spread(rem, m); wcsv(RES / "remake.csv", rem); wcsv(RES / "variants.csv", var)
    for k in extra: wcsv(DATA / f"{k}.csv", extra[k])
    finish(out, "a3558_main.json"); R = lambda c, **k: plt.Rectangle((0, 0), 1, 1, fc=c, **k)

    # 図1：札のない資料を、もともとない分と、消した分に分ける
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for i, k in enumerate(("one", "two", "two_same_content", "two_forget_together")):
        a, b, s = m[k + "_never"], m[k + "_deleted"], m[k + "_none"]
        ax.bar(i, a[0], width=.58, fc="white", ec=INK, lw=1.2); ax.bar(i, b[0], bottom=a[0], width=.58, color=ORANGE, ec=INK, lw=1.2); ax.errorbar(i, s[0], yerr=err(s), color=INK, lw=1, capsize=3)
        ax.text(i, s[2] + .5, f"合計 {lab(s[0])}%", ha="center", fontsize=10.5); ax.text(i, a[0] / 2, f"{lab(a[0])}%", ha="center", va="center", fontsize=9.5)
        ax.text(i + .32, a[0] + b[0] / 2, f"{lab(b[0])}%", va="center", fontsize=9.5, color=ORANGE)
    ax.set_xticks(range(4), ["1枚", "2枚\n（2枚目は脇の中身）", "2枚\n（2枚とも主な中身）", "2枚（忘れるときは\n2枚とも忘れる）"], fontsize=9.5); ax.set_xlim(-.5, 3.7); ax.set_ylim(0, 35); ax.set_ylabel("札が1枚もない資料（%、5,000件で割る）")
    ax.legend([R(ORANGE, ec=INK), R("white", ec=INK)], ["1回だけの札を消したせいでなくなった", "もともと札が付かなかった"], frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("札のない資料のうち、消したせいの分は一部だけ"); save(fig, "a3558_no_label.png", SRC + "。5人・付け忘れ20%。黒い細い線は95%の幅")

    # 図2：めったに使われない言い方の割合・消す線・資料の数を変える
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), sharey=True)
    for ax, key, x, tt, xl in ((axes[0], "by_share", "rare_pct", "めったに使われない言い方の割合", "札のうちの割合（%）"), (axes[1], "by_limit", "limit", "消す線", "この回数以下の札を消す（回）"), (axes[2], "by_docs", "docs", "山の資料の数", "資料（件）")):
        X = np.arange(len(extra[key]))
        for k, ls, mf, up in (("one", "-", ORANGE, 1), ("two", "--", "white", -1)):
            v = [r[k + "_deleted"][0] for r in extra[key]]; ax.plot(X, v, ls, marker="o", mfc=mf, color=ORANGE, mew=1.5)
            for a, b in zip(X, v): ax.text(a, b + 2.1 * up, lab(b), ha="center", va="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=.6))
        ax.set_xticks(X, [f"{r[x]:,.0f}" for r in extra[key]]); ax.set_xlim(-.4, X[-1] + .4); ax.set_ylim(-4, 44); ax.set_title(tt, fontsize=11.5); ax.set_xlabel(xl); ax.axhline(0, color=GRAY, lw=.8, zorder=0)
    axes[0].set_ylabel("消したせいで札がなくなった資料（%）")
    fig.legend([plt.Line2D([], [], color=ORANGE, marker="o"), plt.Line2D([], [], color=ORANGE, marker="o", ls="--", mfc="white")], ["1件に1枚", "1件に2枚（2枚目は脇の中身）"], loc="lower center", bbox_to_anchor=(.5, -.06), ncol=2, frameon=False, fontsize=9.5)
    fig.tight_layout(); save(fig, "a3558_what_moves_it.png", SRC + "。主な場は、割合10%・1回以下・5,000件。横軸の間隔は等しくしてある", y=-.06)

    # 図3：作り直しと、置き方を変えた場
    rows = setting_rows(m, rem, var); fig, axes = plt.subplots(1, 2, figsize=(10.5, 6), sharey=True); y = np.arange(len(rows))[::-1]
    for ax, k, t in ((axes[0], "one", "1件に1枚"), (axes[1], "two", "1件に2枚")):
        for yi, (n, r) in zip(y, rows):
            a, b, s = r[k + "_never"], r[k + "_deleted"], r[k + "_none"]; top = n == "主な場"
            ax.barh(yi, a[0], height=.66, fc="white", ec=INK, lw=.9); ax.barh(yi, b[0], left=a[0], height=.66, color=ORANGE if top else GRAY, ec=INK, lw=.9); ax.text(s[0] + .7, yi, f"{lab(b[0])}（合計{lab(s[0])}）", va="center", fontsize=8.5)
        ax.set_xlim(0, 63); ax.set_xlabel("札が1枚もない資料（%）"); ax.set_title(t, fontsize=12)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=9)
    fig.legend([R(ORANGE, ec=INK), R(GRAY, ec=INK), R("white", ec=INK)], ["消したせい（主な場）", "消したせい（作り直し・置き方を変えた場）", "もともと札が付かなかった"], loc="lower center", bbox_to_anchor=(.5, -.045), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3558_by_setting.png", SRC + "。棒の横の数字は消したせいの分と合計。作り直しは種 354901〜354905", y=-.05)


if __name__ == "__main__":
    main()
