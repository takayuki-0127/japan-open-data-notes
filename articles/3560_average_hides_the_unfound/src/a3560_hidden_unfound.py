"""3560 見つかる割合の平均が4割強でも、3割も見つからない中身は200種のうち何%あるのか？（自由な札）

共通の場（場の種3549）の、中身1つずつの見つかる割合の散らばりを見る。30%未満の中身を数える（ちょうど30%は入れない）。
"""
import json
from common import *

ART = 3560
REMAKE = [354901, 354902, 354903, 354904, 354905]      # 場を作り直す種
LINE = .3
SRC = "出典：作成者が置いた架空の資料の山200通り（乱数の種 3549）"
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
VARIANTS += [("言い方が全部3通り", dict(counts=(3,)))]


def follow(f, seed, rate=.7):
    """資料を順に付ける。同じ中身に前に付いた札でいちばん多い言い方（同じ数なら先にその数になったほう）を候補に見せ、1件ごとに rate の割合で選ぶ"""
    rng = np.random.default_rng([seed, 0]); pick = rng.random((PILES, DOCS)) < rate; p0 = np.arange(PILES)
    n = np.zeros((PILES, CONTENTS, FORMS), np.int32); best = np.full((PILES, CONTENTS), -1, np.int8); out = f["own"].copy()
    for i in range(DOCS):
        c = f["content"][:, i]; b = best[p0, c]; form = np.where(pick[:, i] & (b >= 0), b, f["own"][:, i]); out[:, i] = form
        h = f["has"][:, i]; p, c, form = p0[h], c[h], form[h]; n[p, c, form] += 1
        b = best[p, c]; best[p, c] = np.where((b < 0) | (n[p, c, form] > n[p, c, np.maximum(b, 0)]), form, b)
    return out


def rates(f, form):
    docs = count_docs(f["content"]); t = count_tags(f["content"], form, f["has"]); return docs, found_by_top(t, docs), found_by_liking(t, docs, f["like"])


def below(rate, x=LINE):
    """見つかる割合が x 未満の中身の割合（%、山ごと。資料のない中身は入れない）"""
    ok = ~np.isnan(rate); return 100 * (np.where(ok, rate, 9) < x).sum(1) / ok.sum(1)


def scene(f, seed, kw):
    _, a, b = rates(f, f["own"])
    return {"liking_mean": mean_band(pile_mean(b)), "liking_low": mean_band(below(b)), "top_mean": mean_band(pile_mean(a)), "top_low": mean_band(below(a))}


def main():
    out = start(); f = make_field(); m = scene(f, ART, {}); docs, a, b = rates(f, f["own"]); n = f["n"]
    _, ca, cb = rates(f, follow(f, ART)); R4 = {"liking": b, "top": a, "shown_liking": cb, "shown_top": ca}
    for k in ("shown_liking", "shown_top"): m[k + "_mean"] = mean_band(pile_mean(R4[k])); m[k + "_low"] = mean_band(below(R4[k]))
    out["main"] = m; out["formula_mean"] = float(np.mean([formula_liking(k) for k in FORM_COUNTS]))
    fm = (1 - MISS) * (f["like"] ** 2).sum(-1); out["formula_low"] = mean_band(below(np.where(n == 1, 1 - MISS, fm)))
    qs = (.1, .25, .5, .75, .9); out["quantiles_10_25_50_75_90"] = {k: [100 * float(q_inv(v[~np.isnan(v)], q)) for q in qs] for k, v in R4.items()}
    out["within_5_points_of_mean"] = {k: mean_band(100 * (np.abs(v - np.nanmean(v, 1, keepdims=True)) < .05).mean(1)) for k, v in R4.items()}
    out["by_forms"] = [{"forms": k, "contents_pct": float(100 * (n == k).mean()), "liking_mean": mean_band(pile_mean(b, n == k)), "liking_low": float(100 * (b[n == k] < LINE).mean()), "top_mean": mean_band(pile_mean(a, n == k)), "top_low": float(100 * (a[n == k] < LINE).mean()),
                        "share_of_low_pct": float(100 * (b[n == k] < LINE).sum() / (b < LINE).sum())} for k in FORM_COUNTS]; wcsv(RES / "by_forms.csv", out["by_forms"])
    lines = [{"line_pct": x, **{k: mean_band(below(v, x / 100)) for k, v in R4.items()}} for x in range(5, 101, 5)]; out["by_line"] = lines; wcsv(DATA / "by_line.csv", lines)
    out["weighted_by_docs"] = {"liking_mean": mean_band(100 * np.nansum(b * docs, 1) / DOCS), "docs_in_low": mean_band(100 * np.where(b < LINE, docs, 0).sum(1) / DOCS)}
    out["low_by_docs"] = {"15_or_less": float(100 * (b[docs <= 15] < LINE).mean()), "41_or_more": float(100 * (b[docs > 40] < LINE).mean())}
    edges = np.arange(0, 101, 5) / 100; hist = {}
    for k in ("liking", "top"): hist[k] = 100 * np.histogram(np.round(R4[k], 9), edges)[0] / R4[k].size
    wcsv(DATA / "histogram.csv", [{"from_pct": int(5 * i), "to_pct": int(5 * i + 5), "liking": float(hist["liking"][i]), "top": float(hist["top"][i])} for i in range(20)])
    one = [{"content": c + 1, "forms": int(n[0, c]), "docs": int(docs[0, c]), "liking": float(100 * b[0, c]), "top": float(100 * a[0, c])} for c in range(CONTENTS)]; wcsv(DATA / "pile1_contents.csv", one)
    out["pile1"] = {"liking_mean": float(pile_mean(b)[0]), "liking_low_contents": int((b[0] < LINE).sum()), "top_mean": float(pile_mean(a)[0]), "top_low_contents": int((a[0] < LINE).sum())}
    rem, var = runs(scene); out["remake_range"] = spread(rem, m); wcsv(RES / "remake.csv", rem); wcsv(RES / "variants.csv", var); finish(out, "a3560_main.json")

    # 図1：中身1つずつの見つかる割合の散らばり
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 6.6), sharex=True, sharey=True); x = np.arange(20) * 5 + 2.5
    for ax, k, c, t in ((axes[0], "liking", GREEN, "好みどおりの言葉で探す"), (axes[1], "top", BLUE, "いちばん多い札で探す")):
        ax.bar(x, hist[k], width=4.6, color=c, label="中身の割合"); ax.axvspan(0, 30, color=GRAY, alpha=.18, lw=0, zorder=0, label="30%未満"); mm, lo = m[k + "_mean"][0], m[k + "_low"][0]
        ax.axvline(mm, color=INK, lw=1.6, label="平均"); ax.text(mm + 1, 17.6, f"平均 {lab(mm)}%", fontsize=10, va="top"); ax.text(1, 17.6, f"30%未満の中身 {lab(lo)}%", fontsize=10, va="top")
        ax.set_title(t, fontsize=12, loc="left"); ax.set_ylabel("中身の割合（%）"); ax.set_ylim(0, 18.5); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[1].set_xlim(0, 100); axes[1].set_xticks(range(0, 101, 10)); axes[1].set_xlabel("その中身の資料が見つかる割合（%、5%ごと）"); fig.tight_layout()
    save(fig, "a3560_spread.png", SRC + "。200種×200通りの中身を合わせた割合。5人・付け忘れ20%")

    # 図2：1つ目の山の中身200種を1つずつ
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7), sharex=True, sharey=True)
    for ax, k, c, t in ((axes[0], "liking", GREEN, "好みどおりの言葉で探す"), (axes[1], "top", BLUE, "いちばん多い札で探す")):
        v = 100 * R4[k][0]; at = 0; ticks = []
        for g in FORM_COUNTS:
            i = np.flatnonzero(n[0] == g); s = np.sort(v[i]); X = at + np.arange(len(s)); ax.vlines(X, 0, s, color=LIGHT, lw=1.6); ax.plot(X, s, "o", color=LIGHT, mec=INK, mew=.5, ms=4.5); u = s.mean()
            ax.plot([X[0], X[-1]], [u, u], color=c, lw=2.4); ticks.append((X.mean(), f"言い方{g}通り（{len(s)}種）")); at = X[-1] + 6
        ax.axhline(30, color=GRAY, lw=1.2); ax.axhline(v.mean(), color=INK, lw=1.2, ls="--"); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("見つかる割合（%）"); ax.set_title(t, fontsize=12, loc="left")
        ax.set_xticks([i for i, _ in ticks], [i for _, i in ticks])
    L = plt.Line2D; fig.legend([L([], [], marker="o", color=LIGHT, mec=INK, mew=.5), L([], [], color=GREEN, lw=2.4), L([], [], color=BLUE, lw=2.4), L([], [], color=INK, ls="--"), L([], [], color=GRAY)], ["中身1つ", "その言い方の数での平均（上）", "同（下）", "200種の平均", "30%の線"], loc="lower center", bbox_to_anchor=(.5, -.045), ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3560_one_pile.png", SRC + "。1つ目の山の200種。言い方の数ごとに、低い順に並べた", y=-.05)

    # 図3：平均と、3割未満の中身の割合の組
    fig, ax = plt.subplots(figsize=(8.8, 6)); off = {"言い方が全部6通り": (8, -3), "好みに偏りなし": (8, 4), "言い方が全部3通り": (-8, -14, "center"), "好みの偏りを全部2": (-8, -4, "right"), "付け忘れ40%": (0, -17, "center"), "付け忘れ0%": (8, -3), "好みの偏りを全部1": (8, 6)}
    for r in var:
        X, Y = r["liking_mean"][0], r["liking_low"][0]; br = r["variant"] == "言い方が全部3通り"; ax.plot(X, Y, "s", color=BROWN if br else GRAY, ms=7)
        if r["variant"] in off: o = off[r["variant"]]; ax.annotate(r["variant"], (X, Y), o[:2], textcoords="offset points", fontsize=9, ha=o[2] if len(o) > 2 else "left")
    ax.plot([r["liking_mean"][0] for r in rem], [r["liking_low"][0] for r in rem], "o", color=GRAY, ms=4)
    for k, c, mf in (("liking", GREEN, GREEN), ("shown_liking", GREEN, "white"), ("top", BLUE, BLUE), ("shown_top", ORANGE, ORANGE)):
        X, Y = m[k + "_mean"][0], m[k + "_low"][0]; ax.plot(X, Y, "o", color=c, mfc=mf, mew=2, ms=10)
    ax.set_xlim(0, 85); ax.set_ylim(-2, 100); ax.set_xlabel("見つかる割合の平均（%）"); ax.set_ylabel("30%も見つからない中身の割合（%）"); ax.set_title("平均が低いほど3割未満が多い、とは限らない")
    H = lambda c, mk, mf=None: L([], [], ls="", marker=mk, color=c, mfc=mf or c, mew=1.5)
    ax.legend([H(GREEN, "o"), H(GREEN, "o", "white"), H(BLUE, "o"), H(ORANGE, "o"), H(GRAY, "s"), H(BROWN, "s"), L([], [], ls="", marker="o", color=GRAY, ms=4)], ["主な場：好みどおりの言葉", "候補を見せる：好みどおりの言葉", "主な場：いちばん多い札", "候補を見せる：いちばん多い札", "置き方を変えた場（好みどおり）", "逆の例：平均は低いが3割未満は少なめ", "作り直し5通り（好みどおり）"], frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "a3560_mean_and_low.png", SRC + "。候補を見せる場は、前に付いた札でいちばん多い言い方を見せて7割が選ぶ（種 3560）。\n名前のない灰色の四角5つは、主な場とほぼ同じ所にある")


if __name__ == "__main__":
    main()
