"""3553 資料が1,000件から5,000件へ5倍になると、札の種類は何倍になるのか（自由な札）

共通の場（場の種3549）の札の1割を、その中身の、めったに使われない言い方1,000通りのどれかに変える（種3553）。
同じ山の始めの1,000件と5,000件全部で、1枚でも付いた札の言葉を数える。
"""
import csv, json, time
from common import *

SCENE = 3553
REMAKE = [354901, 354902, 354903, 354904, 354905]    # 場を作り直す5通りの種（場面の乱数は、これに100を足した種）
VARIANTS = [("好みに偏りなし", dict(low=0, high=0)), ("好みの偏りを全部1", dict(low=1, high=1)), ("好みの偏りを全部2", dict(low=2, high=2)),
            ("1人で付ける", dict(taggers=1)), ("20人で付ける", dict(taggers=20)), ("人の癖なし", dict(habit=0)),
            ("中身の多さに偏りなし", dict(skew=0)), ("中身の多さの偏り1", dict(skew=1.0)),
            ("付け忘れ0%", dict(miss=0)), ("付け忘れ40%", dict(miss=.4)), ("全部の中身が6通り", dict(counts=(6,)))]
SRC = "出典：作成者が置いた架空の資料と札（乱数の種 3549・3553）"


def band(v):
    return list(mean_band(v))


def spread(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k][0] for r in rows), max(r[k][0] for r in rows)] for k in rows[0]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def flat(name, d):
    """三つ組（値・幅の下・幅の上）を csv の1行にする"""
    r = {"name": name}
    for k, v in d.items():
        r[k], r[k + "_low"], r[k + "_high"] = (float(i) for i in v)
    return r


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def t(x, nd=1):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def dots(ax, names, vals, colors, nd=1, unit=""):
    """置き方ごとの点と幅の線"""
    y = np.arange(len(names))[::-1]; hi = max(v[2] for v in vals)
    for i, v, c in zip(y, vals, colors):
        ax.plot(v[1:], [i, i], color=INK, lw=1.2); ax.plot(v[0], i, "o", color=c, ms=8); ax.text(v[2] + hi * .025, i, t(v[0], nd) + unit, va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9.5); ax.set_xlim(0, hi * 1.2); ax.grid(axis="x", color="#e8e8e4", lw=.8); ax.set_axisbelow(True)


def follow(f, seed, rate=.7):
    """候補を見せる付け方：資料を順に付け、同じ中身に前に付いた札でいちばん多い言い方を、rate の割合で選ぶ"""
    rng = np.random.default_rng([seed, 0]); pick = rng.random((PILES, DOCS)) < rate; P = np.arange(PILES)
    n = np.zeros((PILES, CONTENTS, FORMS), np.int32); best = np.full((PILES, CONTENTS), -1, np.int8); out = f["own"].copy()
    for i in range(DOCS):
        c = f["content"][:, i]; b = best[P, c]; form = np.where(pick[:, i] & (b >= 0), b, f["own"][:, i]); out[:, i] = form
        h = f["has"][:, i]; p, c, form = P[h], c[h], form[h]; n[p, c, form] += 1
        b = best[p, c]; best[p, c] = np.where((b < 0) | (n[p, c, form] > n[p, c, np.maximum(b, 0)]), form, b)
    return out


RARE = 1000                                            # 中身ごとの、めったに使われない言い方の数（出やすさは順位の−1乗）
SIZES = [500, 1000, 2000, 3000, 4000, 5000]


def rare_words(form, content, seed, share=.1):
    """share の割合の札を、めったに使われない言い方に変えた、札の言葉の番号"""
    rng = np.random.default_rng([seed, 0]); w = np.cumsum(1 / np.arange(1, RARE + 1)); w /= w[-1]
    x = rng.random(content.shape) < share; k = np.minimum(np.searchsorted(w, rng.random(content.shape)), RARE - 1)
    return content.astype(np.int64) * (FORMS + RARE) + np.where(x, FORMS + k, form)


def kinds(word, has, sizes=(1000, 5000)):
    """始めの何件までに出た札の種類［全部・ふつう・めったに使われない］［何件まで×山］"""
    out = np.zeros((3, len(sizes), PILES))
    for p in range(PILES):
        at = np.flatnonzero(has[p]); w, first = np.unique(word[p, at], return_index=True); first = at[first]; r = w % (FORMS + RARE) >= FORMS
        for i, n in enumerate(sizes):
            a = first < n; out[:, i, p] = a.sum(), (a & ~r).sum(), (a & r).sum()
    return out


def summary(k, i=0, j=-1):
    """札の種類（始めの1,000件・5,000件）と何倍か"""
    d = {}
    for name, v in zip(("all", "common", "rare"), k):
        d[name + "_1000"], d[name + "_5000"] = band(v[i]), band(v[j])
        if v[i].any(): d[name + "_times"] = list(ratio_band(v[j], v[i]))
    return d


def expected(f, sizes, share=.1):
    """置いた割合からの見込み：言葉ごとに1−（1−出る割合）^件数 を足す。人の好きな言い方は、その山で引いたものを使う"""
    c = content_weight(); fav = f["fav"][:, :, :TAGGERS]
    use = HABIT * np.stack([(fav == k).mean(-1) for k in range(FORMS)], -1) + (1 - HABIT) * f["like"]
    common = c[None, :, None] * use * (1 - share) * (1 - MISS); w = 1 / np.arange(1, RARE + 1); rare = c[:, None] * (w / w.sum()) * share * (1 - MISS)
    a = [float((1 - (1 - common) ** n).sum((1, 2)).mean()) for n in sizes]; b = [float((1 - (1 - rare) ** n).sum()) for n in sizes]
    return {"common": a, "rare": b, "all": [x + y for x, y in zip(a, b)]}


def found(f, word, n):
    """始めの n 件で、いちばん多い札・好みどおりの言葉で探して見つかる割合（ふつうの言い方で探す）"""
    k = word[:, :n] % (FORMS + RARE); docs = count_docs(f["content"][:, :n]); tags = count_tags(f["content"][:, :n], np.minimum(k, FORMS - 1), f["has"][:, :n] & (k < FORMS))
    return {"top": band(pile_mean(found_by_top(tags, docs))), "liking": band(pile_mean(found_by_liking(tags, docs, f["like"])))}


def main():
    t0 = time.time(); out = {"field_check": check()}; f = make_field(); has = f["has"]
    word = rare_words(f["own"], f["content"], SCENE); K = kinds(word, has, SIZES); m = summary(K, 1, 5); out["main"] = m
    out["tagged"] = {str(n): float(has[:, :n].sum(1).mean()) for n in (1000, 5000)}
    out["piles_times_min_max"] = [float((K[0, 5] / K[0, 1]).min()), float((K[0, 5] / K[0, 1]).max())]
    out["common_words_ready"] = float(f["n"].sum(1).mean())
    out["common_seen_pct"] = [100 * m["common_1000"][0] / out["common_words_ready"], 100 * m["common_5000"][0] / out["common_words_ready"]]
    e = expected(f, SIZES); out["expected"] = {**e, "times": {k: e[k][5] / e[k][1] for k in ("all", "common", "rare")}}
    # 1つ目の山を1件ずつ見る素朴な作り
    seen, at = set(), {}
    for i in range(DOCS):
        if has[0, i]: seen.add(int(word[0, i]))
        if i + 1 in SIZES: at[i + 1] = len(seen)
    out["naive_pile1"] = {"naive": [at[n] for n in SIZES], "got": [int(x) for x in K[0, :, 0]]}

    out["by_share"] = {str(s): summary(kinds(rare_words(f["own"], f["content"], SCENE, s), has)) for s in (0, .01, .05, .1, .2, .3)}
    cw = rare_words(follow(f, SCENE), f["content"], SCENE); C = kinds(cw, has, SIZES)
    first = f["content"].astype(np.int64) * (FORMS + RARE) + follow(f, SCENE, 1.0)
    rw = np.where(np.random.default_rng([SCENE, 1]).random(word.shape) < .7, first, word); R = kinds(rw, has, SIZES)
    out["show"] = {"候補を見せる": summary(C, 1, 5), "候補が、めったに使われない言い方の代わりにもなる": summary(R, 1, 5)}
    out["show_diff_5000"] = band(C[0, 5] - K[0, 5])
    out["found"] = {name: {str(n): found(f, w, n) for n in (1000, 5000)} for name, w in (("候補なし", word), ("候補を見せる", cw))}
    rows = [summary(kinds(rare_words(g["own"], g["content"], s + 100), g["has"])) for s in REMAKE for g in [make_field(s)]]
    out["remake"] = spread(rows); out["variants"] = {}
    for n, kw in VARIANTS:
        g = make_field(**kw); out["variants"][n] = summary(kinds(rare_words(g["own"], g["content"], SCENE), g["has"]))
    with open(RES / "a3553_main.json", "w", encoding="utf-8") as h: json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", [flat("主な置き方", m)] + [flat(k, v) for k, v in out["show"].items()] + [flat(f"作り直し{i + 1}", r) for i, r in enumerate(rows)] + [flat(k, v) for k, v in out["variants"].items()])
    write_csv(DATA / "by_docs.csv", [{"docs": n, **{f"{a}_{b}": float(q[j, i].mean()) for a, q in (("base", K), ("show", C)) for j, b in enumerate(("all", "common", "rare"))},
                                      **{f"expected_{b}": e[b][i] for b in ("all", "common", "rare")}} for i, n in enumerate(SIZES)])
    write_csv(DATA / "by_share.csv", [{"rare_share_pct": 100 * float(k), "kinds_1000": v["all_1000"][0], "kinds_5000": v["all_5000"][0], "times": v["all_times"][0], "times_low": v["all_times"][1], "times_high": v["all_times"][2]} for k, v in out["by_share"].items()])

    # 図1：件数と札の種類
    fig, ax = plt.subplots(figsize=(8.2, 5)); x = SIZES
    for v, ls, c, lab in ((K[0], "-", BLUE, "全部の種類"), (K[1], ":", BLUE, "ふつうの言い方"), (K[2], "--", BLUE, "めったに使われない言い方"), (C[0], "-", ORANGE, "全部の種類（候補を見せる）")):
        y = v.mean(1); ax.plot(x, y, color=c, ls=ls, marker="o", ms=5, lw=2, label=lab)
        ax.text(x[5] + 70, y[5] - 10, t(y[5]), fontsize=9, color=c)
        if c == BLUE: ax.text(x[1] + (-60 if ls == "-" else 60), y[1] + (14 if ls == "-" else -32), t(y[1]), fontsize=9, color=c, ha="right" if ls == "-" else "left")
    ax.plot([1000, 1750], [K[0, 1].mean(), 1.75 * K[0, 1].mean()], color=INK, ls=(0, (1, 2)), lw=1.4, label="資料と同じ倍で増えるなら（1,000件から）")
    ax.set_xlim(0, 5650); ax.set_ylim(0, 1000); ax.set_xlabel("始めから数えた資料の件数"); ax.set_ylabel("1枚でも付いた札の種類"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("増え続けるのは、めったに使われない言い方", fontsize=12.5); fig.tight_layout(); save(fig, "a3553_by_docs.png", SRC + "。札の1割がめったに使われない言い方。山200通りの平均")

    # 図2：何倍か
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]; s = out["show"]; vals = [m["all_times"], m["common_times"], m["rare_times"], *[v["all_times"] for v in s.values()]]
    b = ax.bar(range(5), [v[0] for v in vals], .62, color=[BLUE, "white", "white", ORANGE, "white"], edgecolor=[BLUE, BLUE, BLUE, ORANGE, ORANGE], lw=1.4)
    b[1].set_hatch(".."); b[2].set_hatch("//"); b[4].set_hatch("//")
    for i, v in enumerate(vals): ax.plot([i, i], v[1:], color=INK, lw=1.3); ax.text(i, v[2] + (.08 if v[0] < 4 else .22), t(v[0], 2) + "倍", ha="center", fontsize=9.5)
    ax.axhline(5, color=INK, ls=":", lw=1.2, label="資料と同じ5倍"); ax.set_ylim(0, 6); ax.set_ylabel("5,000件÷1,000件の種類（倍）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_xticks(range(5)); ax.set_xticklabels(["全部", "ふつうの\n言い方", "めったに\n使われない\n言い方", "候補を\n見せる\n（全部）", "候補が珍しい\n言い方の代わり\nにもなる（全部）"], fontsize=9); ax.set_title("何の種類を数えるか", fontsize=11.5)
    ax = axes[1]; q = [100 * float(k) for k in out["by_share"]]; v = [r["all_times"][0] for r in out["by_share"].values()]; ax.plot(q, v, color=GRAY, marker="o", lw=2, label="割合だけを変えた"); ax.plot(10, m["all_times"][0], "o", color=BLUE, ms=9, label="主な置き方（10%）", zorder=5)
    for i, j in zip(q, v): ax.text(i + (.6 if i == 1 else 0), j + (.17 if i != 1 else -.27), t(j, 2), ha="left" if i == 1 else "center", fontsize=9)
    ax.axhline(5, color=INK, ls=":", lw=1.2); ax.set_ylim(0, 6); ax.set_xlim(-1.5, 32); ax.set_xlabel("めったに使われない言い方の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("珍しい言い方がまざる割合（全部の種類）", fontsize=11.5)
    fig.tight_layout(); save(fig, "a3553_times.png", SRC + "。細い線は95%の幅")

    # 図3：置き方
    fig, ax = plt.subplots(figsize=(7.8, 5)); names = ["主な置き方"] + list(out["variants"]); vals = [m["all_times"]] + [v["all_times"] for v in out["variants"].values()]
    dots(ax, names, vals, [BLUE] + [GRAY] * 11, 2, "倍"); ax.set_xlabel("札の種類が何倍になるか（資料は5倍。全部の種類）"); ax.set_title("置き方を1つ変えても、5倍には届かない", fontsize=12.5)
    fig.tight_layout(); save(fig, "a3553_by_setting.png", SRC + "。細い線は95%の幅")
    print("done", round(time.time() - t0, 1), out["naive_pile1"])


if __name__ == "__main__":
    main()
