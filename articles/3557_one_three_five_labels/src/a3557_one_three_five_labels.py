"""3557 1件に付ける札を1枚から3枚・5枚に増やすと、中身のどれかで見つかる割合は何倍になり、主な中身でない資料は何%まざり、
3枚とも主な中身の別の言い方に使うと、主な中身で見つかる割合は何ポイント違うのか？（自由な札）

共通の場（場の種3549）の資料に、脇の中身を4つずつ足す。同じ人が、主な中身から順に1枚ずつ札を付ける。
"""
import json
from common import *

ART = 3557
REMAKE = [354901, 354902, 354903, 354904, 354905]      # 場を作り直す種
SRC = "出典：作成者が置いた架空の資料の山200通り（乱数の種 3549、脇の中身と札は 3557）"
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

P = np.arange(PILES)[:, None]


def five_contents(f, rng, skew):
    """1件に重ならない中身を5つ：1つ目は主な中身、残りの4つは中身の多さどおりに引く"""
    c = [f["content"]]
    for _ in range(4):
        x = pick_content(rng, (PILES, DOCS), skew)
        while True:
            bad = np.any([x == y for y in c], 0)
            if not bad.any(): break
            x[bad] = pick_content(rng, int(bad.sum()), skew)
        c.append(x)
    return np.stack(c, -1)


def count_where(content, mask):
    """mask の資料だけを、中身ごとに数える［山×中身］"""
    return np.bincount((P * CONTENTS + content)[mask], minlength=PILES * CONTENTS).reshape(PILES, CONTENTS)


def tags_of(content, used):
    """used［山×資料×言い方］から、中身ごと・言い方ごとの資料の数"""
    return np.stack([count_where(content, used[..., m]) for m in range(FORMS)], -1)


def scene(f, seed, kw, full=False):
    rng = np.random.default_rng([seed, 0]); miss = kw.get("miss", MISS); habit = kw.get("habit", HABIT); d = {}
    C = five_contents(f, rng, kw.get("skew", SKEW))
    F = np.stack([f["own"]] + [choose(f, C[..., j], f["who"], rng, habit) for j in range(1, 5)], -1)
    H = np.stack([f["has"]] + [rng.random((PILES, DOCS)) >= miss for _ in range(4)], -1)
    again = np.stack([f["own"]] + [choose(f, f["content"], f["who"], rng, habit) for _ in range(4)], -1)   # 主な中身だけに、選び直して付ける札
    docs = count_docs(f["content"]); every = sum(count_docs(C[..., j]) for j in range(5)); like = f["like"]
    main_tags = count_tags(C[..., 0], F[..., 0], H[..., 0]); q1 = main_tags.argmax(-1)
    liked = np.stack([like[P, C[..., j], F[..., j]] * H[..., j] for j in range(5)], -1)    # その札が、好みどおりの言葉で探して当たる割合
    anyk, mainr = {}, {}
    for k in (1, 3, 5):
        t = sum(count_tags(C[..., j], F[..., j], H[..., j]) for j in range(k)); q = t.argmax(-1)
        hit = np.stack([H[..., j] & (F[..., j] == q[P, C[..., j]]) for j in range(k)], -1)
        anyk[k] = 100 * hit.any(-1).mean(1); n = sum(count_where(C[..., j], hit[..., j]) for j in range(k)); g = count_where(C[..., 0], hit[..., 0])
        mainr[k] = pile_mean(np.where(docs > 0, g / np.maximum(docs, 1), np.nan)) if full else pile_mean(g / np.maximum(docs, 1))
        d[f"any{k}"] = mean_band(anyk[k]); d[f"other{k}"] = mean_band(pile_mean(np.where(n > 0, 1 - g / np.maximum(n, 1), np.nan))); d[f"main{k}"] = mean_band(mainr[k])
        al = 100 * (1 - (1 - liked[..., :k]).prod(-1)).mean(1); anyk[f"l{k}"] = al; d[f"any_liking{k}"] = mean_band(al)
        w = like * (t > 0); d[f"other_liking{k}"] = mean_band(pile_mean(np.where(w.sum(-1) > 0, (w * (1 - main_tags / np.maximum(t, 1))).sum(-1) / np.maximum(w.sum(-1), 1e-12), np.nan)))
        if full:
            d[f"all_five{k}"] = mean_band(pile_mean(n / np.maximum(every, 1))); d[f"hits{k}"] = mean_band(n.mean(1))
            ch = q != q1; d[f"changed_top{k}"] = mean_band(100 * ch.mean(1)); d[f"changed_top_diff{k}"] = float(100 * (g - main_tags.max(-1))[ch].sum() / docs[ch].sum()) if ch.any() else 0.0
            z = tags_of(f["content"], np.stack([(H[..., :k] & (again[..., :k] == m)).any(-1) for m in range(FORMS)], -1))
            d[f"repeat_top{k}"] = mean_band(pile_mean(found_by_top(z, docs))); d[f"repeat_liking{k}"] = mean_band(pile_mean(found_by_liking(z, docs, like)))
        if k == 3 or (k == 5 and full):      # 主な中身の違う言い方を k 個（足りない中身はあるだけ）。1枚目はふだんの札
            lk = np.log(np.maximum(like, 1e-300))[P, f["content"]] + rng.gumbel(size=(PILES, DOCS, FORMS)); lk[P, np.arange(DOCS)[None], f["own"]] = 1e9
            rk = (-lk).argsort(-1).argsort(-1); use = (rk < k) & (like[P, f["content"]] > 0) & (rng.random((PILES, DOCS, FORMS)) >= miss)
            z = tags_of(f["content"], use); a, b = pile_mean(found_by_top(z, docs)), pile_mean(found_by_liking(z, docs, like)); b0 = pile_mean(found_by_liking(main_tags, docs, like))
            d[f"reword_top{k}"] = mean_band(a); d[f"reword_up{k}"] = mean_band(a - mainr[1]); d[f"reword_liking{k}"] = mean_band(b); d[f"reword_liking_up{k}"] = mean_band(b - b0)
            if full:
                for n in FORM_COUNTS: x = f["n"] == n; d[f"reword_up{k}_forms{n}"] = mean_band(pile_mean(found_by_top(z, docs), x) - pile_mean(found_by_top(main_tags, docs), x))
    d["base_liking"] = mean_band(pile_mean(found_by_liking(main_tags, docs, like)))
    for k in (3, 5):
        d[f"times{k}"] = ratio_band(anyk[k], anyk[1]); d[f"times_liking{k}"] = ratio_band(anyk[f"l{k}"], anyk["l1"]); d[f"main_diff{k}"] = mean_band(mainr[k] - mainr[1])
    return d


def main():
    out = start(); m = scene(make_field(), ART, {}, True); out["main"] = m
    p, r = m["any1"][0] / 100, m["any_liking1"][0] / 100
    out["guide_any"] = {f"{n}{k}": 100 * (1 - (1 - v) ** k) for n, v in (("top", p), ("liking", r)) for k in (3, 5)}
    out["formula_other"] = {str(k): 100 * (1 - 1 / k) for k in (1, 3, 5)}
    rem, var = runs(scene); out["remake_range"] = spread(rem, m); wcsv(RES / "remake.csv", rem); wcsv(RES / "variants.csv", var)
    wcsv(DATA / "by_labels.csv", [{"labels": k, **{n: m[f"{n}{k}"] for n in ("any", "any_liking", "other", "other_liking", "main", "all_five", "hits", "repeat_top", "repeat_liking")}} for k in (1, 3, 5)])
    finish(out, "a3557_main.json")

    # 図1：見つかる割合と、主な中身でない資料の割合
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6)); ax = axes[0]
    for i, k in enumerate((1, 3, 5)):
        for o, n, c in ((-.2, "any", BLUE if k == 1 else ORANGE), (.2, "any_liking", GREEN)):
            v = m[f"{n}{k}"]; ax.bar(i + o, v[0], width=.38, color=c); ax.errorbar(i + o, v[0], yerr=err(v), color=INK, lw=1, capsize=3); ax.text(i + o, v[2] + 3, lab(v[0]) + "%", ha="center", fontsize=9)
        if k > 1:
            for o, n in ((-.2, "top"), (.2, "liking")): ax.plot([i + o - .19, i + o + .19], [out["guide_any"][f"{n}{k}"]] * 2, ":", color=INK, lw=2)
    ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("資料の割合（%）"); ax.set_title("5つの中身のどれかで探して見つかる資料", fontsize=12)
    R = lambda c: plt.Rectangle((0, 0), 1, 1, fc=c)
    ax.legend([R(BLUE), R(ORANGE), R(GREEN), plt.Line2D([], [], ls=":", color=INK, lw=2)], ["いちばん多い札（1枚）", "いちばん多い札（増やした）", "好みどおりの言葉", "1枚の値からの掛け算"], frameon=False, fontsize=8.5, ncol=2, loc="upper center")
    ax = axes[1]
    for i, k in enumerate((1, 3, 5)):
        v = m[f"other{k}"]; ax.bar(i, v[0], width=.5, color=PURPLE); ax.plot([i - .3, i + .3], [out["formula_other"][str(k)]] * 2, ":", color=INK, lw=2); ax.text(i, v[2] + 2, lab(v[0]) + "%", ha="center", fontsize=9.5)
    ax.set_ylim(0, 100); ax.set_ylabel("割合（%、中身で平均）"); ax.set_title("出てきた資料のうち、主な中身でないもの（いちばん多い札）", fontsize=11.5)
    ax.legend([R(PURPLE), plt.Line2D([], [], ls=":", color=INK, lw=2)], ["数えた値", "式の値（1−1÷枚数）"], frameon=False, fontsize=9, loc="upper left")
    for ax in axes: ax.set_xticks(range(3), ["1枚", "3枚", "5枚"]); ax.set_xlabel("1件に付ける札（中身1つに1枚）")
    fig.tight_layout(); save(fig, "a3557_found_and_other.png", SRC + "。5人・付け忘れ20%。黒い細い線は95%の幅")

    # 図2：主な中身で見つかる割合。脇の中身に増やすか、主な中身の言いかえに使うか
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, base, side, word, c, t in ((axes[0], "main1", ("main3", "main5"), ("reword_top3", "reword_top5"), ORANGE, "いちばん多い札で探す"), (axes[1], "base_liking", ("base_liking", "base_liking"), ("reword_liking3", "reword_liking5"), GREEN, "好みどおりの言葉で探す")):
        v = [m[k] for k in (base, *side, *word)]
        for i, x in enumerate(v):
            col = (BLUE if c == ORANGE else GREEN) if i == 0 else c
            ax.bar(i, x[0], width=.62, **(dict(color=col) if i < 3 else dict(fc="white", ec=c, hatch="//", lw=1.5))); ax.errorbar(i, x[0], yerr=err(x), color=INK, lw=1, capsize=3); ax.text(i, x[2] + 1.5, lab(x[0]) + "%", ha="center", fontsize=9.5)
        ax.set_xticks(range(5), ["1枚", "脇の中身に\n増やす 3枚", "脇の中身に\n増やす 5枚", "言いかえに\n使う 3枚", "言いかえに\n使う 5枚"], fontsize=9); ax.set_title(t, fontsize=12); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
        ax.legend([R(BLUE if c == ORANGE else GREEN), R(c), plt.Rectangle((0, 0), 1, 1, fc="white", ec=c, hatch="//")] , ["1枚", "脇の中身に1枚ずつ増やす", "主な中身の別の言い方に使う"], frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    axes[0].set_ylabel("主な中身で見つかる割合（%、中身で平均）"); fig.suptitle("主な場では、脇の中身に札を増やしても、主な中身で見つかる割合は上がらない", y=1.0); fig.tight_layout()
    save(fig, "a3557_side_or_reword.png", SRC + "。5人・付け忘れ20%。右の「脇の中身」は、主な中身の札が同じなので1枚と同じ値（作りどおり）")

    # 図3：置き方を変える
    rows = setting_rows(m, rem, var); fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.8), sharey=True); y = np.arange(len(rows))[::-1]
    for ax, k, t, nd, c0 in ((axes[0], "times3", "どれかで見つかる割合\n3枚÷1枚（倍）", 2, ORANGE), (axes[1], "reword_up3", "主な中身：言いかえ3枚−1枚\n（ポイント）", 1, ORANGE), (axes[2], "main_diff3", "主な中身：脇に増やす3枚−1枚\n（ポイント）", 2, BROWN)):
        hi = max(abs(r[k][0]) for _, r in rows); sg = -1 if k == "main_diff3" else 1
        for yi, (n, r) in zip(y, rows):
            v = r[k]; ax.barh(yi, v[0], height=.65, color=c0 if n == "主な場" else GRAY); ax.errorbar(v[0], yi, xerr=err(v), color=INK, lw=1, capsize=2)
            ax.text((v[2] if sg > 0 else v[1]) + sg * hi * .03, yi, lab(v[0], 3 if abs(v[0]) < .005 else nd).replace("-", "−"), va="center", ha="left" if sg > 0 else "right", fontsize=8.5)
        ax.set_title(t, fontsize=11); ax.set_xlim(*((0, hi * 1.25) if sg > 0 else (-hi * 1.35, 0)))
    axes[0].axvline(1, color=INK, ls=":", lw=1); axes[0].set_yticks(y, [r[0] for r in rows], fontsize=9)
    fig.legend([R(ORANGE), R(BROWN), R(GRAY)], ["主な場", "主な場（逆の例）", "作り直し・置き方を変えた場"], loc="lower center", bbox_to_anchor=(.5, -.05), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3557_by_setting.png", SRC + "。いちばん多い札で探した値。作り直しは種 354901〜354905。黒い細い線は95%の幅", y=-.05)


if __name__ == "__main__":
    main()
