"""3549 1つの中身の言い方が1・3・6通りと増えると、1つの言葉で探して見つかる割合は何%ずつになるか（自由な札）

共通の場（場の種3549）の札を数えるだけで、この場面の乱数は引かない。
好みどおりの言葉で探す場合（式で決まる）と、その山でいちばん多い札で探す場合（数えないと出ない）を分けて出す。
"""
import csv, json, time
from common import *

REMAKE = [354901, 354902, 354903, 354904, 354905]    # 場を作り直す5通りの種（場面の乱数は、これに100を足した種）
VARIANTS = [("好みに偏りなし", dict(low=0, high=0)), ("好みの偏りを全部1", dict(low=1, high=1)), ("好みの偏りを全部2", dict(low=2, high=2)),
            ("1人で付ける", dict(taggers=1)), ("20人で付ける", dict(taggers=20)), ("人の癖なし", dict(habit=0)),
            ("中身の多さに偏りなし", dict(skew=0)), ("中身の多さの偏り1", dict(skew=1.0)),
            ("付け忘れ0%", dict(miss=0)), ("付け忘れ40%", dict(miss=.4)), ("全部の中身が6通り", dict(counts=(6,)))]


def basic(f, form=None):
    """中身ごとの資料の数と、言い方ごとの札の数"""
    form = f["own"] if form is None else form
    return count_docs(f["content"]), count_tags(f["content"], form, f["has"])


def band(v):
    return list(mean_band(v))


def span(rows, key):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    v = [r[key][0] for r in rows]
    return [min(v), max(v)]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

SRC = "出典：作成者が置いた架空の資料と札（乱数の種 3549）"


def measure(f):
    docs, tags = basic(f); a, b = found_by_top(tags, docs), found_by_liking(tags, docs, f["like"]); d = {}
    for n in FORM_COUNTS:
        g = f["n"] == n
        if g.any():
            d[f"liking{n}"] = band(pile_mean(b, g)); d[f"top{n}"] = band(pile_mean(a, g))
            if n > 1:
                d[f"gap{n}"] = band(pile_mean(a, g) - pile_mean(b, g))
    return d


def naive(f):
    """別の作り：1つ目の山を1件ずつ数え、言い方の数ごとの見つかる割合を出す"""
    docs, tags = {}, {}
    for c, w, h in zip(f["content"][0].tolist(), f["own"][0].tolist(), f["has"][0].tolist()):
        docs[c] = docs.get(c, 0) + 1
        if h:
            tags[c, w] = tags.get((c, w), 0) + 1
    out = {}
    for n in FORM_COUNTS:
        top, lik = [], []
        for c in docs:
            if f["n"][0, c] == n:
                t = [tags.get((c, w), 0) for w in range(n)]
                top.append(max(t) / docs[c]); lik.append(sum(x * float(f["like"][0, c, w]) for w, x in enumerate(t)) / docs[c])
        out[str(n)] = {"top": 100 * sum(top) / len(top), "liking": 100 * sum(lik) / len(lik)}
    return out


def main():
    t0 = time.time(); out = {"field_check": check()}
    f = make_field(); docs, tags = basic(f); a, b = found_by_top(tags, docs), found_by_liking(tags, docs, f["like"])
    out["main"] = measure(f); out["formula"] = {str(n): formula_liking(n) for n in FORM_COUNTS}
    out["contents_per_pile"] = {str(n): float((f["n"] == n).sum(1).mean()) for n in FORM_COUNTS}

    # 中身ごとの散らばりと、選んだ言葉の札が1枚もない割合
    spread = {}
    for n in FORM_COUNTS:
        g = (f["n"] == n) & (docs > 0); zero = np.where(docs > 0, ((tags == 0) * f["like"]).sum(-1), np.nan)
        spread[str(n)] = {"contents": int(g.sum()), "liking_q10_50_90": [100 * float(q_inv(b[g], q)) for q in (.1, .5, .9)],
                          "top_q10_50_90": [100 * float(q_inv(a[g], q)) for q in (.1, .5, .9)], "no_tag": band(pile_mean(zero, f["n"] == n))}
    out["spread"] = spread

    # 作り直し・置き方・人数・好みの偏り
    rows = [measure(make_field(s)) for s in REMAKE]; out["remake"] = {k: span(rows, k) for k in rows[0]}
    out["cases"] = [dict(name=k, **measure(make_field(**kw))) for k, kw in VARIANTS]
    out["taggers"] = [dict(taggers=t, **measure(make_field(taggers=t))) for t in (1, 2, 3, 5, 10, 20)]
    out["leans"] = [dict(lean=x, **measure(make_field(low=x, high=x)), formula3=formula_liking(3, low=x, high=x), formula6=formula_liking(6, low=x, high=x))
                    for x in (0, .5, 1, 1.5, 2)]
    own, nv = {str(n): {"top": float(pile_mean(a, f["n"] == n)[0]), "liking": float(pile_mean(b, f["n"] == n)[0])} for n in FORM_COUNTS}, naive(f)
    out["naive_pile1"] = {"got": own, "naive": nv, "equal": all(abs(own[k][j] - nv[k][j]) < 1e-9 for k in own for j in own[k])}
    dump(RES / "a3549_main.json", out)

    def flat(name, r):
        return dict(name=name, **{f"{k}{n}{s}": r[f"{k}{n}"][i] if f"{k}{n}" in r else "" for k in ("liking", "top") for n in FORM_COUNTS
                                  for i, s in enumerate(("", "_low", "_high"))})
    write_csv(RES / "cases.csv", [flat("主な置き方", out["main"])] + [flat(r["name"], r) for r in out["cases"]]
              + [flat(f"{r['taggers']}人で付ける", r) for r in out["taggers"]] + [flat(f"好みの偏りを全部{r['lean']}", r) for r in out["leans"]])
    write_csv(DATA / "per_pile.csv", [dict(pile=p + 1, **{f"{k}{n}": float(v[p]) for n in FORM_COUNTS for k, v in
              (("liking", pile_mean(b, f["n"] == n)), ("top", pile_mean(a, f["n"] == n)))}) for p in range(PILES)])
    edges = np.arange(0, 101, 5); hist = []
    for n in FORM_COUNTS:
        v = 100 * b[(f["n"] == n) & (docs > 0)]; h = np.histogram(v, edges)[0]
        hist += [dict(forms=n, from_pct=int(edges[i]), to_pct=int(edges[i + 1]), contents=int(h[i]), share_pct=float(100 * h[i] / len(v))) for i in range(20)]
    write_csv(DATA / "content_spread_liking.csv", hist)

    # 図1：言い方の数と、探す言葉
    m = out["main"]; x = np.arange(3); fig, ax = plt.subplots(figsize=(8, 4.6))
    for k, c, dx, lab in (("top", BLUE, -.2, "いちばん多い札で探す"), ("liking", GREEN, .2, "好みどおりの言葉で探す")):
        v = [m[f"{k}{n}"] for n in FORM_COUNTS]
        ax.bar(x + dx, [i[0] for i in v], .38, color=c, label=lab)
        ax.errorbar(x + dx, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for i, t in zip(x + dx, v):
            ax.text(i, t[0] + 1.6, f"{round_half_up(t[0], 2):.2f}%", ha="center", fontsize=9.5)
    for i, n in enumerate(FORM_COUNTS):
        ax.plot([i + .01, i + .39], [out["formula"][str(n)]] * 2, color=INK, ls=":", lw=1.6, label="好みどおりの言葉の、式の値" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"言い方が{n}通り" for n in FORM_COUNTS]); ax.set_ylim(0, 100); ax.set_ylabel("見つかる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("言い方が増えると下がるが、下がり方は探す言葉で違う（5人・付け忘れ2割）", fontsize=12)
    save(fig, "a3549_by_forms.png", SRC + "。山200通りの平均。細い線は幅")

    # 図2：中身ごとの散らばり
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, n in zip(axes, FORM_COUNTS):
        h = [r["share_pct"] for r in hist if r["forms"] == n]; q = spread[str(n)]["liking_q10_50_90"]
        ax.bar(edges[:-1] + 2.5, h, 4.6, color=GREEN, label="中身の割合"); ax.axvline(m[f"liking{n}"][0], color=INK, lw=1.4, ls="--", label="平均")
        ax.set_title(f"言い方が{n}通り（10%点 {round_half_up(q[0], 1)}・真ん中 {round_half_up(q[1], 1)}・90%点 {round_half_up(q[2], 1)}%）", fontsize=10.5, loc="left"); ax.set_ylabel("中身の割合（%）", fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left"); axes[2].set_xlabel("好みどおりの言葉で探して見つかる割合（%、5%きざみ）"); axes[2].set_xlim(0, 100)
    fig.suptitle("同じ「3通り」「6通り」でも、中身ごとに散らばる（好みどおりの言葉）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3549_spread.png", SRC + "。山200通り×中身200種")

    # 図3：付ける人数
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True); xs = np.arange(len(out["taggers"]))
    for ax, n in zip(axes, (3, 6)):
        for k, c, mk, lab in (("top", BLUE, "o", "いちばん多い札で探す"), ("liking", GREEN, "s", "好みどおりの言葉で探す")):
            v = [r[f"{k}{n}"][0] for r in out["taggers"]]; ax.plot(xs, v, color=c, marker=mk, lw=2, label=lab)
            for i, t in enumerate(v):
                ax.text(i + (.24 if k == "top" and i == 1 else 0), t + 2, f"{round_half_up(t, 1)}", ha="center", fontsize=9)
        ax.set_xticks(xs); ax.set_xticklabels([f"{r['taggers']}人" for r in out["taggers"]]); ax.set_title(f"言い方が{n}通り", fontsize=11.5); ax.set_ylim(0, 85); ax.set_xlabel("付ける人の数")
    axes[0].set_ylabel("見つかる割合（%）"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("付ける人数で大きく動くのは、いちばん多い札で探した値", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3549_taggers.png", SRC + "。人数だけを変えた")

    # 図4：好みの偏り（逆の例）
    fig, ax = plt.subplots(figsize=(8, 4.5)); L = out["leans"]; xs = [r["lean"] for r in L]
    ax.plot(xs, [r["liking3"][0] for r in L], color=GREEN, marker="s", lw=2, label="3通り"); ax.plot(xs, [r["liking6"][0] for r in L], color=GREEN, marker="s", lw=2, ls="--", ms=5, label="6通り")
    ax.plot(xs, [r["formula3"] for r in L], color=INK, ls=":", lw=1.3, label="式の値"); ax.plot(xs, [r["formula6"] for r in L], color=INK, ls=":", lw=1.3)
    ax.axhline(m["liking3"][0], color=GRAY, lw=1.2, label="主な場の3通り（偏り0.5〜1.5）"); e = L[-1]["liking6"][0]
    ax.plot([2], [e], "D", color=BROWN, ms=10, label="逆の例：偏り2の6通り", zorder=5)
    for r in L:
        ax.text(r["lean"], r["liking3"][0] + 1.7, f"{round_half_up(r['liking3'][0], 1)}", ha="center", fontsize=9); ax.text(r["lean"], r["liking6"][0] - 4.2, f"{round_half_up(r['liking6'][0], 1)}", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xlim(-.15, 2.15); ax.set_ylim(0, 62); ax.set_xlabel("好みの偏り（大きいほど、1つの言い方に集まる。中身の全部で同じ）"); ax.set_ylabel("見つかる割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, handlelength=3.6); ax.set_title("6通りでも、好みが集まっていれば3通りより見つかることがある（好みどおりの言葉）", fontsize=11.5)
    save(fig, "a3549_lean.png", SRC + "。好みの偏りだけを変えた")
    print("done", round(time.time() - t0, 1), out["naive_pile1"]["equal"])


if __name__ == "__main__":
    main()
