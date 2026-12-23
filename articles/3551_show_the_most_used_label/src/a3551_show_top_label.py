"""3551 前に付いた札でいちばん多い言い方を候補に見せて7割の人が選ぶと、見つかる割合は何ポイント上がるか（自由な札）

共通の場（場の種3549）の資料を1件目から順に付け、候補を選ぶかどうかだけを場面の種3551で引く。
いちばん多い札で探す場合と、候補を見ずに好みどおりの言葉で探す場合を、必ず分けて出す。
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


def follow(f, start, rate, seed, share=False):
    """資料を1件目から順に付ける。start 件を付け終えてから、同じ中身に前に付いた札でいちばん多い言い方を候補に見せ、
    札を付ける1件ごとに rate の割合で選ぶ。同じ数なら、先にその数になったほうを見せる。share=True は多い言い方ほど出やすく見せる"""
    rng = np.random.default_rng([seed, 0])
    pick = rng.random((PILES, DOCS)) < rate; r = rng.random((PILES, DOCS))
    n = np.zeros((PILES, CONTENTS, FORMS), np.int32); best = np.full((PILES, CONTENTS), -1, np.int8)
    out = f["own"].copy(); P = np.arange(PILES)
    for i in range(DOCS):
        c = f["content"][:, i]; form = f["own"][:, i]
        if i >= start:
            b = best[P, c]
            if share:
                k = np.cumsum(n[P, c], -1); b = np.where(b >= 0, (r[:, i, None] * k[:, -1:] >= k).sum(-1), -1)
            form = np.where(pick[:, i] & (b >= 0), b, form); out[:, i] = form
        h = f["has"][:, i]; p, c, form = P[h], c[h], form[h]
        n[p, c, form] += 1
        b = best[p, c]; best[p, c] = np.where((b < 0) | (n[p, c, form] > n[p, c, np.maximum(b, 0)]), form, b)
    return out


def follow_one(f, start, rate, seed):
    """別の作り：1つ目の山を、1件ずつ辞書で数えながら付ける"""
    pick = np.random.default_rng([seed, 0]).random((PILES, DOCS))[0]
    seen, shown, out = {}, {}, []
    for i in range(DOCS):
        c, form = int(f["content"][0, i]), int(f["own"][0, i])
        if i >= start and c in shown and pick[i] < rate:
            form = shown[c]
        out.append(form)
        if f["has"][0, i]:
            seen[c, form] = seen.get((c, form), 0) + 1
            if c not in shown or seen[c, form] > seen[c, shown[c]]:
                shown[c] = form
    return out


SRC = "出典：作成者が置いた架空の資料と札（乱数の種 3549、候補を選ぶ乱数 3551）"
SEED = 3551


def rates(f, form):
    docs, tags = basic(f, form); return found_by_top(tags, docs), found_by_liking(tags, docs, f["like"]), tags


def compare(f, seed=SEED, rate=.7, share=False, pick=None):
    a0, b0, _ = rates(f, f["own"]); a, b, _ = rates(f, follow(f, 0, rate, seed, share)); p = lambda v: pile_mean(v, pick)
    return {"top_before": band(p(a0)), "top_after": band(p(a)), "top_up": band(p(a) - p(a0)),
            "liking_before": band(p(b0)), "liking_after": band(p(b)), "liking_up": band(p(b) - p(b0))}


def main():
    t0 = time.time(); out = {"field_check": check()}
    f = make_field(); form = follow(f, 0, .7, SEED); (a0, b0, t0_), (a, b, t1) = rates(f, f["own"]), rates(f, form); docs = count_docs(f["content"])
    m = compare(f); out["main"] = m
    out["piles_liking_down"] = int((pile_mean(b) < pile_mean(b0)).sum()); out["piles_top_up"] = int((pile_mean(a) > pile_mean(a0)).sum())
    out["tagged_same"] = bool(t0_.sum() == t1.sum())

    # 言い方の数ごと
    by = []
    for n in FORM_COUNTS:
        g = f["n"] == n
        by.append(dict(forms=n, top_before=band(pile_mean(a0, g)), top_after=band(pile_mean(a, g)), top_up=band(pile_mean(a, g) - pile_mean(a0, g)),
                       liking_before=band(pile_mean(b0, g)), liking_after=band(pile_mean(b, g)), liking_up=band(pile_mean(b, g) - pile_mean(b0, g)),
                       not_first_before=float(100 * (t0_.argmax(-1) != 0)[g].mean()), not_first_after=float(100 * (t1.argmax(-1) != 0)[g].mean())))
    out["by_forms"] = by

    # 候補を見せたあと、どの言い方に固まったか（言い方が3・6通りの中身。前と後で同じ中身を比べる）
    many = f["n"] > 1; first = t1.argmax(-1) == 0; lock = {}
    for k, g in (("first", many & first), ("other", many & ~first)):
        lock[k] = {"contents": int(g.sum()), "share": float(100 * g.sum() / many.sum()), "first_like_mean": float(100 * f["like"][..., 0][g].mean()), "before": band(pile_mean(b0, g)), "after": band(pile_mean(b, g)), "up": band(pile_mean(b, g) - pile_mean(b0, g))}
    out["locked"] = lock
    ok = many & (docs > 0); ua, ub = (a - a0)[ok], (b - b0)[ok]
    out["content_change"] = {"contents": int(ok.sum()), "top_down": float(100 * (ua < 0).mean()), "top_same": float(100 * (ua == 0).mean()), "liking_down": float(100 * (ub < 0).mean()),
                             "liking_same": float(100 * (ub == 0).mean()), "liking_q10_50_90": [100 * float(q_inv(ub, q)) for q in (.1, .5, .9)], "top_q10_50_90": [100 * float(q_inv(ua, q)) for q in (.1, .5, .9)]}

    # 選ぶ割合・見せ方・作り直し・置き方
    out["rates"] = [dict(rate=0.0, top_up=[0.0] * 3, liking_up=[0.0] * 3)] + [dict(rate=r, **(m if r == .7 else compare(f, rate=r))) for r in (.3, .5, .7, .9)]
    out["share"] = compare(f, share=True)
    rows = [compare(make_field(s), s + 100) for s in REMAKE]; out["remake"] = {k: span(rows, k) for k in rows[0]}
    out["cases"] = [dict(name=k, **compare(make_field(**kw))) for k, kw in VARIANTS]
    one = follow_one(f, 0, .7, SEED); out["naive_pile1"] = {"docs": DOCS, "equal": one == form[0].tolist()}
    dump(RES / "a3551_main.json", out)
    flat = lambda name, r: dict(name=name, **{f"{k}{s}": r[k][i] for k in m for i, s in enumerate(("", "_low", "_high"))})
    write_csv(RES / "cases.csv", [flat("主な置き方（7割が選ぶ）", m)] + [flat(r["name"], r) for r in out["cases"]] + [flat(f"{round(100 * r['rate'])}%が選ぶ", r) for r in out["rates"][1:]] + [flat("多い言い方ほど出やすく見せる", out["share"])])
    write_csv(DATA / "per_pile.csv", [dict(pile=p + 1, **{k: float(v[p]) for k, v in (("top_before", pile_mean(a0)), ("top_after", pile_mean(a)), ("liking_before", pile_mean(b0)), ("liking_after", pile_mean(b)))}) for p in range(PILES)])
    write_csv(DATA / "by_forms.csv", [{k: (v[0] if isinstance(v, list) else v) for k, v in r.items()} for r in by])

    # 図1：探す言葉で分かれる
    def bar(ax, x, v, w=.36, **kw):
        ax.bar(x, v[0], w, **kw); ax.errorbar([x], [v[0]], [[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        ax.text(x, v[0] + 1.5, f"{round_half_up(v[0], 2):.2f}%", ha="center", fontsize=9.5)
    fig, ax = plt.subplots(figsize=(8, 4.7))
    bar(ax, -.2, m["top_before"], color=BLUE, label="候補なし（いちばん多い札）"); bar(ax, .2, m["top_after"], color=ORANGE, label="候補あり（いちばん多い札）")
    bar(ax, .8, m["liking_before"], color=GREEN, label="候補なし（好みどおりの言葉）"); bar(ax, 1.2, m["liking_after"], color="white", edgecolor=GREEN, lw=2, label="候補あり（好みどおりの言葉）")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"いちばん多い札で探す\n（+{round_half_up(m['top_up'][0], 2):.2f}ポイント）", f"好みどおりの言葉で探す\n（+{round_half_up(m['liking_up'][0], 2):.2f}ポイント）"])
    ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("見つかる割合（%）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    ax.set_title("候補を見せる効き目は、何の言葉で探すかで分かれる（5人・7割が選ぶ）", fontsize=12); save(fig, "a3551_by_word.png", SRC + "。山200通りの平均。細い線は幅")

    # 図2：どの言い方に固まったか
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4)); ax = axes[0]
    for i, r in enumerate(by[1:]):
        for dx, k, c, lab in ((-.2, "not_first_before", BLUE, "候補なし"), (.2, "not_first_after", ORANGE, "候補あり")):
            ax.bar(i + dx, r[k], .36, color=c, label=lab if i == 0 else None); ax.text(i + dx, r[k] + 1.2, f"{round_half_up(r[k], 1)}", ha="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["言い方が3通り", "言い方が6通り"]); ax.set_ylim(0, 78); ax.set_ylabel("中身の割合（%）"); ax.set_title("いちばん多い札が、1番の好みでない中身", fontsize=11); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax = axes[1]
    for i, k in enumerate(("first", "other")):
        c = GREEN if k == "first" else BROWN
        ax.bar(i - .2, lock[k]["before"][0], .36, color=c, label="候補なし" if i == 0 else "候補なし（下がる例）"); ax.bar(i + .2, lock[k]["after"][0], .36, color="white", edgecolor=c, lw=2, label="候補あり" if i == 0 else "候補あり（下がる例）")
        for dx, t in ((-.2, "before"), (.2, "after")):
            ax.text(i + dx, lock[k][t][0] + .8, f"{round_half_up(lock[k][t][0], 1)}", ha="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["1番の好みに\n固まった中身", "別の言い方に\n固まった中身"]); ax.set_ylim(0, 54); ax.set_ylabel("見つかる割合（%）"); ax.set_title("好みどおりの言葉で探して見つかる割合", fontsize=11); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.suptitle("好みの言葉では、上がる中身と下がる中身が打ち消し合う（言い方が3・6通りの中身）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3551_locked.png", SRC + "。固まった＝候補を見せたあとで、いちばん多い札")

    # 図3：選ぶ割合
    fig, ax = plt.subplots(figsize=(7.8, 4.4)); R = out["rates"]; x = [100 * r["rate"] for r in R]
    ax.plot(x, [r["top_up"][0] for r in R], color=ORANGE, marker="o", lw=2, label="いちばん多い札で探す"); ax.plot(x, [r["liking_up"][0] for r in R], color=GREEN, marker="s", mfc="white", mew=2, lw=2, label="好みどおりの言葉で探す")
    for r in R[1:]:
        ax.text(100 * r["rate"], r["top_up"][0] + 1, f"+{round_half_up(r['top_up'][0], 1)}", ha="center", fontsize=9.5); ax.text(100 * r["rate"], r["liking_up"][0] + 1, (f"{round_half_up(r['liking_up'][0], 2):+.2f}" if abs(r["liking_up"][0]) >= .005 else f"{round_half_up(r['liking_up'][0], 3):+.3f}").replace("-", "−"), ha="center", fontsize=9.5)
    ax.set_xticks([0, 30, 50, 70, 90]); ax.set_ylim(-1.5, 24); ax.axhline(0, color=INK, lw=.8); ax.set_xlabel("候補を選ぶ割合（%。70%が主な置き方）"); ax.set_ylabel("候補なしからの上がり（ポイント）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("候補を選ぶ割合が増えても、好みどおりの言葉ではほぼ0のまま", fontsize=12); save(fig, "a3551_rates.png", SRC + "。5人で付けた山200通りの平均")
    print("done", round(time.time() - t0, 1), out["naive_pile1"]["equal"])


if __name__ == "__main__":
    main()
