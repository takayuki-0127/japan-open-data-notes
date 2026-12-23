"""3552 候補を最初から見せるのと、1,000件目・3,000件目から見せ始めるのとで、見つかる割合は何ポイントずつ違うか（自由な札）

共通の場（場の種3549）の資料を1件目から順に付け、候補を選ぶかどうかだけを場面の種3552で引く。
始める前に付いた札も数えて候補を決める。遅く始めたほうがよくなる所（好みどおりの言葉・終わりの1,000件）も出す。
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


SRC = "出典：作成者が置いた架空の資料と札（乱数の種 3549、候補を選ぶ乱数 3552）"
SEED = 3552
STARTS = (0, 100, 250, 500, 1000, 2000, 3000, 4000, 5000)   # 5000 は候補なし
LATE = 4000


def run(f, start, seed=SEED):
    """山ごとの、いちばん多い札・好みどおりの言葉で見つかる割合と、付いた札"""
    form = follow(f, start, .7, seed); docs, tags = basic(f, form)
    return pile_mean(found_by_top(tags, docs)), pile_mean(found_by_liking(tags, docs, f["like"])), tags, form


def compare(f, seed=SEED, r=None):
    r = r or {k: run(f, k, seed)[:2] for k in (0, 1000, 3000)}; d = {}
    for i, name in enumerate(("top", "liking")):
        for k in (0, 1000, 3000):
            d[f"{name}{k}"] = band(r[k][i])
        for a, b in ((0, 1000), (0, 3000), (1000, 3000)):
            d[f"{name}{a}_minus_{b}"] = band(r[a][i] - r[b][i])
    return d


def last_part(f, form):
    """終わりの1,000件だけの見つかる割合。own_top：その1,000件の中でいちばん多い札、whole_top：5,000件の全体でいちばん多い札、liking：好みどおりの言葉"""
    p = np.arange(PILES)[:, None]; c = f["content"][:, LATE:]
    docs = np.bincount((p * CONTENTS + c).ravel(), minlength=PILES * CONTENTS).reshape(PILES, CONTENTS)
    has = f["has"].copy(); has[:, :LATE] = False; tags = count_tags(f["content"], form, has)
    top = basic(f, form)[1].argmax(-1); w = np.take_along_axis(tags, top[..., None], -1)[..., 0]
    return {"own_top": pile_mean(found_by_top(tags, docs)), "whole_top": pile_mean(np.where(docs > 0, w / np.maximum(docs, 1), np.nan)),
            "liking": pile_mean(found_by_liking(tags, docs, f["like"]))}


def first_shown(f, start):
    """start 件を付け終えてから、中身ごとに初めて見せる候補（言い方の番号）と、そのとき前にあった札の数。
    まだ札のない中身は、次に付いた1枚目の札が候補になる"""
    n = np.zeros((PILES, CONTENTS, FORMS), np.int32); best = np.full((PILES, CONTENTS), -1, np.int8); P = np.arange(PILES)
    for i in range(start):
        h = f["has"][:, i]; p, c, form = P[h], f["content"][h, i], f["own"][h, i]
        n[p, c, form] += 1; b = best[p, c]; best[p, c] = np.where((b < 0) | (n[p, c, form] > n[p, c, np.maximum(b, 0)]), form, b)
    count = n.sum(-1)
    for i in range(start, DOCS):
        h = f["has"][:, i]; p, c, form = P[h], f["content"][h, i], f["own"][h, i]
        new = best[p, c] < 0; best[p[new], c[new]] = form[new]; count[p[new], c[new]] = 1
    return best, count


BLOCKS = ((0, 1000), (1000, 3000), (3000, 5000))
COUNT_GROUPS = ((1, 1), (2, 3), (4, 7), (8, 15), (16, 9999))


def by_block(f, form):
    """全体でいちばん多い札で見つかる資料を、付いた順の3つの区切りに分ける。割る数は中身の資料の全部（足すと、全体の見つかる割合になる）"""
    docs, tags = basic(f, form); top = tags.argmax(-1); out = []
    for a, b in BLOCKS:
        has = f["has"].copy(); has[:, :a] = False; has[:, b:] = False
        w = np.take_along_axis(count_tags(f["content"], form, has), top[..., None], -1)[..., 0]
        out.append(pile_mean(np.where(docs > 0, w / np.maximum(docs, 1), np.nan)))
    return out


def why(f, forms):
    """遅れて下がる分がどの資料から出るか、初めて見せる候補が何枚の札で決まるか、好みどおりの言葉の動きがどの中身から出るか"""
    many = f["n"] > 1; out = {}
    block = {k: by_block(f, forms[k]) for k in (0, 1000, 3000)}
    out["blocks"] = [dict(start=k, parts=[band(x) for x in v], minus_start0=[band(x - y) for x, y in zip(v, block[0])]) for k, v in block.items()]
    out["shown"] = []; out["by_count"] = []
    for k in (0, 1000, 3000):
        cand, count = first_shown(f, k); last = basic(f, forms[k])[1].argmax(-1); ok = many & (cand >= 0)
        out["shown"].append(dict(start=k, tags_mean=float(count[ok].mean()), tags_median=float(q_inv(count[ok], .5)), cand_not_first=float(100 * (cand[ok] != 0).mean()),
                                 last_same_as_cand=float(100 * (cand[ok] == last[ok]).mean()), last_not_first=float(100 * (last[ok] != 0).mean())))
        for a, b in COUNT_GROUPS:
            g = ok & (count >= a) & (count <= b)
            if g.sum() >= 100:
                out["by_count"].append(dict(start=k, tags_from=a, tags_to=b, contents=int(g.sum()), share=float(100 * g.sum() / ok.sum()),
                                            cand_not_first=float(100 * (cand[g] != 0).mean()), last_not_first=float(100 * (last[g] != 0).mean())))
    def liked(k):
        docs, tags = basic(f, forms[k]); return tags.argmax(-1) == 0, 100 * found_by_liking(tags, docs, f["like"])
    a0, v0 = liked(0); out["moved"] = []
    for k in (1000, 2000, 3000, 4000):
        a, v = liked(k); d = v - v0; r = dict(start=k, total=band(d.mean(1)))
        for name, g in (("stay_first", a0 & a), ("stay_other", ~a0 & ~a), ("to_first", ~a0 & a), ("to_other", a0 & ~a)):
            g = g & many; r[name] = dict(share=float(100 * g.sum() / many.sum()), change=float(d[g].mean()), points=band(np.where(g, d, 0).mean(1)))
        out["moved"].append(r)
    return out


def main():
    t0 = time.time(); out = {"field_check": check()}
    f = make_field(); r, late, starts, many, forms = {}, {}, [], f["n"] > 1, {}
    for k in STARTS:
        a, b, tags, form = run(f, k); r[k] = (a, b); forms[k] = form; late[k] = last_part(f, form)
        if k == 1000:
            keep = form[0].tolist()
        docs = count_docs(f["content"]); ta = found_by_top(tags, docs)
        starts.append(dict(start=k, top=band(a), top_loss=band(r[0][0] - a), liking=band(b), liking_gain=band(b - r[0][1]),
                           not_first=band(100 * ((tags.argmax(-1) != 0) & many).sum(1) / many.sum(1)), by_forms=[float(pile_mean(ta, f["n"] == n).mean()) for n in FORM_COUNTS],
                           **{f"last_{j}": band(v) for j, v in late[k].items()}, **{f"last_{j}_gain": band(v - late[0][j]) for j, v in late[k].items()}))
    out["main"] = compare(f, r=r); out["starts"] = starts; out["why"] = why(f, forms)
    out["piles"] = {"top1000_not_below_top0": int((r[1000][0] >= r[0][0]).sum()), "liking1000_above_liking0": int((r[1000][1] > r[0][1]).sum())}
    rows = [compare(make_field(s), s + 100) for s in REMAKE]; out["remake"] = {k: span(rows, k) for k in rows[0]}
    out["cases"] = [dict(name=k, **compare(make_field(**kw))) for k, kw in VARIANTS]
    out["naive_pile1"] = {"start": 1000, "docs": DOCS, "equal": follow_one(f, 1000, .7, SEED) == keep}
    dump(RES / "a3552_main.json", out)
    flat = lambda name, d: dict(name=name, **{f"{k}{s}": v[i] for k, v in d.items() if k != "name" for i, s in enumerate(("", "_low", "_high"))})
    write_csv(RES / "cases.csv", [flat("主な置き方", out["main"])] + [flat(c["name"], c) for c in out["cases"]])
    write_csv(DATA / "by_start.csv", [{f"{k}{s}": v[i] for k, v in d.items() if isinstance(v, list) and k != "by_forms" for i, s in enumerate(("", "_low", "_high"))} | {"start": d["start"]} for d in starts])
    write_csv(DATA / "per_pile.csv", [dict(pile=p + 1, **{f"{n}_from{k}": float(r[k][i][p]) for i, n in enumerate(("top", "liking")) for k in (0, 1000, 3000, 5000)}) for p in range(PILES)])

    # 図1：始める時期と見つかる割合
    S = {d["start"]: d for d in starts}; ks = (0, 1000, 3000, 5000); lab = ["最初から", "1,000件目\nから", "3,000件目\nから", "候補なし"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5), sharey=True)
    for ax, key, title in ((axes[0], "top", "いちばん多い札で探す"), (axes[1], "liking", "好みどおりの言葉で探す")):
        for i, k in enumerate(ks):
            v = S[k][key]; st = dict(color=ORANGE if k < 5000 else BLUE) if key == "top" else (dict(color="white", edgecolor=GREEN, lw=2) if k < 5000 else dict(color=GREEN))
            ax.bar(i, v[0], .62, label={0: "候補あり", 5000: "候補なし"}.get(k), **st); ax.errorbar([i], [v[0]], [[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            ax.text(i, v[0] + 1.5, f"{round_half_up(v[0], 2):.2f}", ha="center", fontsize=9.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 90); ax.set_title(title, fontsize=11.5); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    axes[0].set_ylabel("見つかる割合（%）"); fig.suptitle("候補を見せ始める時期の効き方は、探す言葉で違う（5,000件の全体）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3552_by_start.png", SRC + "。山200通りの平均。細い線は幅")

    # 図2：最初から見せたときとの差
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4)); xs = [d["start"] for d in starts]
    for ax, key, c, title in ((axes[0], "top_loss", ORANGE, "いちばん多い札：遅れて失うポイント"), (axes[1], "liking_gain", BROWN, "好みどおりの言葉：遅らせて増えるポイント（逆の例）")):
        v = [d[key] for d in starts]; ax.fill_between(xs, [i[1] for i in v], [i[2] for i in v], color=c, alpha=.2, lw=0, label="幅"); ax.plot(xs, [i[0] for i in v], color=c, marker="o", lw=2, mfc="white" if key != "top_loss" else c, label="200通りの平均")
        ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(0, 5001, 1000)); ax.set_xticklabels(["0", "1,000", "2,000", "3,000", "4,000", "候補\nなし"]); ax.set_xlabel("見せ始める前に付け終えた件数"); ax.set_title(title, fontsize=10.5); ax.legend(frameon=False, fontsize=9.5, loc="upper left" if key == "top_loss" else "lower center")
        if key == "top_loss":
            for d in starts[4:]:
                ax.text(d["start"] - 90, d[key][0] + .5, f"{round_half_up(d[key][0], 1)}", ha="right", fontsize=9.5)
    axes[0].set_ylabel("最初から見せたときとの差（ポイント）"); axes[0].set_ylim(-.4, 16.5); axes[1].set_ylim(-.2, .8); fig.suptitle("いちばん多い札なら早いほどよく、好みどおりの言葉なら途中からのほうが少し高い", fontsize=12.5); fig.tight_layout()
    save(fig, "a3552_difference.png", SRC + "。左右で縦の目もりが違う")

    # 図3：終わりの1,000件と、固まった言い方
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4)); ax = axes[0]; k3 = (0, 1000, 3000)
    for dx, key, c, lb in ((-.2, "last_own_top", ORANGE, "その1,000件でいちばん多い札"), (.2, "last_whole_top", "white", "5,000件の全体でいちばん多い札")):
        for i, k in enumerate(k3):
            ax.bar(i + dx, S[k][key][0], .35, color=c, edgecolor=ORANGE, lw=2, label=lb if i == 0 else None); ax.text(i + dx, S[k][key][0] + 1.8, f"{round_half_up(S[k][key][0], 2):.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("見つかる割合（%）"); ax.set_title("終わりの1,000件だけで見る", fontsize=11); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[1]
    for i, k in enumerate(k3 + (5000,)):
        ax.bar(i, S[k]["not_first"][0], .6, color=ORANGE if k < 5000 else BLUE, label={0: "候補あり", 5000: "候補なし"}.get(k)); ax.text(i, S[k]["not_first"][0] + 1, f"{round_half_up(S[k]['not_first'][0], 1)}", ha="center", fontsize=9.5)
    ax.set_ylim(0, 68); ax.set_ylabel("中身の割合（%）"); ax.set_title("いちばん多い札が、1番の好みでない中身\n（言い方が3・6通りの中身のうち）", fontsize=10.5); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels(lab[:3], fontsize=9.5); axes[1].set_xticks(range(4)); axes[1].set_xticklabels(lab, fontsize=9.5); fig.tight_layout()
    save(fig, "a3552_last_1000.png", SRC + "。山200通りの平均")
    print("done", round(time.time() - t0, 1), out["naive_pile1"]["equal"])


if __name__ == "__main__":
    main()
