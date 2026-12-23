"""3504 間違いが20%の難しい質問を枝分かれの最初に置くのと最後に置くのとで、4種までしぼってから残りの項目を照らして選ぶと、名前の当たりは何ポイント違うのか？（図鑑の引き方）

難しい質問は項目1（間違い20%）、ほかは5%。始めの4問で4種にしぼり、残り8項目でその4種を照らす。
「最初」は項目1〜6の順、「最後」は項目2〜6のあとに項目1を聞く順。場の種 3501、作り直しは 350101〜350105。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

REMAKE = [350101, 350102, 350103, 350104, 350105]
SOURCE = "出典：作成者が置いた架空の場（乱数の種 3501。表400枚×250回）"


def rates(hard, item=0):
    r = np.full(ITEMS_MAX, .05); r[item] = hard; return r


def narrow(f, a, place, keep=4, ask_hard=True):
    """難しい質問（項目1）を place 問目に置き、始めの keep 問で合う種だけを残し、残りの項目でその種どうしを照らす。
    返り値：引いた種が残っているか、名前が当たったか。ask_hard=False なら、残りの項目から難しい質問を外す"""
    order = [1, 2, 3, 4, 5]; order.insert(place - 1, 0); t = f["table"]
    left = gaps(t, a, order[:keep]) == 0; rest = [j for j in order[keep:] if ask_hard or j] + list(range(6, 12))
    s = np.where(left, gaps(t, a, rest).astype(float), 99.)
    return np.take_along_axis(left, f["who"][..., None], 2)[..., 0], nearest(s, f["pick"]) == f["who"]


def tree_hit(f, a):
    return branch(f["table"], f["depth"], a) == f["who"]


def match_hit(f, a):
    return nearest(gaps(f["table"], a), f["pick"]) == f["who"]


def diff(a, b):
    return band(a.astype(float) - b)


def pair(f, hard=.2, keep=4):
    a = answers(f, rates(hard)); (n1, h1), (n6, h6) = narrow(f, a, 1, keep), narrow(f, a, 6, keep)
    return {"first": band(h1), "last": band(h6), "last_minus_first": diff(h6, h1), "in_first": band(n1), "in_last": band(n6),
            "hit_when_in_first": share_band(h1, n1), "hit_when_in_last": share_band(h6, n6)}


def uneven(s=FIELD_SEED):
    """200種の枝分かれ（7段と8段がまざる）。難しい質問を1問目か8問目に置く"""
    g = make_field(s, kinds=200); x, y = tree_hit(g, answers(g, rates(.2, 0))), tree_hit(g, answers(g, rates(.2, 7)))
    q = lambda k: 100 * (.28 * (.8 if k == 0 else .95) * .95 ** 6 + .72 * .8 * .95 ** 7)
    return {"first": band(x), "last": band(y), "last_minus_first": diff(y, x), "first_formula": q(0), "last_formula": q(7)}


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in r] for r in rows])


def main():
    t0 = time.time(); f = make_field(); got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    a = answers(f, rates(.2)); y = tree_hit(f, a); m = match_hit(f, a); res = {k: narrow(f, a, k) for k in range(1, 7)}
    out["main"] = {**pair(f), "in_first_formula": 100 * .8 * .95 ** 3, "in_last_formula": 100 * .95 ** 4, "hit_though_dropped": int((res[6][1] & ~res[6][0]).sum() + (res[1][1] & ~res[1][0]).sum())}
    # 枝分かれだけで6問とも進める：順を入れかえて、残った種が同じになるかも確かめる
    six = {k: narrow(f, a, k, 6)[1] for k in (1, 6)}
    out["tree_only"] = {"first": band(six[1]), "last": band(six[6]), "last_minus_first": diff(six[6], six[1]), "same_as_branch": bool((six[1] == y).all()), "formula": 100 * .8 * .95 ** 5}
    out["match_all_12"] = {"hit": band(m), "minus_last": diff(m, res[6][1]), "minus_first": diff(m, res[1][1])}
    h0 = narrow(f, a, 6, ask_hard=False)[1]; out["last_without_hard"] = {"hit": band(h0), "minus_last": diff(h0, res[6][1])}
    out["place"] = {str(k): band(v[1]) for k, v in res.items()}
    out["hard_rate"] = {str(q): pair(f, q) for q in (.05, .1, .2, .3)}
    out["narrow_steps"] = {str(k): pair(f, .2, k) for k in (2, 3, 4, 5)}
    out["uneven_200"] = uneven()
    out["remake"] = []
    for s in REMAKE:
        g = make_field(s); b = answers(g, rates(.2)); p = pair(g); mm = match_hit(g, b)
        out["remake"].append({"seed": s, "first": p["first"], "last": p["last"], "last_minus_first": p["last_minus_first"], "hard_5%": pair(g, .05)["last_minus_first"],
                              "tree_only": diff(narrow(g, b, 6, 6)[1], narrow(g, b, 1, 6)[1]), "match_all_12": band(mm), "match_minus_last": diff(mm, narrow(g, b, 6)[1]),
                              "without_hard_minus_last": diff(narrow(g, b, 6, ask_hard=False)[1], narrow(g, b, 6)[1]), "uneven_200": uneven(s)["last_minus_first"]})
    json.dump(out, open(RES / "a3504_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "sweeps.csv", ["change", "value", "first_pct", "last_pct", "last_minus_first_pt", "low", "high"],
          [(n, k, v["first"][0], v["last"][0], *v["last_minus_first"]) for n in ("hard_rate", "narrow_steps") for k, v in out[n].items()])
    write(DATA / "tables.csv", ["table", "first", "last", "tree_only", "match_all_12"], [(i + 1, *map(float, r)) for i, r in enumerate(zip(*[v.mean(1) * 100 for v in (res[1][1], res[6][1], y, m)]))])

    err = lambda v: [[v[0] - v[1]], [v[2] - v[0]]]
    def bar(ax, x, v, w, c, fill=True, dy=1.6):
        ax.bar(x, v[0], w, color=c if fill else "white", edgecolor=c, lw=1.8, yerr=err(v), error_kw={"ecolor": INK, "lw": 1}); ax.text(x, v[2] + dy, f"{round_half_up(v[0], 2):.2f}%", ha="center", fontsize=9.5)
    # 図1：3つの引き方
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); M, T = out["main"], out["tree_only"]
    bar(ax, -.2, M["first"], .36, BLUE, False); bar(ax, .2, M["last"], .36, BLUE); bar(ax, .8, T["first"], .36, ORANGE, False); bar(ax, 1.2, T["last"], .36, ORANGE); bar(ax, 2, out["match_all_12"]["hit"], .36, BLUE)
    ax.set_xticks([0, 1, 2], ["4問で4種にしぼり\n残り8項目を照らす", "枝分かれを\n6問とも進める", "12項目を全部照らす\n（順は関わらない）"]); ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("名前が当たる割合（%）")
    ax.set_title("難しい質問を置く場所で変わるのは、しぼってから照らすとき")
    fig.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, lw=1.8, label="難しい質問が最初"), Patch(facecolor=BLUE, label="難しい質問が最後"), Patch(facecolor="white", edgecolor=ORANGE, lw=1.8, label="枝分かれだけ：最初"), Patch(facecolor=ORANGE, label="枝分かれだけ：最後")],
               loc="upper center", bbox_to_anchor=(.5, .0), ncol=4, fontsize=9, frameon=False)
    save(fig, "a3504_three_ways.png", SOURCE + "。難しい質問は間違い20%、ほかは5%", y=-.09)
    # 図2：何問目に置くか
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k in range(1, 7): bar(ax, k, out["place"][str(k)], .6, BLUE, k == 6)
    ax.patches[4].set_facecolor("white"); ax.axvline(4.5, color=INK, ls=":", lw=1); ax.text(2.5, 92, "しぼる4問に入る", ha="center", fontsize=10); ax.text(5.5, 92, "照らす側に回る", ha="center", fontsize=10)
    ax.set_xticks(range(1, 7), [f"{k}問目" for k in range(1, 7)]); ax.set_ylim(0, 100); ax.set_xlabel("難しい質問を置く場所"); ax.set_ylabel("名前が当たる割合（%）")
    ax.set_title("分かれ目は、始めの4問に入るかどうか"); fig.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, lw=1.8, label="1〜5問目に置く"), Patch(facecolor=BLUE, label="最後（6問目）に置く")], loc="upper center", bbox_to_anchor=(.5, -.01), ncol=2, fontsize=9, frameon=False)
    save(fig, "a3504_by_place.png", SOURCE + "。難しい質問は間違い20%、ほかは5%", y=-.1)
    # 図3：難しい質問の間違いの割合
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (q, v) in enumerate(out["hard_rate"].items()):
        bar(ax, i - .2, v["first"], .36, BLUE, False); bar(ax, i + .2, v["last"], .36, BLUE)
        lo = v["last_minus_first"]; ax.text(i, 101, f"差 {round_half_up(lo[0], 2):.2f}", ha="center", fontsize=10.5)
    ax.set_xticks(range(4), ["5%\n（ほかと同じ）", "10%", "20%\n（主な場）", "30%"]); ax.set_ylim(0, 109); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("難しい質問の答え間違いの割合"); ax.set_ylabel("名前が当たる割合（%）")
    ax.set_title("難しくなければ、置く場所の差はほとんどない"); fig.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, lw=1.8, label="最初に置く"), Patch(facecolor=BLUE, label="最後に置く")], loc="upper center", bbox_to_anchor=(.5, -.05), ncol=2, fontsize=9, frameon=False)
    save(fig, "a3504_by_hardness.png", SOURCE + "。差の単位はポイント", y=-.14)
    print("秒", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
