"""3502 答え間違い5%と10%で、12項目を全部照らしていちばん近い種を選ぶ引き方は、6段の枝分かれより当たりが何ポイント高いのか？（図鑑の引き方）

同じ人の同じ答えを2つの引き方に渡し、当たりの差を表ごとに平均する。照らす項目の数・照らす側だけの間違い・
足した6項目だけの間違いを変えて、差が消える所と逆になる所を数える。場の種 3501、作り直しは 350101〜350105。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

REMAKE = [350101, 350102, 350103, 350104, 350105]
SOURCE = "出典：作成者が置いた架空の場（乱数の種 3501。表400枚×250回）"


def tree_hit(f, a):
    return branch(f["table"], f["depth"], a) == f["who"]


def match_hit(f, a, items=ITEMS):
    return nearest(gaps(f["table"], a, items), f["pick"]) == f["who"]


def diff(a, b):
    return band(a.astype(float) - b)


def extra(rate):
    """始めの6項目は5%、足した6項目だけ rate"""
    r = np.full(ITEMS_MAX, .05); r[6:] = rate; return r


def examples(f):
    """5%の枝分かれと比べる、差が縮む・逆になる例"""
    y = tree_hit(f, answers(f)); o = {}
    for k in (7, 8): o[f"items_{k}"] = diff(match_hit(f, answers(f), k), y)
    for q in (.1, .12): o[f"match_miss_{q}"] = diff(match_hit(f, answers(f, q)), y)
    for q in (.2, .3): o[f"extra_miss_{q}"] = diff(match_hit(f, answers(f, extra(q))), y)
    return o


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in r] for r in rows])


def main():
    t0 = time.time(); f = make_field(); got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "rates": {}, "items": {}}
    keep = {}
    for p in (.02, .05, .1, .15, .2, .3):
        a = answers(f, p); x, y = match_hit(f, a), tree_hit(f, a); keep[p] = x, y
        out["rates"][str(p)] = {"match": band(x), "tree": band(y), "tree_formula": 100 * (1 - p) ** 6, "diff": diff(x, y)}
    x, y = keep[.05]
    out["pairs_5%"] = {"both": band(x & y), "match_only": band(x & ~y), "tree_only": band(~x & y), "neither": band(~x & ~y)}
    for p in (.05, .1):
        a = answers(f, p); out["items"][str(p)] = {str(k): diff(match_hit(f, a, k), keep[p][1]) for k in range(6, 13)}
    out["six_items_same_answer"] = bool((nearest(gaps(f["table"], answers(f), 6), f["pick"]) == branch(f["table"], f["depth"], answers(f))).all())
    out["examples"] = examples(f)
    g = make_field(plan="free"); out["free_table"] = {str(p): band(match_hit(g, answers(g, p))) for p in (.05, .1)}
    out["remake"] = []
    for s in REMAKE:
        g = make_field(s)
        out["remake"].append({"seed": s, **{f"{int(p * 100)}%": diff(match_hit(g, answers(g, p)), tree_hit(g, answers(g, p))) for p in (.05, .1)}, **examples(g)})
    json.dump(out, open(RES / "a3502_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "by_items.csv", ["miss_rate", "items", "match_minus_tree_pt", "low", "high"],
          [(p, int(k), *v) for p, o in out["items"].items() for k, v in o.items()])
    write(RES / "by_rate.csv", ["miss_rate", "match_pct", "tree_pct", "diff_pt", "low", "high"],
          [(p, o["match"][0], o["tree"][0], *o["diff"]) for p, o in out["rates"].items()])
    m = [v.mean(1) * 100 for v in (*keep[.05], *keep[.1])]
    write(DATA / "tables.csv", ["table", "match_miss5", "tree_miss5", "match_miss10", "tree_miss10"], [(i + 1, *map(float, r)) for i, r in enumerate(zip(*m))])

    err = lambda v: [[v[0] - v[1]], [v[2] - v[0]]]
    # 図1：2つの引き方の当たり
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for i, p in enumerate(("0.05", "0.1")):
        o = out["rates"][p]
        for d, key, c in ((-.2, "tree", ORANGE), (.2, "match", BLUE)):
            v = o[key]; ax.bar(i + d, v[0], .36, color=c, edgecolor=INK if i else c, lw=.6, hatch="//" if i else None, yerr=err(v), error_kw={"ecolor": INK, "lw": 1})
            ax.text(i + d, v[0] + 1.8, f"{round_half_up(v[0], 2)}%", ha="center", fontsize=10)
        ax.text(i, 104, f"差 {round_half_up(o['diff'][0], 2)}ポイント", ha="center", fontsize=11)
    ax.set_xticks([0, 1], ["1問の答え間違い 5%", "1問の答え間違い 10%"]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("名前が当たる割合（%）")
    ax.set_title("同じ人の答えを、2つの引き方で引く")
    fig.legend(handles=[Patch(facecolor=ORANGE, label="6段の枝分かれ（6問）"), Patch(facecolor=BLUE, label="全部照らす（12問）"), Patch(facecolor="white", edgecolor=INK, hatch="//", label="間違い10%")],
               loc="upper center", bbox_to_anchor=(.5, .02), ncol=3, fontsize=9, frameon=False)
    save(fig, "a3502_two_ways.png", SOURCE, y=-.08)
    # 図2：照らす項目の数
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, p, name in zip(axes, ("0.05", "0.1"), ("5%", "10%")):
        for k, v in out["items"][p].items():
            ax.bar(int(k), v[0], .62, color=BLUE, edgecolor=INK if name == "10%" else BLUE, lw=.6, hatch="//" if name == "10%" else None, yerr=err(v), error_kw={"ecolor": INK, "lw": 1})
            ax.text(int(k), v[0] + .7, f"{round_half_up(v[0], 2)}", ha="center", fontsize=9)
        ax.axhline(0, color=INK, ls=":", lw=1); ax.set_xticks(range(6, 13)); ax.set_xlabel("照らす項目の数"); ax.set_title(f"答え間違い{name}")
    axes[0].set_ylim(0, 26); axes[0].set_ylabel("枝分かれより高い分（ポイント）")
    fig.suptitle("項目が6つ・7つでは、照らしても枝分かれとほとんど変わらない", y=1.02, fontsize=13)
    axes[0].legend(handles=[Patch(facecolor=BLUE, label="全部照らす − 枝分かれ")], loc="upper left", fontsize=9)
    save(fig, "a3502_by_items.png", SOURCE)
    # 図3：差が縮む・逆になる例
    e = out["examples"]
    rows = [("主な場：12項目とも間違い5%", out["rates"]["0.05"]["diff"]), ("照らす側だけ間違い10%", e["match_miss_0.1"]), ("照らす側だけ間違い12%", e["match_miss_0.12"]),
            ("足した6項目だけ間違い20%", e["extra_miss_0.2"]), ("足した6項目だけ間違い30%", e["extra_miss_0.3"])]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for i, (n, v) in enumerate(rows):
        ax.barh(i, v[0], .58, color=BLUE if v[0] > 0 else ORANGE, xerr=err(v), error_kw={"ecolor": INK, "lw": 1})
        ax.text(v[0] + (.8 if v[0] > 0 else -.8), i, f"{round_half_up(v[0], 2):+}".replace("-", "−"), va="center", ha="left" if v[0] > 0 else "right", fontsize=10)
    ax.axvline(0, color=INK, ls=":", lw=1); ax.set_yticks(range(5), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(-26, 24)
    ax.set_xlabel("全部照らす − 枝分かれ（ポイント）。枝分かれは間違い5%のまま"); ax.set_title("照らす側の答えが雑になると、差は縮み、逆にもなる")
    ax.legend(handles=[Patch(facecolor=BLUE, label="照らす方が高い"), Patch(facecolor=ORANGE, label="枝分かれの方が高い")], loc="lower right", fontsize=9)
    save(fig, "a3502_reversed.png", SOURCE, y=-.06)
    print("秒", round(time.time() - t0, 1), out["field_check"]["all_equal"], out["six_items_same_answer"])


if __name__ == "__main__":
    main()
