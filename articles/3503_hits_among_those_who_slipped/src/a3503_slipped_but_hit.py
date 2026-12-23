"""3503 全部照らす引き方で、特徴の項目を8・12・24と増やすと、答えを1つ以上間違える人は増えるのに、その人たちのうち名前が当たるのは何%ずつになるのか？（図鑑の引き方）

項目の数を変え、1つ以上間違えた人だけを取り出して、名前が当たった割合を数える。足した項目の答えが雑な場と、
足した項目が始めの項目の写しの場も数える。場の種 3501、作り直しは 350101〜350105。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

REMAKE = [350101, 350102, 350103, 350104, 350105]
SOURCE = "出典：作成者が置いた架空の場（乱数の種 3501。表400枚×250回）"
MAIN = (8, 12, 24)
LOOK = {"one": {"facecolor": BLUE, "edgecolor": BLUE}, "two": {"facecolor": "white", "edgecolor": BLUE, "hatch": "...."}, "three_or_more": {"facecolor": "white", "edgecolor": BLUE}}


def match_hit(f, a, items):
    return nearest(gaps(f["table"], a, items), f["pick"]) == f["who"]


def look(f, a, items):
    w = (a != truth(f))[..., :items]; slip = w.any(-1); h = match_hit(f, a, items)
    return {"slipped": band(slip), "hit_among_slipped": share_band(h, slip), "all": band(h), "slipped_and_hit": band(slip & h)}, w.sum(-1), h


def later(rate):
    """始めの8項目は5%、9項目目から先は rate"""
    r = np.full(ITEMS_MAX, .05); r[8:] = rate; return r


def copied(f):
    """7項目目から先を、始めの6項目の写しにした場（7は1、8は2…の写し）"""
    t = f["table"].copy()
    for j in range(6, ITEMS_MAX): t[:, :, j] = t[:, :, j % 6]
    return dict(f, table=t)


def examples(f):
    c = copied(f)
    return {"later_30%": {str(k): look(f, answers(f, later(.3)), k)[0] for k in MAIN}, "later_40%": {str(k): look(f, answers(f, later(.4)), k)[0] for k in MAIN},
            "copies": {str(k): look(c, answers(c), k)[0] for k in MAIN}}


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in r] for r in rows])


def main():
    t0 = time.time(); f = make_field(); got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "items": {}, "by_mistakes": {}}
    per = []
    for p in (.05, .1):
        a = answers(f, p); o = out["items"][str(p)] = {}; b = out["by_mistakes"][str(p)] = {}
        for k in (6, 8, 10, 12, 16, 24):
            r, n, h = look(f, a, k); o[str(k)] = {"slipped_formula": 100 * (1 - (1 - p) ** k), **r}
            if k in MAIN:
                b[str(k)] = {"one": share_band(h, n == 1), "two": share_band(h, n == 2), "three_or_more": share_band(h, n >= 3),
                             "one_of_slipped": share_band(n == 1, n > 0), "none_hit": share_band(h, n == 0)}
                if p == .05: per += [(n > 0).sum(1), ((n > 0) & h).sum(1)]
    out["examples"] = examples(f)
    out["remake"] = []
    for s in REMAKE:
        g = make_field(s)
        out["remake"].append({"seed": s, **{str(p): {str(k): look(g, answers(g, p), k)[0] for k in MAIN} for p in (.05, .1)}, **examples(g)})
    json.dump(out, open(RES / "a3503_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "by_items.csv", ["miss_rate", "items", "slipped_formula_pct", "slipped_pct", "hit_among_slipped_pct", "low", "high", "all_pct"],
          [(p, int(k), v["slipped_formula"], v["slipped"][0], *v["hit_among_slipped"], v["all"][0]) for p, o in out["items"].items() for k, v in o.items()])
    write(RES / "examples.csv", ["place", "items", "slipped_pct", "hit_among_slipped_pct", "low", "high", "all_pct"],
          [(n, int(k), v["slipped"][0], *v["hit_among_slipped"], v["all"][0]) for n, o in out["examples"].items() for k, v in o.items()])
    write(DATA / "tables.csv", ["table", "slipped_8", "hit_8", "slipped_12", "hit_12", "slipped_24", "hit_24"], [(i + 1, *map(int, r)) for i, r in enumerate(zip(*per))])

    err = lambda v: [[v[0] - v[1]], [v[2] - v[0]]]
    # 図1：間違えた人と、そのうち当たった人
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    for ax, p, name in zip(axes, ("0.05", "0.1"), ("5%", "10%")):
        ht = "//" if name == "10%" else None
        for i, k in enumerate(MAIN):
            v = out["items"][p][str(k)]; s, h, q = v["slipped"][0], v["slipped_and_hit"][0], v["hit_among_slipped"][0]
            ax.bar(i, s, .6, color=LIGHT, edgecolor=INK, lw=.7); ax.bar(i, h, .6, color=BLUE, edgecolor=INK, lw=.7, hatch=ht)
            ax.text(i, s + 1.8, f"間違えた人 {round_half_up(s, 1)}%\nうち当たり {round_half_up(q, 1)}%", ha="center", fontsize=9.5)
        ax.set_xticks(range(3), [f"{k}項目" for k in MAIN]); ax.set_xlim(-.72, 2.62); ax.set_title(f"答え間違い{name}")
    axes[0].set_ylim(0, 112); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("引いた人の全体に占める割合（%）")
    fig.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, label="1つ以上間違えて、外れた人"), Patch(facecolor=BLUE, edgecolor=INK, label="1つ以上間違えたのに、当たった人（10%は斜線）")],
               loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, fontsize=9, frameon=False)
    save(fig, "a3503_slipped_and_hit.png", SOURCE, y=-.08)
    # 図2：間違いの数ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for i, k in enumerate(MAIN):
        b = out["by_mistakes"]["0.05"][str(k)]
        for d, key in ((-.27, "one"), (0, "two"), (.27, "three_or_more")):
            v = b[key]; ax.bar(i + d, v[0], .25, **LOOK[key], lw=1.4, yerr=err(v), error_kw={"ecolor": INK, "lw": 1})
            ax.text(i + d, max(v[2], v[0]) + 1.5, f"{round_half_up(v[0], 2)}", ha="center", fontsize=9)
    ax.set_xticks(range(3), [f"{k}項目" for k in MAIN]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("名前が当たる割合（%）")
    ax.set_title("間違いが2つでも、12項目なら半分あまり、24項目ならほぼ当たる"); ax.legend(handles=[Patch(**LOOK[a], label=n) for a, n in (("one", "間違い1つ"), ("two", "間違い2つ"), ("three_or_more", "間違い3つ以上"))], loc="upper left", fontsize=9)
    save(fig, "a3503_by_mistakes.png", SOURCE + "。答え間違い5%")
    # 図3：増やしても当たらない例
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    lines = [("主な場（どの項目も5%）", out["items"]["0.05"], "o", "-", BLUE), ("9項目目から間違い30%", out["examples"]["later_30%"], "s", "--", BLUE),
             ("9項目目から間違い40%", out["examples"]["later_40%"], "^", ":", BLUE), ("7項目目から先が写し", out["examples"]["copies"], "D", "-.", INK)]
    for ax, key, name in zip(axes, ("hit_among_slipped", "all"), ("1つ以上間違えた人のうちの当たり", "全体の当たり")):
        for lab, o, mk, ls, c in lines:
            v = np.array([o[str(k)][key] for k in MAIN]); ax.errorbar(MAIN, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, marker=mk, ls=ls, ms=7, lw=1.8, mfc="white" if mk != "o" else c, label=lab)
        ax.set_xticks(MAIN); ax.set_xlabel("照らす項目の数"); ax.set_title(name); ax.set_ylim(0, 105)
    axes[0].set_ylabel("名前が当たる割合（%）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, -.01), ncol=4, fontsize=9, frameon=False)
    save(fig, "a3503_not_always_up.png", SOURCE, y=-.1)
    print("秒", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
