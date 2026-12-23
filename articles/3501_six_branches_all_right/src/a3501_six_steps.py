"""3501 1問の答え間違いが5%のとき、6段の枝分かれを全部正しく進んで名前が当たるのは何%で、間違いが10%になると何%に下がるのか？（図鑑の引き方）

当たる割合は掛け算の式（1−間違いの割合）の6乗で決まる。ここでは、表400枚×250回で数えた値が式と合うかと、
間違いやすさが人や質問で違うときに式からどう外れるかを数える。場の種 3501、作り直しは 350101〜350105。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import *

NO = 3501
REMAKE = [350101, 350102, 350103, 350104, 350105]
SOURCE = "出典：作成者が置いた架空の場（乱数の種 3501。表400枚×250回）"


def hits(f, a):
    return branch(f["table"], f["depth"], a) == f["who"]


def power(p, n=6):
    return 100 * (1 - p) ** n


def person_mix(f, seed, lo, hi):
    """人（回）ごとに、間違いの割合が lo の人と hi の人が半分ずつ"""
    g = np.random.default_rng([seed, 4]).random((TABLES, ASKS))
    return hits(f, truth(f) ^ (f["miss"] < np.where(g < .5, lo, hi)[..., None]))


def item_mix(f, lo, hi):
    """質問ごとに、1・3・5問目は lo、2・4・6問目は hi"""
    r = np.zeros(ITEMS_MAX); r[0:6:2] = lo; r[1:6:2] = hi
    return hits(f, answers(f, r))


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in r] for r in rows])


def main():
    t0 = time.time(); f = make_field(); got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    by = {p: hits(f, answers(f, p)) for p in (.02, .05, .1, .2)}
    out["rates"] = {str(p): {"formula": power(p), "count": band(h)} for p, h in by.items()}
    # 何問目まで正しい道にいるか
    steps = []
    for p in (.05, .1):
        ok = np.logical_and.accumulate(answers(f, p)[..., :6] == truth(f)[..., :6], axis=-1)
        steps += [(p, k + 1, power(p, k + 1), *band(ok[..., k])) for k in range(6)]
    out["steps"] = [dict(zip(("rate", "step", "formula", "count", "low", "high"), s)) for s in steps]
    # 種の数
    out["kinds"] = {}
    for k in (16, 64, 200):
        g = f if k == 64 else make_field(kinds=k)
        n = {16: ((1, 4),), 64: ((1, 6),), 200: ((.28, 7), (.72, 8))}[k]
        out["kinds"][str(k)] = {str(p): {"formula": sum(w * power(p, s) for w, s in n), "count": band(hits(g, answers(g, p)))} for p in (.05, .1)}
    # 間違いやすさが違うとき（平均は同じ）
    out["mix"] = {}
    for hi in (.1, .2):
        m = hi / 2
        out["mix"][str(m)] = {"same_formula": power(m), "same": band(by[m]),
                              "person_formula": 50 + power(hi) / 2, "person": band(person_mix(f, NO, 0, hi)),
                              "item_formula": power(hi, 3), "item": band(item_mix(f, 0, hi)),
                              "person_minus_same": band(person_mix(f, NO, 0, hi).astype(float) - by[m]),
                              "item_minus_same": band(item_mix(f, 0, hi).astype(float) - by[m])}
    # 外れた人の間違いの数
    out["missed_by_mistakes"] = {}
    for p in (.05, .1):
        n = (answers(f, p) != truth(f))[..., :6].sum(-1); bad = ~by[p]
        out["missed_by_mistakes"][str(p)] = {"one_formula": 100 * 6 * p * (1 - p) ** 5 / (1 - (1 - p) ** 6),
                                              "one": share_band(n == 1, bad), "two": share_band(n == 2, bad), "three_or_more": share_band(n >= 3, bad),
                                              "hit_with_mistake": int((by[p] & (n > 0)).sum())}
    out["remake"] = []
    for s in REMAKE:
        g = make_field(s)
        out["remake"].append({"seed": s, "5%": band(hits(g, answers(g, .05))), "10%": band(hits(g, answers(g, .1))),
                              "person_mix_5%": band(person_mix(g, s, 0, .1)), "person_mix_10%": band(person_mix(g, s, 0, .2)),
                              "item_mix_5%": band(item_mix(g, 0, .1)), "item_mix_10%": band(item_mix(g, 0, .2))})
    json.dump(out, open(RES / "a3501_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "steps.csv", ["miss_rate", "step", "formula_pct", "count_pct", "low", "high"], steps)
    write(DATA / "tables.csv", ["table", "hit_pct_miss5", "hit_pct_miss10"],
          [(i + 1, float(a), float(b)) for i, (a, b) in enumerate(zip(by[.05].mean(1) * 100, by[.1].mean(1) * 100))])

    bar = lambda ax, x, v, w, color=ORANGE, **k: ax.bar(x, v[0], w, color=color, edgecolor=INK if k.get("hatch") else color, lw=.6,
                                                         yerr=[[v[0] - v[1]], [v[2] - v[0]]], error_kw={"ecolor": INK, "lw": 1}, **k)
    two = [Patch(facecolor=ORANGE, label="数えた値：間違い5%"), Patch(facecolor=ORANGE, edgecolor=INK, hatch="//", label="数えた値：間違い10%")]
    # 図1：何問目まで正しい道にいるか
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for i, p in enumerate((.05, .1)):
        for r in [s for s in steps if s[0] == p]:
            x = r[1] + (-.2 if i == 0 else .2); bar(ax, x, r[3:], .38, **({"hatch": "//"} if i else {}))
            ax.text(x, r[3] + 1.5, f"{round_half_up(r[3], 1)}", ha="center", fontsize=8.5)
    ax.set_xticks(range(1, 7), [f"{k}問目まで" for k in range(1, 7)]); ax.set_ylim(0, 112); ax.set_ylabel("正しい道に残っている割合（%）")
    ax.set_title("1問進むごとに、正しい道に残る割合は掛け算で減る"); fig.legend(handles=two, loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, fontsize=9, frameon=False)
    save(fig, "a3501_steps.png", SOURCE, y=-.08)
    # 図2：間違いやすさが違うとき
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    for ax, m, hi in zip(axes, ("0.05", "0.1"), (10, 20)):
        o = out["mix"][m]
        for x, key in enumerate(("item", "same", "person")):
            bar(ax, x, o[key], .58, **({"hatch": "//"} if m == "0.1" else {}))
            ax.plot([x - .4, x + .4], [o[key + "_formula"]] * 2, color=GRAY, lw=2.2, zorder=4)
            ax.text(x, o[key][0] + 2.2, f"{round_half_up(o[key][0], 2)}%", ha="center", fontsize=10)
        ax.set_xticks(range(3), [f"質問で違う\n（0%と{hi}%が\n3問ずつ）", f"どれも同じ\n（{hi // 2}%）", f"人で違う\n（0%と{hi}%の人が\n半分ずつ）"], fontsize=9.5)
        ax.set_title(f"間違いの平均はどれも{hi // 2}%"); ax.set_ylim(0, 92)
    axes[0].set_ylabel("名前が当たる割合（%）")
    fig.legend(handles=[Patch(facecolor=ORANGE, label="数えた値：間違いの平均5%"), Patch(facecolor=ORANGE, edgecolor=INK, hatch="//", label="数えた値：間違いの平均10%"), Line2D([], [], color=GRAY, lw=2.2, label="式の値")],
               loc="upper center", bbox_to_anchor=(.5, 1.06), ncol=3, fontsize=9, frameon=False)
    save(fig, "a3501_uneven.png", SOURCE, y=-.06)
    # 図3：間違いの割合と段の数
    fig, ax = plt.subplots(figsize=(8, 4.4)); q = np.linspace(0, .25, 101)
    for n, ls in ((4, ":"), (6, "-"), (8, "--")):
        ax.plot(q * 100, power(q, n), color=GRAY, ls=ls, lw=1.8, label=f"式：{n}段")
    for p, o in out["rates"].items():
        c = o["count"]; ax.errorbar(float(p) * 100, c[0], [[c[0] - c[1]], [c[2] - c[0]]], fmt="o", color=ORANGE, ecolor=INK, ms=8, label="数えた値：6段（64種）" if p == "0.02" else None, zorder=4)
        ax.annotate(f"{round_half_up(c[0], 1)}%", (float(p) * 100, c[0]), xytext=(10, 6), textcoords="offset points", fontsize=9.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": .5})
    ax.set_xlim(0, 25); ax.set_ylim(0, 103); ax.set_xlabel("1問の答え間違いの割合（%）"); ax.set_ylabel("名前が当たる割合（%）")
    ax.set_title("数えた値は6段の式の線に乗る"); ax.legend(fontsize=9)
    save(fig, "a3501_rates.png", SOURCE)
    print("秒", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
