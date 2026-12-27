"""3834 差しこみ切り1回に、4つか5つの山へ配って重ねる手を足すとき、先に配るのと切ってから配るのとで、同じ絵の隣は何組違うか（札の切り混ぜ）

上から1枚ずつ順に配り、先に配った札が下になる。山を重ねる順はでたらめ。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (left_neighbours, same_picture, new_decks, rng_of, mean_band, diff_band, riffle, cut_many, deal_and_stack, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, RUNS, CARDS, RES, DATA, save, GREEN, BLUE, PURPLE, GRAY, INK)

NO = 3834
SRC = f"出典：作成者が置いた架空の絵札48枚（記事{NO}）。"
BOX = {"fc": "white", "ec": "none", "pad": .6}
RULES = {"1枚ずつ落とす（主な場）": {}, "平均2枚ずつかたまる": {"clump": 2}, "4対6に分ける": {"half": .4}, "半分は交互に落とす": {"neat": .5}}


def band(b, nd=4):
    """(値, 幅の下, 幅の上) を四捨五入"""
    return [round_half_up(v, nd) for v in b]


def dump(out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        w.writerows(list(r.values()) for r in rows)


def random_decks(part, runs=RUNS, n=CARDS):
    """でたらめな山"""
    return np.argsort(rng_of(NO, part).random((runs, n)), 1)


def both(seed, piles, cuts=1, mixed=True, **kw):
    """先に配ってから切った山と、切ってから配った山"""
    g = rng_of(seed, piles); a = cut_many(deal_and_stack(new_decks(), g, piles, mixed), g, riffle, cuts, **kw)
    g = rng_of(seed, 100 + piles); b = deal_and_stack(cut_many(new_decks(), g, riffle, cuts, **kw), g, piles, mixed)
    return a, b


def row(a, b, stat=same_picture):
    x, y = stat(a), stat(b); p, q, d = band(mean_band(x)), band(mean_band(y)), band(diff_band(y, x))
    return {"deal_first": p[0], "deal_first_low": p[1], "deal_first_high": p[2], "cut_first": q[0], "cut_first_low": q[1], "cut_first_high": q[2], "gap": d[0], "gap_low": d[1], "gap_high": d[2]}


def apart(d, k):
    """同じ絵の2枚が k 枚はなれている組の数の平均（k＝1 が隣）"""
    x = d // 4
    return float((x[:, k:] == x[:, :-k]).sum(1).mean())


def by_hand(piles, first, runs, part):
    """別の作り：1枚ずつ配り、1枚ずつ落とす"""
    g = rng_of(NO, part)

    def deal(d):
        q = [[] for _ in range(piles)]
        for i, x in enumerate(d):
            q[i % piles].insert(0, x)
        return sum((q[i] for i in g.permutation(piles)), [])

    def cut(d):
        c = g.binomial(48, .5); a, b = d[:c], d[c:]; o = []
        while a or b:
            s = a if g.random() * (len(a) + len(b)) < len(a) else b; o.append(s.pop(0))
        return o
    n = []
    for _ in range(runs):
        d = list(range(48)); d = cut(deal(d)) if first else deal(cut(d)); n.append(sum(x // 4 == y // 4 for x, y in zip(d, d[1:])))
    return np.array(n)


def main():
    rand = 47 * 3 / 47; piles = []
    main_decks = {}
    for p in range(2, 13):
        a, b = both(NO, p); main_decks[p] = (a, b) if p in (4, 5) else None
        only = same_picture(deal_and_stack(new_decks(), rng_of(NO, 200 + p), p))
        piles.append({"piles": p, **row(a, b), "deal_only": round_half_up(only.mean(), 4)})
    out = {"random_deck_formula": rand, "start": 36, "cut_only": band(mean_band(same_picture(riffle(new_decks(), rng_of(NO, 300))))), "main": [r for r in piles if r["piles"] in (4, 5)]}
    re = []
    for j in range(1, 6):
        for p in (2, 4, 5, 8, 9):
            a, b = both(NO * 100 + j, p); r = row(a, b); re.append({"seed": NO * 100 + j, "piles": p, **{k: r[k] for k in ("deal_first", "cut_first", "gap")}})
    out["remake"] = [{"piles": p, **{f"{k}_{n}": f(r[k] for r in re if r["piles"] == p) for k in ("deal_first", "cut_first", "gap") for n, f in (("min", min), ("max", max))}} for p in (2, 4, 5, 8, 9)]
    rules = [{"rule": n, "piles": p, **row(*(main_decks[p] if not kw else both(NO, p, **kw)))} for n, kw in RULES.items() for p in (4, 5)]
    cuts = [{"cuts": k, "piles": p, **row(*(main_decks[p] if k == 1 else both(NO, p, k)))} for p in (4, 5) for k in range(1, 8)]
    cut_only = [{"cuts": k, "same_picture": band(mean_band(same_picture(cut_many(new_decks(), rng_of(NO, 310 + k), riffle, k))))[0]} for k in range(1, 8)]
    clump_cut = band(mean_band(same_picture(riffle(new_decks(), rng_of(NO, 320), clump=2))))
    out |= {"cut_only_clump2": clump_cut, "stack_in_order": [{"piles": p, **row(*both(NO, p, mixed=False))} for p in (4, 5)],
            "number_neighbours": [{"piles": p, **row(*main_decks[p], left_neighbours)} for p in (4, 5)]}
    far, tot = [], []
    for p in (4, 5):
        for k in (1, 2, 3):
            a, b = main_decks[p] if k == 1 else both(NO, p, k)
            r = [{"piles": p, "cuts": k, "apart": g, "deal_first": round_half_up(apart(a, g), 4), "cut_first": round_half_up(apart(b, g), 4), "random_formula": round_half_up((48 - g) * 3 / 47, 4)} for g in range(1, 48)]
            far += r; tot.append({"piles": p, "cuts": k, **{f"off_{w}": round_half_up(sum(abs(x[w] - x["random_formula"]) for x in r) / 2, 4) for w in ("deal_first", "cut_first")},
                                  **{f"sum_8_14_{w}": round_half_up(sum(x[w] for x in r[7:14]), 4) for w in ("deal_first", "cut_first", "random_formula")}})
    r = np.argsort(rng_of(NO, 9).random((RUNS, 48)), 1)
    out["random_counted"] = band(mean_band(same_picture(r))); out["random_off_counted"] = round_half_up(sum(abs(apart(r, g) - (48 - g) * 3 / 47) for g in range(1, 48)) / 2, 4)
    out["other_way_3000"] = [{"piles": p, "order": n, "same_picture": band(mean_band(by_hand(p, f, 3000, 900 + 10 * p + f)))} for p in (4, 5) for n, f in (("先に配る", True), ("切ってから配る", False))]
    out |= {"piles": piles, "rules": rules, "cuts": cuts, "cut_only_by_cuts": cut_only, "apart_total": tot}
    dump(out)
    wcsv(RES / "piles.csv", piles); wcsv(RES / "rules.csv", rules); wcsv(RES / "cuts.csv", cuts); wcsv(RES / "remake.csv", re); wcsv(DATA / "same_picture_apart.csv", far)

    from matplotlib.lines import Line2D
    # ---- 図1：山の数 ----
    fig, ax = plt.subplots(figsize=(10, 4.6)); x = np.arange(len(piles))
    ax.bar(x - .2, [r["deal_first"] for r in piles], .38, color=GREEN, ec=GREEN, label="先に配ってから切る"); ax.bar(x + .2, [r["cut_first"] for r in piles], .38, color="white", ec=GREEN, lw=1.4, label="切ってから配る")
    for i, r in enumerate(piles):
        ax.text(i - .2, r["deal_first"] + .2, f'{r["deal_first"]:.1f}', ha="center", fontsize=8.5, bbox=BOX, zorder=4); ax.text(i + .2, r["cut_first"] + .2, f'{r["cut_first"]:.1f}', ha="center", fontsize=8.5, bbox=BOX, zorder=4)
    ax.axhline(3, color=INK, ls=":", lw=1.2, label="でたらめな山の平均 3組（式）")
    ax.set_xticks(x); ax.set_xticklabels([f'{r["piles"]}つ' for r in piles]); ax.set_xlabel("配る山の数"); ax.set_ylabel("同じ絵の隣の平均（組）"); ax.legend(frameon=False, fontsize=10)
    ax.set_title("配るのが先か、切るのが先か（差しこみ切り1回）")
    save(fig, f"a{NO}_piles.png", SRC + "20,000回の平均")

    # ---- 図2：同じ絵が何枚はなれているか ----
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)
    for ax, p in zip(axs, (4, 5)):
        r = [v for v in far if v["piles"] == p and v["cuts"] == 1 and v["apart"] <= 24]; g = [v["apart"] for v in r]
        ax.plot(g, [v["deal_first"] for v in r], color=GREEN, marker="o", ms=5, lw=1.4, label="先に配ってから切る"); ax.plot(g, [v["cut_first"] for v in r], color=GREEN, marker="o", mfc="white", ms=5, lw=1.4, label="切ってから配る")
        ax.plot(g, [v["random_formula"] for v in r], color=INK, ls=":", lw=1.3, label="でたらめな山（式）"); ax.set_title(f"{p}つの山", fontsize=12); ax.set_xlabel("同じ絵の2枚が何枚はなれているか（1が隣）"); ax.set_xticks([1, 4, 8, 12, 16, 20, 24]); ax.set_ylim(0, None)
    axs[0].set_ylabel("組の数の平均（組）"); axs[0].legend(frameon=False, fontsize=10); fig.subplots_adjust(wspace=.07, top=.82); fig.suptitle("隣が少なくても、並びの形はでたらめな山と違う", y=.96)
    save(fig, f"a{NO}_apart.png", SRC + "差しこみ切り1回、20,000回の平均", y=-.03)

    # ---- 図3：切る回数と、かたまり ----
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.5), gridspec_kw={"wspace": .22})
    ax = axs[0]
    for p, mk in ((4, "o"), (5, "s")):
        r = [v for v in cuts if v["piles"] == p]
        ax.plot([v["cuts"] for v in r], [v["deal_first"] for v in r], color=GREEN, marker=mk, lw=1.4, label=f"{p}つ：先に配る"); ax.plot([v["cuts"] for v in r], [v["cut_first"] for v in r], color=GREEN, marker=mk, mfc="white", lw=1.4, ls="--", label=f"{p}つ：切ってから配る")
    ax.axhline(3, color=INK, ls=":", lw=1.2, label="でたらめな山 3組（式）"); ax.set_ylim(0, 10); ax.set_xlabel("差しこみ切りの回数（回）"); ax.set_ylabel("同じ絵の隣の平均（組）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("切る回数を増やす", fontsize=12)
    ax = axs[1]; w = 0
    for i, n in enumerate(RULES):
        for j, p in enumerate((4, 5)):
            v = next(v for v in rules if v["rule"] == n and v["piles"] == p); c = GREEN if i == 0 else PURPLE if "かたまる" in n else GRAY; q = i * 2 + j * .9
            ax.bar(q - .18, v["deal_first"], .34, color=c, ec=c); ax.bar(q + .18, v["cut_first"], .34, color="white", ec=c, lw=1.4); ax.text(q, -.3, f"{p}つ", ha="center", va="top", fontsize=9)
            ax.text(q - .18, v["deal_first"] + .15, f'{v["deal_first"]:.1f}', ha="center", fontsize=8, bbox=BOX, zorder=4); ax.text(q + .18, v["cut_first"] + .15, f'{v["cut_first"]:.1f}', ha="center", fontsize=8, bbox=BOX, zorder=4)
    ax.axhline(3, color=INK, ls=":", lw=1.2); ax.set_xticks([i * 2 + .45 for i in range(4)]); ax.set_xticklabels(["1枚ずつ落とす\n（主な場）", "平均2枚ずつ\nかたまる", "4対6に\n分ける", "半分は交互に\n落とす"], fontsize=9.5); ax.tick_params(axis="x", length=0, pad=22)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=INK, ec=INK, label="先に配ってから切る"), Patch(fc="white", ec=INK, label="切ってから配る"), Line2D([], [], color=INK, ls=":", label="でたらめな山")], frameon=False, fontsize=9, loc="upper left"); ax.set_ylim(0, 14); ax.set_title("札の落とし方を変える（1回切る）", fontsize=12)
    save(fig, f"a{NO}_cuts_and_rules.png", SRC + "20,000回の平均", y=-.08)


if __name__ == "__main__":
    main()
