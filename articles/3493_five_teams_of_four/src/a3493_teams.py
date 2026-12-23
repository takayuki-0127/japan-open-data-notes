"""3493 20人を4人ずつの5班に分け、班の数が最初に言った1人の見当へ半分寄るとき、5つの数の真ん中の値の外れは、20人が別々に言ったときの何倍なのか？（みんなの見当）

班の数＝半分は4人の見当の真ん中の値、半分は班の1人の見当。最後に班の数の真ん中の値を取る。
寄る相手・寄る割合・班の人数・1人目の散らばりを替えた場と、作り直し5通りも比べる。場面の乱数は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_noise, guesses, average, middle, miss, middle_miss_by_rule, mean_band, ratio_band, field_check, rounded, round_half_up,
                    save, FIELD_EXPECTED, SPREAD, RES, DATA, BLUE, PURPLE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3493。乱数の種 3489）"
REMAKE = [348901, 348902, 348903, 348904, 348905]


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (bool, np.bool_)):
        return bool(z)
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def wide(bands):
    """作り直し5通りの値の、いちばん小さいものと大きいもの"""
    v = [b[0] if isinstance(b, (tuple, list)) else b for b in bands]
    return [min(v), max(v)]


def bar(ax, x, b, face, edge=None, hatch=None, width=0.6, unit="", nd=2, up=0.0):
    """棒と平均の確かさの幅と値"""
    ax.bar(x, b[0], width, color=face, edgecolor=edge or face, linewidth=1.4, hatch=hatch)
    ax.errorbar(x, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
    ax.text(x, b[2] + up, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def mm(g):
    """真ん中の値の外れ［回］"""
    return miss(middle(g))


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

def teams(g, share, size=4, who="first"):
    """班の数［班×回］＝(1−share)×班の真ん中の値＋share×班の1人の見当"""
    n, runs = g.shape; t = g.reshape(n // size, size, runs)
    one = {"first": lambda: t[:, 0], "big": lambda: t.max(1), "small": lambda: t.min(1)}[who]()
    return (1 - share) * np.median(t, 1) + share * one


def first_spread(own, times, size=4):
    """班の1人目だけ散らばりを times 倍にした20人の見当"""
    return guesses(own[:20], spread=np.where(np.arange(20) % size == 0, SPREAD * times, SPREAD)[:, None])


def compare(g, *a, **k):
    """班の数の真ん中の値の外れ、別々に言ったときの何倍か、何％高く出るか"""
    t = teams(g, *a, **k); v = mm(t)
    return {"miss": mean_band(v), "times": ratio_band(v, mm(g)), "above": mean_band(100 * (middle(t) - 1))}


def core(own):
    """主な答えと逆の例"""
    g = guesses(own[:20])
    r = {"alone": mean_band(mm(g)), "split_only": compare(g, 0), "first": compare(g, .5), "small": compare(g, .5, who="small"), "big": compare(g, .5, who="big")}
    for q in (.3, .5):
        h = first_spread(own, q); r["first_spread_%g" % q] = dict(compare(h, .5), alone=mean_band(mm(h)))
    a, b = miss(average(teams(g, .5))), miss(average(g))
    r["average_at_end"] = {"teams": mean_band(a), "alone": mean_band(b), "times": ratio_band(a, b), "above_teams": mean_band(100 * (average(teams(g, .5)) - 1)), "above_alone": mean_band(100 * (average(g) - 1))}
    return r


def main():
    out = {"field_check": check_field()}
    own, both = make_noise(); g = guesses(own[:20]); c = core(own); out["main"] = c

    # 互いに関わりのない何人分か（式の表で、外れがいちばん近い人数）
    table = {n: middle_miss_by_rule(n) for n in range(4, 23)}
    near = lambda v: min(table, key=lambda n: abs(table[n] - v))
    out["rule_by_people"] = table
    out["people"] = {k: near(c[k]["miss"][0]) for k in ("split_only", "first")}

    # 寄る割合
    share = [dict(share=w, **{k: v for k, v in zip(("miss", "miss_low", "miss_high", "times", "times_low", "times_high"), (*compare(g, w)["miss"], *compare(g, w)["times"]))})
             for w in (0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)]
    write_csv(DATA / "by_share.csv", share)
    out["firsts_only"] = {"miss": mean_band(mm(g[::4])), "largest_gap_to_all_lean": float(np.abs(teams(g, 1.) - g[::4]).max())}

    # 1人目の散らばり
    sp = []
    for q in (.2, .3, .4, .5, .6, .7, .8, 1., 1.2, 1.5):
        h = first_spread(own, q); a = compare(h, .5); b = mean_band(mm(h))
        sp.append({"first_spread_times": q, "alone": b[0], "alone_low": b[1], "alone_high": b[2], "teams": a["miss"][0], "teams_low": a["miss"][1], "teams_high": a["miss"][2],
                   "times": a["times"][0], "times_low": a["times"][1], "times_high": a["times"][2]})
    write_csv(DATA / "by_first_spread.csv", sp)

    # 班の人数・人数・見当の形
    rows = []
    def add(name, h, size=4):
        a, z = compare(h, .5, size), compare(h, 0, size)
        rows.append({"case": name, "people": len(h), "team_size": size, "alone_miss": mm(h).mean(), "lean_miss": a["miss"][0], "lean_times": a["times"][0], "lean_low": a["times"][1], "lean_high": a["times"][2],
                     "split_times": z["times"][0], "split_low": z["times"][1], "split_high": z["times"][2]})
    for size, n in ((4, 20), (2, 20), (5, 20), (10, 20), (4, 40), (4, 100), (20, 100)):
        add("base", guesses(own[:n]), size)
    add("alike_0.3", guesses(own[:20], both, .3))
    for s in (.25, 1.):
        add("spread_%g" % s, guesses(own[:20], spread=s))
    for l in (.8, 1.2):
        add("lean_%g" % l, guesses(own[:20], lean=l))
    for s in ("flat", "tails"):
        add(s, guesses(make_noise(shape=s)[0][:20]))
    write_csv(RES / "variants.csv", rows)

    # 作り直し5通り
    re = []
    for seed in REMAKE:
        k = core(make_noise(seed)[0]); re.append(k)
    out["remake"] = {"times": {k: wide([x[k]["times"] for x in re]) for k in ("split_only", "first", "small", "big", "first_spread_0.3", "first_spread_0.5", "average_at_end")},
                     "first_miss": wide([x["first"]["miss"] for x in re]), "alone_miss": wide([x["alone"] for x in re])}
    write_csv(RES / "remake.csv", [dict(seed=s, alone=x["alone"][0], **{k: x[k]["times"][0] for k in ("split_only", "first", "small", "big", "first_spread_0.3", "first_spread_0.5", "average_at_end")}) for s, x in zip(REMAKE, re)])
    with open(RES / "a3493_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)

    # 図1：だれの見当へ寄るか
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    items = [("20人が\n別々に言う", c["alone"], None, BLUE, BLUE), ("5班に分けるだけ\n（だれへも寄らない）", c["split_only"]["miss"], c["split_only"]["times"], "white", PURPLE),
             ("最初に言った\n1人へ半分", c["first"]["miss"], c["first"]["times"], PURPLE, PURPLE), ("班でいちばん\n小さい数へ半分", c["small"]["miss"], c["small"]["times"], PURPLE, PURPLE),
             ("班でいちばん\n大きい数へ半分", c["big"]["miss"], c["big"]["times"], PURPLE, PURPLE)]
    for i, (_, b, t, face, edge) in enumerate(items):
        bar(ax, i, b, face, edge, unit="%" + ("" if t is None else "\n（%s倍）" % show(t[0])), up=.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([x[0] for x in items], fontsize=9.5); ax.set_ylim(0, 45); ax.set_ylabel("真ん中の値の外れの平均（%）")
    ax.set_title("4人ずつの5班：だれの数へ寄るかで、外れは大きく動く")
    ax.legend(handles=[Patch(color=BLUE, label="20人が別々に言う"), Patch(facecolor="white", edgecolor=PURPLE, label="班に分けるだけ"), Patch(color=PURPLE, label="班の1人の数へ半分寄る")], loc="upper left", fontsize=9, frameon=False)
    save(fig, "a3493_whom_to_follow.png", SRC + "。細い線は平均の確かさの幅。倍は20人が別々に言うときと比べた値")

    # 図2：寄る割合
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = [100 * r["share"] for r in share]
    ax.plot(x, [r["miss"] for r in share], "-o", color=PURPLE, label="4人ずつの5班（最初に言った1人へ寄る）")
    ax.axhline(c["alone"][0], color=BLUE, label="20人が別々に言う（%s%%）" % show(c["alone"][0]))
    ax.axhline(table[5], color=GRAY, ls="--", label="別々の5人の真ん中の値（式の値 %s%%）" % show(table[5]))
    for r in share[::2] + [share[5]]:
        ax.text(100 * r["share"], r["miss"] + .6, show(r["times"]) + "倍", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 25); ax.set_xlabel("最初に言った1人へ寄る割合（%）"); ax.set_ylabel("真ん中の値の外れの平均（%）"); ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.set_title("寄る割合を上げると、20人分が5人分へ近づく")
    save(fig, "a3493_by_share.png", SRC + "。倍は20人が別々に言うときと比べた値")

    # 図3：1人目の散らばり
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = [r["first_spread_times"] for r in sp]
    for k, col, lab in (("alone", BLUE, "20人が別々に言う"), ("teams", PURPLE, "4人ずつの5班（最初に言った1人へ半分寄る）")):
        ax.fill_between(x, [r[k + "_low"] for r in sp], [r[k + "_high"] for r in sp], color=col, alpha=.2, lw=0); ax.plot(x, [r[k] for r in sp], "-o", color=col, label=lab)
    ax.axvline(1, color=INK, ls=":", lw=1); ax.text(1.01, 1, "1倍＝ほかの人と同じ（主な場）", fontsize=9)
    ax.set_ylim(0, 23); ax.set_xlim(.15, 1.55); ax.set_xlabel("最初に言う1人の散らばり（ほかの人の何倍か）"); ax.set_ylabel("真ん中の値の外れの平均（%）"); ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.set_title("最初に言う1人の散らばりが小さいと、向きが入れかわる")
    save(fig, "a3493_first_person_spread.png", SRC + "。うすい帯は平均の確かさの幅")


if __name__ == "__main__":
    main()
