"""3496 2割の人が数える物を取り違えて半分の数を言うと、真ん中の値は何%低く出て、人数を20人から100人に増やすと外れはどれだけ減るのか？（みんなの見当）

20人なら4人、100人なら20人が、自分の見当の半分を言う。人がとても多いときに集まる所を式で出し、20人・100人の値を数える。
平均でまとめる場、全員が多めに言う場、取り違える割合と言う数を替えた場、作り直し5通りも比べる。
主な答えに場面の乱数は使わない（取り違える人数が回で違う確かめにだけ、種3496を使う）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_noise, guesses, average, middle, miss, below, mean_band, ratio_band, field_check, rounded, round_half_up,
                    save, FIELD_EXPECTED, PEOPLE, RUNS, SPREAD, RES, DATA, BLUE, ORANGE, PINK, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3496。乱数の種 3489）"
SEED = 3496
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

def mix(g, share=.2, times=.5):
    """頭の share の人が、自分の見当の times 倍を言う（人数はちょうどその割合）"""
    h = g.copy(); h[:int(round(share * len(g)))] *= times; return h


def limit(share=.2, times=.5, spread=SPREAD):
    """式：人がとても多いときに真ん中の値が集まる所が、本当の数より何％高いか（低いなら負）"""
    lo, hi = -3., 3.
    for _ in range(80):
        m = (lo + hi) / 2; lo, hi = (m, hi) if (1 - share) * below(m / spread) + share * below((m - np.log(times)) / spread) < .5 else (lo, m)
    return float(100 * (np.exp(lo) - 1))


def look(g, how=middle, **k):
    """取り違えがあるときの低く出る割合と外れ、ないときの外れ"""
    h = how(mix(g, **k))
    return {"low": mean_band(100 * (1 - h)), "miss": mean_band(miss(h)), "miss_none": mean_band(miss(how(g))), "below_true_pct": float(100 * (h < 1).mean())}


def core(own):
    g = guesses(own); r = {str(n): look(g[:n]) for n in (20, 100)}; a, b = mm(mix(g[:20])), mm(mix(g)); p, q = mm(g[:20]), mm(g)
    r["drop_points"] = mean_band(a - b); r["times_100_vs_20"] = ratio_band(b, a); r["none_drop_points"] = mean_band(p - q); r["none_times_100_vs_20"] = ratio_band(q, p)
    r["average"] = {str(n): look(g[:n], average) for n in (20, 100)}
    h = guesses(own, lean=1.2); r["all_say_1.2"] = {str(n): look(h[:n]) for n in (20, 100)}
    return r


def main():
    out = {"field_check": check_field()}
    out["rule"] = {"low": -limit(), "share": {str(s): -limit(s) for s in (.05, .1, .2, .3, .4, .5)}, "times": {str(k): -limit(.2, k) for k in (.1, .25, .5, .8, 2.)}, "spread": {str(s): -limit(spread=s) for s in (.25, .5, 1.)}}
    own, both = make_noise(); g = guesses(own); c = core(own); out["main"] = c

    # 人数
    by = []
    for n in (5, 10, 20, 30, 50, 70, 100):
        r = look(g[:n]); by.append({"people": n, "mixed_up": int(round(.2 * n)), "low": r["low"][0], "low_low": r["low"][1], "low_high": r["low"][2], "miss": r["miss"][0], "miss_low": r["miss"][1], "miss_high": r["miss"][2], "miss_none": r["miss_none"][0]})
    write_csv(DATA / "by_people.csv", by)

    # 取り違える割合
    sh = []
    for s in (0, .05, .1, .2, .3, .4, .5):
        x = [look(g[:n], share=s) for n in (20, 100)]
        sh.append({"share": s, "rule_low": -limit(s) if s else 0., "low_20": x[0]["low"][0], "low_100": x[1]["low"][0], "miss_20": x[0]["miss"][0], "miss_20_low": x[0]["miss"][1], "miss_20_high": x[0]["miss"][2], "miss_100": x[1]["miss"][0], "miss_100_low": x[1]["miss"][1], "miss_100_high": x[1]["miss"][2]})
    write_csv(DATA / "by_share.csv", sh)
    out["share_5pct_20_change"] = mean_band(mm(mix(g[:20], .05)) - mm(g[:20]))

    # 言う数・見当の形・似かより・散らばり
    rows = []
    def add(name, h, times=.5, rule=None):
        for n in (20, 100):
            r = look(h[:n], times=times); rows.append({"case": name, "people": n, "rule_low": "" if rule is None else rule, "low": r["low"][0], "low_low": r["low"][1], "low_high": r["low"][2], "miss": r["miss"][0], "miss_low": r["miss"][1], "miss_high": r["miss"][2], "miss_none": r["miss_none"][0]})
    for k in (.1, .25, .5, .8, 2.):
        add("say_%g_times" % k, g, k, -limit(.2, k))
    for s in (.25, 1.):
        add("spread_%g" % s, guesses(own, spread=s), rule=-limit(spread=s))
    add("alike_0.3", guesses(own, both, .3))
    for s in ("flat", "tails"):
        add(s, guesses(make_noise(shape=s)[0]))
    for l in (.8, 1.2):
        add("lean_%g" % l, guesses(own, lean=l))
    write_csv(RES / "variants.csv", rows)
    u = np.random.default_rng([SEED, 0]).random((PEOPLE, RUNS)); out["each_person_20pct"] = {str(n): mean_band(mm(np.where(u[:n] < .2, .5, 1) * g[:n])) for n in (20, 100)}

    # 作り直し5通り
    re = [core(make_noise(seed)[0]) for seed in REMAKE]
    out["remake"] = {str(n): {k: wide([x[str(n)][k] for x in re]) for k in ("low", "miss", "miss_none")} for n in (20, 100)}
    for k in ("drop_points", "times_100_vs_20", "none_times_100_vs_20"):
        out["remake"][k] = wide([x[k] for x in re])
    for w in ("average", "all_say_1.2"):
        out["remake"][w] = {str(n): {k: wide([x[w][str(n)][k] for x in re]) for k in ("miss", "miss_none")} for n in (20, 100)}
    write_csv(RES / "remake.csv", [dict(seed=s, low_20=x["20"]["low"][0], low_100=x["100"]["low"][0], miss_20=x["20"]["miss"][0], miss_100=x["100"]["miss"][0], drop_points=x["drop_points"][0], times=x["times_100_vs_20"][0], average_20=x["average"]["20"]["miss"][0], average_100=x["average"]["100"]["miss"][0]) for s, x in zip(REMAKE, re)])
    with open(RES / "a3496_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)

    # 図1：人数と外れ
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = [r["people"] for r in by]
    ax.plot(x, [r["miss"] for r in by], "-o", color=PINK, label="2割の人が半分の数を言う"); ax.plot(x, [r["miss_none"] for r in by], "-o", color=BLUE, label="取り違えなし")
    ax.axhline(-limit(), color=GRAY, ls="--", label="人がとても多いとき（式の値 %s%%）" % show(-limit()))
    for n in (20, 100):
        r = by[x.index(n)]; ax.text(n + (1 if n == 20 else 0), r["miss"] + .8, show(r["miss"]), ha="left" if n == 20 else "center", fontsize=9.5); ax.text(n, r["miss_none"] - 1, show(r["miss_none"]), ha="center", va="top", fontsize=9.5)
    ax.set_ylim(0, 27); ax.set_xlim(0, 104); ax.set_xlabel("人数"); ax.set_ylabel("真ん中の値の外れの平均（%）"); ax.legend(loc="upper right", fontsize=9, frameon=False); ax.set_title("取り違えがあると、人を増やしても外れは式の値の近くで止まる")
    save(fig, "a3496_by_people.png", SRC)

    # 図2：取り違える割合と低く出る割合
    fig, ax = plt.subplots(figsize=(8, 4.4)); s = np.arange(0, .501, .01); ax.plot(100 * s, [-limit(v) if v else 0 for v in s], color=GRAY, ls="--", label="人がとても多いとき（式の値）")
    ax.plot([100 * r["share"] for r in sh[1:]], [r["low_20"] for r in sh[1:]], "o", color=PINK, mfc="white", ms=8, label="20人（数えた値）"); ax.plot([100 * r["share"] for r in sh[1:]], [r["low_100"] for r in sh[1:]], "s", color=PINK, ms=5, label="100人（数えた値）")
    r = sh[3]; ax.annotate("2割（主な場）\n20人 %s%%・100人 %s%%" % (show(r["low_20"]), show(r["low_100"])), (20.6, r["low_20"] - .3), (25, 4.5), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_ylim(0, 32); ax.set_xlim(0, 52); ax.set_xlabel("半分の数を言う人の割合（%）"); ax.set_ylabel("真ん中の値が低く出る割合（%）"); ax.legend(loc="upper left", fontsize=9, frameon=False); ax.set_title("取り違える人が多いほど低く出て、数えた値は式の値に近い")
    save(fig, "a3496_by_share.png", SRC)

    # 図3：真ん中の値と平均
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, w, col, bad, tt in ((axes[0], c, BLUE, dict(face=PINK), "真ん中の値でまとめる"), (axes[1], c["average"], ORANGE, dict(face=ORANGE, edge="white", hatch="//"), "平均でまとめる")):
        for i, n in enumerate(("20", "100")):
            bar(ax, i * 2.4, w[n]["miss_none"], col, width=.85, up=.25); bar(ax, i * 2.4 + 1, w[n]["miss"], width=.85, up=.25, **bad)
        ax.set_xticks([.5, 2.9]); ax.set_xticklabels(["20人", "100人"]); ax.set_ylim(0, 21); ax.set_title(tt)
        ax.legend(handles=[Patch(color=col, label="取り違えなし"), Patch(facecolor=bad["face"], edgecolor=bad.get("edge"), hatch=bad.get("hatch"), label="2割の人が半分の数を言う")], loc="upper right", fontsize=9, frameon=False)
    axes[0].set_ylabel("まとめた数の外れの平均（%）"); fig.tight_layout(); save(fig, "a3496_middle_and_average.png", SRC + "。細い線は平均の確かさの幅")


if __name__ == "__main__":
    main()
