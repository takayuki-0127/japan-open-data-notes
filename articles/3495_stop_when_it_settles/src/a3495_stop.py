"""3495 真ん中の値が3人続けて5%以内しか動かなくなったら聞くのを止めると、平均何人で止まり、外れは20人まで聞いたときの何倍なのか？（みんなの見当）

1人聞くごとに真ん中の値を出し直し、前の値からの動きが5%以内だった人が3人続いたら止める。20人まで聞いて止まらなければ20人の値を使う。
初めから人数を決めて聞く場、決まりを替えた場、順に寄って言う場、初めから似ている場も比べる。場面の乱数は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_noise, guesses, middle, miss, in_turn, mean_band, ratio_band, field_check, rounded, round_half_up,
                    save, FIELD_EXPECTED, RES, DATA, BLUE, PURPLE, BROWN, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3495。乱数の種 3489）"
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

def stop(g, line=.05, need=3, cap=20):
    """止まった人数［回］、そのときの真ん中の値［回］、決まりで止まったか［回］"""
    m = np.stack([np.median(g[:k], 0) for k in range(1, cap + 1)]); ok = np.abs(m[1:] / m[:-1] - 1) <= line
    run = np.zeros(g.shape[1], int); at = np.full(g.shape[1], cap); done = np.zeros(g.shape[1], bool)
    for k in range(1, cap):
        run = np.where(ok[k - 1], run + 1, 0); hit = ~done & (run >= need); at[hit] = k + 1; done |= hit
    return at, m[at - 1, np.arange(g.shape[1])], done


def compare(g, **k):
    """止まった人数の平均、外れ、20人まで聞いた外れ、その何倍か、止まらなかった回の割合"""
    at, v, done = stop(g, **k); a, b = miss(v), mm(g[:20])
    return {"people": mean_band(at), "miss": mean_band(a), "all20": mean_band(b), "times": ratio_band(a, b), "not_stopped": float(100 * (~done).mean())}


def core(own, both):
    g = guesses(own); at, v, _ = stop(g); r = {"main": compare(g), "fixed12": mean_band(mm(g[:12]))}
    r["times_vs_fixed12"] = ratio_band(miss(v), mm(g[:12])); r["fixed12_vs_20"] = ratio_band(mm(g[:12]), mm(g[:20]))
    r["in_turn"] = compare(in_turn(g[:20], .6)); r["alike03"] = compare(guesses(own, both, .3))
    return r


def main():
    out = {"field_check": check_field()}
    own, both = make_noise(); g = guesses(own); c = core(own, both); out["main"] = c
    at, v, done = stop(g); a, b = miss(v), mm(g[:20]); fixed = {k: mm(g[:k]) for k in range(1, 21)}
    out["stop_at"] = {"earliest": int(at.min()), "middle": float(np.median(at)), "low_tenth": float(np.quantile(at, .1, method="inverted_cdf")), "even_pct_of_stopped": float(100 * (at[done] % 2 == 0).mean()), "high_tenth": float(np.quantile(at, .9, method="inverted_cdf"))}
    write_csv(DATA / "stop_counts.csv", [{"people": k, "stopped_pct": 100 * ((at == k) & done).mean(), "not_stopped_pct": 100 * (~done).mean() if k == 20 else 0.} for k in range(1, 21)])
    write_csv(DATA / "fixed_people.csv", [{"people": k, "miss": mean_band(x)[0], "miss_low": mean_band(x)[1], "miss_high": mean_band(x)[2]} for k, x in fixed.items()])

    # 止まった人数で分ける。同じ人数を初めから決めて聞いた外れ（全部の回の平均）を、止まった人数の割合で混ぜて並べる
    fm = np.array([0] + [fixed[k].mean() for k in range(1, 21)]); grp = []
    for lo, hi in ((4, 6), (7, 10), (11, 15), (16, 19)):
        i = done & (at >= lo) & (at <= hi); p, q = mean_band(a[i]), mean_band(b[i])
        grp.append({"from": lo, "to": hi, "runs_pct": 100 * i.mean(), "miss": p[0], "miss_low": p[1], "miss_high": p[2], "same_runs_all20": q[0], "all20_low": q[1], "all20_high": q[2], "fixed_same_people": fm[at[i]].mean()})
    write_csv(RES / "by_stop_group.csv", grp)
    out["fixed_same_people_all_runs"] = float(fm[at].mean())
    out["fixed_same_people_stopped_runs"] = {"miss": mean_band(a[done]), "fixed": float(fm[at[done]].mean())}

    # 決まりを替える・見当を替える
    rows = []
    def add(name, h, **k):
        r = compare(h, **k)
        rows.append({"case": name, "line": k.get("line", .05), "need": k.get("need", 3), "people": r["people"][0], "miss": r["miss"][0], "miss_low": r["miss"][1], "miss_high": r["miss"][2], "all20": r["all20"][0],
                     "times": r["times"][0], "times_low": r["times"][1], "times_high": r["times"][2], "not_stopped_pct": r["not_stopped"]})
    for line, need in ((.05, 3), (.05, 1), (.05, 2), (.05, 4), (.05, 5), (.02, 3), (.03, 3), (.1, 3)):
        add("rule", g, line=line, need=need)
    add("no_end", g, cap=100)
    for s in (.1, .25, 1.):
        add("spread_%g" % s, guesses(own, spread=s))
    for s in ("flat", "tails"):
        add(s, guesses(make_noise(shape=s)[0]))
    for l in (.8, 1.2):
        add("lean_%g" % l, guesses(own, lean=l))
    write_csv(RES / "variants.csv", rows); n100 = stop(g, cap=100); out["no_end"] = {"longest": int(n100[0].max()), "not_stopped_by_100": float(100 * (~n100[2]).mean())}

    # 作り直し5通り
    re = [core(*make_noise(seed)) for seed in REMAKE]
    out["remake"] = {"times_vs_fixed12": wide([x["times_vs_fixed12"] for x in re]), "fixed12_vs_20": wide([x["fixed12_vs_20"] for x in re])}
    for k in ("main", "in_turn", "alike03"):
        out["remake"][k] = {q: wide([x[k][q] for x in re]) for q in ("people", "miss", "times", "not_stopped")}
    write_csv(RES / "remake.csv", [dict(seed=s, people=x["main"]["people"][0], miss=x["main"]["miss"][0], times=x["main"]["times"][0], times_vs_fixed12=x["times_vs_fixed12"][0], in_turn_people=x["in_turn"]["people"][0], in_turn_miss=x["in_turn"]["miss"][0],
                                        alike03_people=x["alike03"]["people"][0], alike03_miss=x["alike03"]["miss"][0]) for s, x in zip(REMAKE, re)])
    with open(RES / "a3495_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)

    # 図1：何人で止まるか
    fig, ax = plt.subplots(figsize=(8, 4.3)); n = np.arange(1, 21); p = [100 * ((at == k) & done).mean() for k in n]
    ax.bar(n, p, color=BROWN, width=.75, label="決まりで止まった回"); ax.bar(20, 100 * (~done).mean(), bottom=p[-1], color=BLUE, width=.75, label="止まらず20人まで聞いた回（%s%%）" % show(100 * (~done).mean(), 1))
    ax.axvline(at.mean(), color=INK, ls=":", lw=1.2); ax.text(at.mean() + .15, 14.2, "平均%s人" % show(at.mean()), fontsize=10)
    ax.set_xticks(n); ax.set_ylim(0, 17); ax.set_xlabel("止まった人数"); ax.set_ylabel("回の割合（%）"); ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.set_title("3人続けて動きが5%以内なら止める：止まる人数は回で大きく違う")
    save(fig, "a3495_when_it_stops.png", SRC)

    # 図2：止まった人数ごとの外れ
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    for i, r in enumerate(grp):
        bar(ax, i * 3.6, (r["miss"], r["miss_low"], r["miss_high"]), BROWN, width=.85, up=.3); ax.bar(i * 3.6 + 1, r["fixed_same_people"], .85, color="white", edgecolor=BLUE, linewidth=1.4); ax.text(i * 3.6 + 1, r["fixed_same_people"] + .3, show(r["fixed_same_people"]), ha="center", va="bottom", fontsize=9)
        bar(ax, i * 3.6 + 2, (r["same_runs_all20"], r["all20_low"], r["all20_high"]), BLUE, width=.85, up=.3)
    ax.set_xticks([i * 3.6 + 1 for i in range(4)]); ax.set_xticklabels(["%d〜%d人で止まった回\n（全体の%s%%）" % (r["from"], r["to"], show(r["runs_pct"], 1)) for r in grp], fontsize=9.5)
    ax.set_ylim(0, 27); ax.set_ylabel("真ん中の値の外れの平均（%）"); ax.set_title("早く止まった回ほど外れているが、同じ人数を決めて聞いた値と近い")
    ax.legend(handles=[Patch(color=BROWN, label="止めたときの値"), Patch(facecolor="white", edgecolor=BLUE, label="初めから同じ人数と決めて聞く（全部の回）"), Patch(color=BLUE, label="同じ回を20人まで聞いた値")], loc="upper right", fontsize=9, frameon=False)
    save(fig, "a3495_by_stop_group.png", SRC + "。細い線は平均の確かさの幅（白い棒には付けていない）")

    # 図3：決まりごとの、平均の人数と外れ
    fig, ax = plt.subplots(figsize=(8, 4.7)); k = np.arange(4, 21)
    ax.plot(k, [fm[x] for x in k], "-o", color=BLUE, mfc="white", label="初めから人数を決めて聞く"); ax.plot(20, fm[20], "o", color=BLUE)
    put = {(.05, 3): (0, 9), (.05, 1): (0, 9), (.05, 2): (0, 9), (.05, 5): (0, 9), (.02, 3): (12, 9), (.1, 3): (0, -34)}
    for r in rows[:8]:
        if (r["line"], r["need"]) in put:
            ax.plot(r["people"], r["miss"], "s", color=BROWN, ms=9 if (r["line"], r["need"]) == (.05, 3) else 6)
            ax.annotate("%g%%・%d人" % (100 * r["line"], r["need"]), (r["people"], r["miss"]), put[r["line"], r["need"]], textcoords="offset points", fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=.7) if r["line"] == .1 else None)
    ax.plot([], [], "s", color=BROWN, label="動かなくなったら止める（動きの線・続ける人数）"); ax.set_ylim(0, 27); ax.set_xticks(range(4, 21, 2)); ax.set_xlabel("聞いた人数（止める決まりでは平均）"); ax.set_ylabel("真ん中の値の外れの平均（%）")
    ax.legend(loc="lower left", fontsize=9, frameon=False); ax.set_title("止める決まりは、平均と同じ人数を決めて聞くより少し外れる")
    save(fig, "a3495_rules.png", SRC + "。大きい印が主な決まり（5%・3人）")

    # 図4：早く止まるのに外れが大きい場
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4)); names = ["別々に言う\n（主な場）", "それまでの平均へ\n6割寄って順に言う", "初めから似ている\n（似かより0.3）"]
    for i, k in enumerate(("main", "in_turn", "alike03")):
        bar(axes[0], i, c[k]["people"], BROWN, unit="人", up=.2); bar(axes[1], i * 2.5, c[k]["miss"], BROWN, width=.85, up=.3); bar(axes[1], i * 2.5 + 1, c[k]["all20"], PURPLE if k == "in_turn" else BLUE, width=.85, hatch="//" if k == "alike03" else None, up=.3)
    axes[1].patches[-1].set_edgecolor("white")
    axes[0].set_xticks(range(3)); axes[1].set_xticks([.5, 3, 5.5]); axes[0].set_ylim(0, 15); axes[1].set_ylim(0, 36); axes[0].set_ylabel("止まった人数の平均"); axes[1].set_ylabel("真ん中の値の外れの平均（%）"); axes[0].set_title("どちらの場も、主な場より早く止まる"); axes[1].set_title("止めたときの外れは、主な場より大きい")
    for ax in axes:
        ax.set_xticklabels(names, fontsize=9)
    axes[1].legend(handles=[Patch(color=BROWN, label="動かなくなったら止める"), Patch(color=BLUE, label="20人まで聞く"), Patch(color=PURPLE, label="20人まで聞く（順に寄って言う）"), Patch(facecolor=BLUE, edgecolor="white", hatch="//", label="20人まで聞く（初めから似ている）")], loc="upper left", fontsize=8.5, frameon=False, ncol=2, columnspacing=1)
    fig.tight_layout(); save(fig, "a3495_settled_but_off.png", SRC + "。細い線は平均の確かさの幅")


if __name__ == "__main__":
    main()
