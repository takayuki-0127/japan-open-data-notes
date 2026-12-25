"""3674 ほしい品を書く数を2つから4つ、6つと2倍・3倍に増やすと、2人どうしだけで取りかえられる人の割合は何倍ずつになるのか？（ほしい物の交換会）

共通の場（場の種3669）の会で、同じ人のほしい品の並びを上から2・3・4・6・8個まで使い、2人の組だけで組む。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import common as c

SRC = "出典：作成者が置いた架空のデータ（記事3674。場の乱数の種 3669）"
REMAKE = [366901, 366902, 366903, 366904, 366905]
COUNTS = [2, 3, 4, 6, 8]


def r6(v):
    """書き出し用に小数6桁へ丸める（中の並びもまとめて）"""
    if isinstance(v, dict):
        return {str(k): r6(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [r6(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return c.round_half_up(v, 6) if isinstance(v, (float, np.floating)) else v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for row in rows:
            f.write(",".join(str(r6(x)) for x in row) + "\n")


def span(rows):
    """作り直しの平均の、いちばん小さい値といちばん大きい値"""
    m = [x[0] for x in rows]
    return [min(m), max(m)]


def whisker(ax, x, v, flat=False):
    """幅の線（INK の細い線）"""
    e = [[v[0] - v[1]], [v[2] - v[0]]]
    ax.errorbar([v[0]] if flat else [x], [x] if flat else [v[0]], **{("xerr" if flat else "yerr"): e}, fmt="none", ecolor=c.INK, elinewidth=1, capsize=3)


def measure(seed=c.FIELD_SEED, share=None, people=50):
    """書く数ごとの、取りかえられた人の割合・組の数・2つ以上の組に入る人"""
    pct, pairs, multi, inside = {}, {}, {}, {}
    full = c.draw_wants(seed, c.FAIRS, people, max(COUNTS), share)
    for d in COUNTS:
        a, b, m, t = [], [], [], []
        for w in full[:, :, :d]:
            a.append(c.people_in(c.best_short(w, 2)) / people * 100)
            cnt = np.zeros(people, int)
            found = c.short_rings(w, 2)
            for pair in found:
                for i in pair: cnt[i] += 1
            b.append(len(found)); m.append(int((cnt >= 2).sum())); t.append(int((cnt >= 1).sum()))
        pct[d], pairs[d], multi[d], inside[d] = map(np.array, (a, b, m, t))
    o = {"pct": {d: c.mean_band(pct[d]) for d in COUNTS}, "pairs": {d: c.mean_band(pairs[d]) for d in COUNTS},
         "pairs_formula": {d: people * (people - 1) / 2 * (d / (people - 1)) ** 2 for d in COUNTS},
         "people_in_two_or_more_pairs": {d: c.mean_band(multi[d]) for d in COUNTS}, "people_in_any_pair": {d: c.mean_band(inside[d]) for d in COUNTS},
         "people": {d: float(pct[d].mean() * people / 100) for d in COUNTS}, "fairs_no_pair": {d: int((pairs[d] == 0).sum()) for d in COUNTS}}
    for x, y in ((4, 2), (6, 2), (3, 2), (6, 3), (8, 4)):
        o[f"times_{x}_over_{y}"] = c.ratio_band(pct[x], pct[y]); o[f"pairs_times_{x}_over_{y}"] = c.ratio_band(pairs[x], pairs[y])
    return o, pct, pairs


def main():
    got = c.rounded(c.field_check())
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    assert out["field_check"]["all_equal"]
    base, pct, pairs = measure(); out["main"] = base
    print("主", r6(base["pct"]), r6(base["times_4_over_2"]), r6(base["times_6_over_2"]), flush=True)
    re = [measure(s)[0] for s in REMAKE]
    out["remake"] = {k: span([r[k] for r in re]) for k in base if k.startswith("times")}
    out["remake"]["pct"] = {d: span([r["pct"][d] for r in re]) for d in COUNTS}
    cases = {"主な場": base, "人気の品に票の40%": measure(share=.4)[0], "人気の品に票の60%": measure(share=.6)[0], "30人": measure(people=30)[0], "100人": measure(people=100)[0]}
    out["cases"] = cases
    with open(c.RES / "a3674_main.json", "w", encoding="utf-8") as f:
        json.dump(r6(out), f, ensure_ascii=False, indent=1)
    write_csv(c.RES / "by_count.csv", ["wants", "pct", "low", "high", "people", "pairs", "pairs_formula", "people_in_any_pair", "people_in_two_or_more_pairs"],
              [[d, *base["pct"][d], base["people"][d], base["pairs"][d][0], base["pairs_formula"][d], base["people_in_any_pair"][d][0], base["people_in_two_or_more_pairs"][d][0]] for d in COUNTS])
    write_csv(c.RES / "cases.csv", ["case", "pct_2", "pct_4", "pct_6", "times_4_over_2", "times_4_low", "times_4_high", "times_6_over_2", "times_6_low", "times_6_high"],
              [[nm, v["pct"][2][0], v["pct"][4][0], v["pct"][6][0], *v["times_4_over_2"], *v["times_6_over_2"]] for nm, v in cases.items()])
    write_csv(c.DATA / "fairs.csv", ["fair"] + [f"people_{d}" for d in COUNTS] + [f"pairs_{d}" for d in COUNTS],
              [[i + 1] + [int(round(pct[d][i] / 2)) for d in COUNTS] + [int(pairs[d][i]) for d in COUNTS] for i in range(c.FAIRS)])

    # ---- 図1：書く数ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for i, d in enumerate(COUNTS):
        v = base["pct"][d]; ax.bar(i, v[0], .6, color=c.BLUE); whisker(ax, i, v)
        ax.text(i, v[2] + 1.3, f"{c.round_half_up(v[0], 1)}%", ha="center", fontsize=10)
    ax.bar(0, 0, color=c.BLUE, label="2人の組だけで取りかえられた人"); ax.set_xticks(range(len(COUNTS))); ax.set_xticklabels([f"{d}つ" for d in COUNTS])
    ax.set_ylim(0, 78); ax.set_xlabel("1人が書くほしい品の数"); ax.set_ylabel("50人に占める割合（%）"); ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("2つから4つで3倍あまり、6つで6倍ほど")
    c.save(fig, "a3674_pct_by_count.png", SRC + "。会1,000回の平均。縦の細い線は幅")

    # ---- 図2：組の数と人の倍率 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); xs = np.array([2, 3, 4, 6, 8])
    ax.plot(xs, (xs / 2) ** 2, ls="--", color=c.INK, lw=1.4, marker="o", ms=4, label="2人の組の数（書く数の2乗。式どおり）")
    ax.plot(xs, [base["pct"][d][0] / base["pct"][2][0] for d in COUNTS], color=c.BLUE, lw=2, marker="o", label="取りかえられた人（数えた値）")
    ax.plot(xs, xs / 2, ls=":", color=c.GRAY, lw=1.6, label="書く数そのものの倍率")
    for d in (4, 6, 8):
        ax.text(d + .12, base["pct"][d][0] / base["pct"][2][0] - .35, f"{c.round_half_up(base['pct'][d][0] / base['pct'][2][0], 1)}倍", color=c.BLUE, fontsize=10, va="top"); ax.text(d - .12, (d / 2) ** 2 + .25, f"{(d // 2) ** 2}倍", ha="right", fontsize=10)
    ax.set_xlim(1.7, 8.9); ax.set_ylim(0, 18); ax.set_xticks(COUNTS); ax.set_xlabel("1人が書くほしい品の数"); ax.set_ylabel("2つ書く会を1としたときの倍率"); ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("人の増え方は、組の数ほど速くない")
    c.save(fig, "a3674_times.png", SRC)

    # ---- 図3：置き方 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True); names = list(cases)
    for ax, key, f, own, tt in ((axes[0], "times_4_over_2", 4, 2, "2つ→4つ"), (axes[1], "times_6_over_2", 9, 3, "2つ→6つ")):
        for i, nm in enumerate(names):
            v = cases[nm][key]; ax.barh(-i, v[0], .6, color=c.BLUE if i == 0 else c.GRAY); whisker(ax, -i, v, True); ax.text(v[2] + f * .02, -i, f"{c.round_half_up(v[0], 2)}", va="center", fontsize=9.5, bbox={"fc": "white", "ec": "none", "pad": .6})
        ax.axvline(f, color=c.INK, ls="--", lw=1.2, label=f"組の数の倍率（式）{f}倍"); ax.axvline(own, color=c.INK, ls=":", lw=1.2, label=f"書く数の倍率 {own}倍")
        ax.set_xlim(0, f * 1.18); ax.set_yticks([-i for i in range(len(names))]); ax.set_yticklabels(names); ax.set_xlabel("取りかえられた人の割合の倍率"); ax.set_title(tt, fontsize=12)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2)
    c.save(fig, "a3674_cases.png", SRC + "。青は主な場、灰は1つだけ変えた場", y=-0.14)


if __name__ == "__main__":
    main()
