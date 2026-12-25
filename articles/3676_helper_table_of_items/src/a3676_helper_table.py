"""3676 ほしい品が人気の品に偏る会で、世話役がはじめに品を5つ・10・20用意し、来た人がほしい品と自分の品をその場で取りかえると、取りかえられる人は50人のうち何人ずつで、偏りのない会の何割になるのか？（ほしい物の交換会）

世話役の品もほしい品の候補に入れ、来た順に1回ずつ、台にある品のうちいちばん上の希望を取り、自分の品を台に置く。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import common as c

SRC = "出典：作成者が置いた架空のデータ（記事3676。乱数の種 3676）"
SIZES = [5, 10, 20]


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


def table_swap(seed, k, share=None, fairs=1000, n=50, top=3, back=False):
    """台の取りかえ。返り値：取りかえられたか［会×人］、台にある人気の品の数［会×（来る前の時点。最後は会の終わり）］、取った品が世話役の品だったか"""
    m = n + k; q = max(1, int(round(m * .2)))
    r = np.random.default_rng([3676, seed, k, 0]).random((fairs, n, m)); hot = np.random.default_rng([3676, seed, k, 1]).random((fairs, m)).argsort(1).argsort(1) < q
    wait = -np.log1p(-r)
    if share: wait /= np.where(hot, share / q, (1 - share) / (m - q))[:, None, :]
    wait[:, np.arange(n), np.arange(n)] = np.inf
    W = np.argsort(wait, 2, kind="stable")[:, :, :top].tolist(); ok = np.zeros((fairs, n), bool); hs = np.zeros((fairs, n + 1)); got_hot = np.zeros(fairs)
    for f in range(fairs):
        stock = set(range(n, m))

        def visit(i):
            for j in W[f][i]:
                if j in stock:
                    stock.remove(j); stock.add(i); ok[f, i] = True; got_hot[f] += hot[f, j]; return True
            return False
        for i in range(n):
            hs[f, i] = sum(hot[f, j] for j in stock); visit(i)
        hs[f, n] = sum(hot[f, j] for j in stock)
        while back and any([visit(i) for i in range(n) if not ok[f, i]]): pass
        assert len(stock) == k
    return ok, hs, got_hot


def compare(seed=0, n=50, top=3, share=.6, detail=False):
    o, raw = {}, {}
    for k in SIZES:
        a, _, _ = table_swap(seed, k, None, n=n, top=top); b, hs, gh = table_swap(seed, k, share, n=n, top=top)
        miss = np.prod([(n - 1 - x) / (n + k - 1 - x) for x in range(top)])
        o[k] = {"even": c.mean_band(a.sum(1)), "even_formula": float(n * (1 - miss)), "lean": c.mean_band(b.sum(1)), "lean_over_even": c.ratio_band(b.sum(1), a.sum(1))}
        raw[k] = (a.sum(1), b.sum(1), hs, b)
        if detail:
            e, _, _ = table_swap(seed, k, share, n=n, top=top, back=True); d = b.sum(1) - a.sum(1)
            o[k].update({"look_again": c.mean_band(e.sum(1)), "by_ten_lean": [c.mean_band(b[:, s:s + 10].sum(1)) for s in range(0, n, 10)], "by_ten_even": [c.mean_band(a[:, s:s + 10].sum(1)) for s in range(0, n, 10)],
                         "hot_on_table_0_10_20_30_40_50": hs.mean(0)[::10].tolist(), "took_hot_item": c.mean_band(gh), "lean_q10_q50_q90": [int(c.q_inv(b.sum(1), q)) for q in (.1, .5, .9)],
                         "fairs_lean_more": int((d > 0).sum()), "fairs_lean_same": int((d == 0).sum())})
    if detail:
        o["times_10_over_5"] = float(raw[10][1].mean() / raw[5][1].mean()); o["times_20_over_10"] = float(raw[20][1].mean() / raw[10][1].mean())
    return o, raw


def main():
    got = c.rounded(c.field_check())
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    assert out["field_check"]["all_equal"]
    base, raw = compare(detail=True); out["main"] = base
    print("主", r6({k: [base[k]["lean"], base[k]["even"], base[k]["lean_over_even"]] for k in SIZES}), flush=True)
    re = [compare(s)[0] for s in range(101, 106)]
    out["remake"] = {k: {x: span([r[k][x] for r in re]) for x in ("lean", "even", "lean_over_even")} for k in SIZES}
    cases = {"主な場（票の60%）": base, "人気の品に票の40%": compare(share=.4)[0], "人気の品に票の80%": compare(share=.8)[0], "書く数2つ": compare(top=2)[0], "書く数5つ": compare(top=5)[0], "100人": compare(n=100)[0]}
    out["cases"] = {nm: {k: {x: v[k][x] for x in ("lean", "even", "even_formula", "lean_over_even")} for k in SIZES} for nm, v in cases.items()}
    with open(c.RES / "a3676_main.json", "w", encoding="utf-8") as f:
        json.dump(r6(out), f, ensure_ascii=False, indent=1)
    write_csv(c.RES / "by_size.csv", ["items", "lean_people", "lean_low", "lean_high", "even_people", "even_formula", "lean_over_even", "ratio_low", "ratio_high", "look_again"],
              [[k, *base[k]["lean"], base[k]["even"][0], base[k]["even_formula"], *base[k]["lean_over_even"], base[k]["look_again"][0]] for k in SIZES])
    write_csv(c.RES / "cases.csv", ["case", "items", "lean_people", "even_people", "even_formula", "lean_over_even", "low", "high"],
              [[nm, k, v[k]["lean"][0], v[k]["even"][0], v[k]["even_formula"], *v[k]["lean_over_even"]] for nm, v in cases.items() for k in SIZES])
    write_csv(c.DATA / "fairs.csv", ["fair"] + [f"{x}_{k}" for k in SIZES for x in ("even", "lean")], [[i + 1] + [int(raw[k][s][i]) for k in SIZES for s in (0, 1)] for i in range(1000)])
    write_csv(c.DATA / "hot_on_table.csv", ["people_done"] + [f"items_{k}" for k in SIZES], [[t] + [float(raw[k][2][:, t].mean()) for k in SIZES] for t in range(51)])

    # ---- 図1：取りかえられる人 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for i, k in enumerate(SIZES):
        a, b = base[k]["even"], base[k]["lean"]
        ax.bar(i - .2, a[0], .38, color="white", edgecolor=c.PURPLE, linewidth=1.4, label="偏りのない会" if i == 0 else None); ax.bar(i + .2, b[0], .38, color=c.PURPLE, edgecolor=c.PURPLE, linewidth=1.4, label="人気の品に票の60%が集まる会" if i == 0 else None)
        ax.plot([i - .42, i + .02], [base[k]["even_formula"]] * 2, ls=":", color=c.INK, lw=1.6, label="偏りのない会の式" if i == 0 else None); whisker(ax, i - .2, a); whisker(ax, i + .2, b)
        ax.text(i - .2, a[2] + .8, f"{c.round_half_up(a[0], 1)}人", ha="center", fontsize=10); ax.text(i + .2, b[2] + .8, f"{c.round_half_up(b[0], 1)}人", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{k}品" for k in SIZES]); ax.set_ylim(0, 40); ax.set_xlabel("世話役がはじめに用意する品"); ax.set_ylabel("50人のうち、取りかえられた人（人）")
    ax.legend(frameon=False, loc="upper left", fontsize=10); ax.set_title("偏る会では、偏りのない会の7割から8割弱")
    c.save(fig, "a3676_people.png", SRC + "。会1,000回の平均。縦の細い線は幅")

    # ---- 図2：台に残る人気の品と、10人ずつの人数（用意10品） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2)); h = raw[10][2].mean(0)
    axes[0].plot(range(51), h, color=c.PURPLE, lw=2, label="偏る会"); axes[0].set_xlim(0, 51); axes[0].set_ylim(0, 2.4); axes[0].set_xlabel("見終わった人の数（人）"); axes[0].set_ylabel("台にある人気の品（個）")
    for t in (0, 10, 50): axes[0].plot(t, h[t], "o", color=c.PURPLE, clip_on=False); axes[0].text(t + (1.2 if t < 50 else 0), h[t] + .09, f"{c.round_half_up(h[t], 2)}個", fontsize=10, ha="left" if t < 50 else "right")
    axes[0].set_title("人気の品は、はじめの10人で半分以下に", fontsize=12); axes[0].legend(frameon=False, fontsize=9.5)
    for i in range(5):
        a, b = base[10]["by_ten_even"][i], base[10]["by_ten_lean"][i]
        axes[1].bar(i - .2, a[0], .38, color="white", edgecolor=c.PURPLE, linewidth=1.3, label="偏りのない会" if i == 0 else None); axes[1].bar(i + .2, b[0], .38, color=c.PURPLE, edgecolor=c.PURPLE, linewidth=1.3, label="偏る会" if i == 0 else None)
        whisker(axes[1], i - .2, a); whisker(axes[1], i + .2, b); axes[1].text(i + .2, b[2] + .1, f"{c.round_half_up(b[0], 1)}", ha="center", fontsize=9)
    axes[1].set_xticks(range(5)); axes[1].set_xticklabels([f"{s + 1}〜{s + 10}" for s in range(0, 50, 10)]); axes[1].set_ylim(0, 6.2); axes[1].set_xlabel("来た順（人目）"); axes[1].set_ylabel("10人のうち、取りかえられた人（人）"); axes[1].set_title("偏る会では、11人目から後が少ない", fontsize=12); axes[1].legend(frameon=False, fontsize=9.5, ncol=2, loc="upper right")
    c.save(fig, "a3676_table_over_time.png", SRC + "。世話役の品が10品の会。1,000回の平均")

    # ---- 図3：置き方 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.3), sharey=True); names = list(cases)
    for ax, k in zip(axes, SIZES):
        for i, nm in enumerate(names):
            v = cases[nm][k]["lean_over_even"]; v = [x * 10 for x in v]; ax.barh(-i, v[0], .6, color=c.PURPLE if i == 0 else c.GRAY); whisker(ax, -i, v, True); ax.text(.35, -i, f"{c.round_half_up(v[0], 1)}割", va="center", fontsize=10, color="white")
        ax.axvline(10, color=c.INK, lw=1.1, ls="--", label="偏りのない会と同じ"); ax.set_xlim(0, 11); ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_yticks([-i for i in range(len(names))]); ax.set_yticklabels(names); ax.set_title(f"用意する品 {k}", fontsize=12); ax.set_xlabel("偏りのない会の何割か")
    axes[1].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.16))
    c.save(fig, "a3676_cases.png", SRC + "。紫は主な場、灰は1つだけ変えた場", y=-0.12)


if __name__ == "__main__":
    main()
