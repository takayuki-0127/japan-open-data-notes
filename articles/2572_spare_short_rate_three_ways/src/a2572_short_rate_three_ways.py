"""2572 足りない日の割合を、拠点ごとの割合の平均・足りない拠点と日の合計÷全部の拠点と日・1つでも足りない拠点がある日、で出すと、同じ置き方がそれぞれ何%に見えるのか？（予備の置き分け）

企画148の共通の場（場の種2565）で、分けて置く（1拠点17個）の足りない日をシミュレーション（common.short_days、360日を1,000回）で数え、
3つの数え方で割合を出す。1つでも足りない拠点がある日は、式（7曜日の平均 [1−(1−p_t)^16]）とも照らす。
確かめに、まぜた16拠点（場面4 の置き方：S01 が平均3、S02〜S16 が平均0.2、make_demand(mu=…)）、
1つでも足りない拠点がある日を2% 以下にするのに要る1拠点の S を並べる。場面の乱数は使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, protect, short_rate, need_S, short_days, field_check, round_half_up, _pmf, FIELD_EXPECTED,
                    N_SITES, MU, LEAD, REVIEW, TARGET, SITES, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2572
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"
MIX = np.array([3.0] + [0.2] * 15)


def p_by_weekday(S, m):
    """曜日0〜6ごとの、1拠点の足りない日の確率（式）"""
    return np.array([1.0 - _pmf(kk * m, int(S)).sum() for kk in protect(LEAD, REVIEW)])


def any_formula(S_list, mu_list):
    """1つでも足りない拠点がある日（式）：7曜日の平均 [1−Π(1−p_ti)]"""
    ok = np.ones(7)
    for S, m in zip(S_list, mu_list):
        ok *= 1.0 - p_by_weekday(S, m)
    return float(np.mean(1.0 - ok)), (1.0 - ok)


def three_ways(sh):
    site_rates = sh.mean(axis=(0, 1))
    return {
        "mean_of_site_pct": 100 * float(site_rates.mean()),
        "site_days_pct": 100 * float(sh.mean()),
        "any_site_pct": 100 * float(sh.any(axis=2).mean()),
        "short_site_days": int(sh.sum()), "all_site_days": int(sh.size),
        "any_days": int(sh.any(axis=2).sum()), "all_days": int(sh.shape[0] * sh.shape[1]),
        "site_rates_pct": [100 * float(v) for v in site_rates],
        "site_rate_min_pct": 100 * float(site_rates.min()), "site_rate_max_pct": 100 * float(site_rates.max()),
        "mean_short_sites_on_any_day": float(sh.sum(axis=2)[sh.any(axis=2)].mean()),
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    S1 = need_S(MU)
    sh = short_days(dem, S1)
    tw = three_ways(sh)
    af, af_w = any_formula([S1] * N_SITES, [MU] * N_SITES)
    wd = np.arange(sh.shape[1]) % 7
    tw.update({
        "S_site": S1, "rate_site_formula_pct": 100 * short_rate(S1, MU), "any_site_formula_pct": 100 * af,
        "equal_first_two": tw["mean_of_site_pct"] == tw["site_days_pct"],
        "abs_diff_first_two": abs(tw["mean_of_site_pct"] - tw["site_days_pct"]),
        "ratio_any_over_site_days": tw["any_site_pct"] / tw["site_days_pct"],
        "site_by_weekday_formula_pct": [100 * float(v) for v in p_by_weekday(S1, MU)],
        "site_by_weekday_sim_pct": [100 * float(sh[:, wd == d].mean()) for d in range(7)],
        "any_by_weekday_formula_pct": [100 * float(v) for v in af_w],
        "any_by_weekday_sim_pct": [100 * float(sh[:, wd == d].any(axis=2).mean()) for d in range(7)],
    })
    out["main"] = tw

    # 確かめ1：まぜた16拠点（場面4 の置き方）
    Smix = [need_S(float(m)) for m in MIX]
    dmix = make_demand(mu=MIX)
    shm = short_days(dmix, np.array(Smix))
    twm = three_ways(shm)
    afm, _ = any_formula(Smix, MIX)
    twm.update({"S_each": Smix, "S_total": int(sum(Smix)), "any_site_formula_pct": 100 * afm,
                "equal_first_two": twm["mean_of_site_pct"] == twm["site_days_pct"],
                "abs_diff_first_two": abs(twm["mean_of_site_pct"] - twm["site_days_pct"]),
                "site_formula_pct": [100 * short_rate(S, float(m)) for S, m in zip(Smix, MIX)]})
    out["mix"] = twm
    del dmix, shm

    # 確かめ2：1つでも足りない拠点がある日を2% 以下にする1拠点の S（式で探し、シミュレーションで照らす）
    S = S1
    curve = []
    while True:
        a, _ = any_formula([S] * N_SITES, [MU] * N_SITES)
        curve.append({"S": S, "site_formula_pct": 100 * short_rate(S, MU), "any_formula_pct": 100 * a})
        if a <= TARGET:
            break
        S += 1
    S_any = S
    for extra in range(1, 4):
        a, _ = any_formula([S_any + extra] * N_SITES, [MU] * N_SITES)
        curve.append({"S": S_any + extra, "site_formula_pct": 100 * short_rate(S_any + extra, MU), "any_formula_pct": 100 * a})
    sim_pts = {}
    for s in (S1, S_any - 1, S_any):
        x = short_days(dem, s)
        sim_pts[s] = {"site_days_pct": 100 * float(x.mean()), "any_site_pct": 100 * float(x.any(axis=2).mean())}
        del x
    out["need_any2"] = {"S_site": S_any, "S_sep_total": N_SITES * S_any, "add_per_site": S_any - S1, "add_total": N_SITES * (S_any - S1),
                        "any_formula_pct": curve[[c["S"] for c in curve].index(S_any)]["any_formula_pct"],
                        "site_formula_pct": 100 * short_rate(S_any, MU),
                        "sim": {str(k): v for k, v in sim_pts.items()}}
    out["curve"] = curve

    # 書き出し
    with open(RES / "three_ways.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["field", "S", "mean_of_site_pct", "site_days_pct", "any_site_pct", "any_site_formula_pct",
                    "site_rate_min_pct", "site_rate_max_pct", "mean_short_sites_on_any_day"])
        for name, r, s in (("そろった16拠点（平均1）", tw, "17"), ("まぜた16拠点（S01 平均3、S02〜S16 平均0.2）", twm, "・".join(map(str, sorted(set(Smix), reverse=True))))):
            w.writerow([name, s, f"{r['mean_of_site_pct']:.6f}", f"{r['site_days_pct']:.6f}", f"{r['any_site_pct']:.6f}",
                        f"{r['any_site_formula_pct']:.6f}", f"{r['site_rate_min_pct']:.6f}", f"{r['site_rate_max_pct']:.6f}",
                        f"{r['mean_short_sites_on_any_day']:.6f}"])
    with open(DATA / "site_rates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["site", "rate_pct_even", "rate_pct_mix", "mu_mix", "S_mix"])
        for i, s in enumerate(SITES):
            w.writerow([s, f"{tw['site_rates_pct'][i]:.6f}", f"{twm['site_rates_pct'][i]:.6f}", MIX[i], Smix[i]])
    with open(DATA / "by_weekday.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["weekday", "protect", "site_formula_pct", "site_sim_pct", "any_formula_pct", "any_sim_pct"])
        for d, kk in enumerate(protect()):
            w.writerow([d, int(kk), f"{tw['site_by_weekday_formula_pct'][d]:.6f}", f"{tw['site_by_weekday_sim_pct'][d]:.6f}",
                        f"{tw['any_by_weekday_formula_pct'][d]:.6f}", f"{tw['any_by_weekday_sim_pct'][d]:.6f}"])
    with open(DATA / "any_by_S.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["S", "site_formula_pct", "any_formula_pct"])
        for c in curve:
            w.writerow([c["S"], f"{c['site_formula_pct']:.6f}", f"{c['any_formula_pct']:.6f}"])

    # 図1：3つの数え方
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labels = ["拠点ごとの割合の平均", "足りない拠点と日÷\n全部の拠点と日", "1つでも足りない\n拠点がある日"]
    keys = ["mean_of_site_pct", "site_days_pct", "any_site_pct"]
    xs = np.arange(3)
    for off, r, col, lab in ((-0.2, tw, BLUE, "そろった16拠点（1拠点17個）"), (0.2, twm, ORANGE, "まぜた16拠点（2568 の置き方）")):
        v = [r[k] for k in keys]
        ax.bar(xs + off, v, width=0.4, color=col, label=lab)
        for x, y in zip(xs + off, v):
            ax.text(x, y + 0.4, f"{round_half_up(y, 2):.2f}%", ha="center", fontsize=9)
    ax.axhline(2, color=GRAY, lw=1, ls="--")
    ax.text(2.62, 2.3, "2%", color=GRAY, fontsize=9, ha="right")
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 24)
    ax.set_ylabel("足りない日の割合（%）")
    ax.set_title("同じ置き方を3つの数え方で（360日を1,000回）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_three_ways.png", SRC)

    # 図2：拠点ごとの割合（そろった16拠点）
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    xs = np.arange(N_SITES)
    ax.bar(xs, tw["site_rates_pct"], color=BLUE)
    ax.axhline(tw["mean_of_site_pct"], color=INK, lw=1)
    ax.axhline(tw["rate_site_formula_pct"], color=ORANGE, lw=1, ls="--")
    ax.text(15.7, tw["mean_of_site_pct"] - 0.03, f"平均 {round_half_up(tw['mean_of_site_pct'], 2):.2f}%", fontsize=8.5, ha="left", va="top", color=INK)
    ax.text(15.7, tw["rate_site_formula_pct"] + 0.03, f"式 {round_half_up(tw['rate_site_formula_pct'], 2):.2f}%", fontsize=8.5, ha="left", va="bottom", color=ORANGE)
    ax.set_xlim(-0.7, 17.6)
    ax.set_xticks(xs, SITES, fontsize=8, rotation=90)
    ax.set_ylim(0, 2.2)
    ax.set_ylabel("足りない日の割合（%）")
    ax.set_title("拠点ごとの足りない日の割合（そろった16拠点、1拠点17個）")
    save(fig, f"a{NO}_site_rates.png", SRC)

    # 図3：1拠点の S と、2つの割合（式）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    Ss = [c["S"] for c in curve]
    ax.plot(Ss, [c["site_formula_pct"] for c in curve], "o-", color=BLUE, label="足りない拠点と日÷全部（式）")
    ax.plot(Ss, [c["any_formula_pct"] for c in curve], "s-", color=ORANGE, label="1つでも足りない拠点がある日（式）")
    for s, v in sim_pts.items():
        ax.plot(s, v["any_site_pct"], "x", color=INK, ms=8)
    ax.plot([], [], "x", color=INK, label="シミュレーション（1,000回）")
    ax.axhline(2, color=GRAY, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(Ss)
    ax.set_xlabel("1拠点の S（個）")
    ax.set_ylabel("割合（%、目盛りは対数）")
    ax.set_title(f"1つでも足りない拠点がある日を2% 以下にするには1拠点{S_any}個")
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    save(fig, f"a{NO}_any_by_S.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    pk = ["mean_of_site_pct", "site_days_pct", "any_site_pct", "any_site_formula_pct", "site_rate_min_pct", "site_rate_max_pct",
          "equal_first_two", "abs_diff_first_two", "mean_short_sites_on_any_day"]
    print(json.dumps({"field_ok": out["field_check"]["all_equal"], "main": {k: tw[k] for k in pk},
                      "mix": {k: twm[k] for k in pk + ["S_each", "S_total"]}, "need_any2": out["need_any2"]}, ensure_ascii=False))
    print("sec", out["run_sec"])


if __name__ == "__main__":
    main()
