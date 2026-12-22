"""2662 3台を5台にすると止まっている割合は何分の1になり、4台にすると3台より止まりにくくなるのか？（台の多数決）

企画156の共通の場（場の種2661）のまま。M1〜M3・M1〜M4・M1〜M5 の過半数（3台は2台、4台は3台、5台は3台が動いていれば動く）。
5台以上はシミュレーションの振れが大きいので、主な値は式（二項の和）、シミュレーションは照らし。
台数1〜9 の式の値を並べ、シミュレーションは1〜6台だけ数える（7台以上は10,000年でも数回しか止まらないので使わない）。
確かめ：場の作り直し（make_field(seed=266201〜266205, n=5)）、割合0.5%・2%（make_field(seed=2662, n=5, p=…)）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, system_stats, down_thr, need_alive, formula_down, field_check,
                    FIELD_EXPECTED, round_half_up, q_inv, T_YEAR, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2662
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画156の共通の場（乱数 seed 2661）"
SIM_MAX_N = 6


def R(x, nd=4):
    return round_half_up(x, nd)


def sim_n(F, n):
    return system_stats(count_sweep(take(F, range(n))), down_thr(n))


def three_four_five(F, p):
    r = {n: sim_n(F, n) for n in (3, 4, 5)}
    return {"p_pct": p * 100,
            "min3": R(r[3]["minutes"].mean()), "min4": R(r[4]["minutes"].mean()), "min5": R(r[5]["minutes"].mean()),
            "ratio_3_over_5_sim": R(r[3]["minutes"].mean() / r[5]["minutes"].mean()),
            "ratio_4_over_3_sim": R(r[4]["minutes"].mean() / r[3]["minutes"].mean()),
            "formula_min3": R(formula_down(3, p) * T_YEAR), "formula_min4": R(formula_down(4, p) * T_YEAR),
            "formula_min5": R(formula_down(5, p) * T_YEAR),
            "ratio_3_over_5_formula": R(formula_down(3, p) / formula_down(5, p)),
            "ratio_4_over_3_formula": R(formula_down(4, p) / formula_down(3, p)),
            "zero_years5_pct": R((r[5]["minutes"] == 0).mean() * 100, 2)}


def main():
    t0 = time.time()
    p = 0.01
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, sims = [], {}
    for n in range(1, 10):
        f = formula_down(n, p)
        row = {"machines": n, "need_alive": need_alive(n), "down_thr": down_thr(n),
               "formula_frac_pct": R(f * 100, 10), "formula_min_per_year": R(f * T_YEAR, 6)}
        if n <= SIM_MAX_N:
            r = sim_n(F, n); sims[n] = r
            row.update({"sim_frac_pct": R(r["frac"] * 100, 6), "sim_min_mean": R(r["minutes"].mean()),
                        "sim_over_formula": R(r["frac"] / f), "sim_count_mean": R(r["count"].mean()),
                        "sim_total_episodes": int(r["count"].sum()),
                        "sim_zero_years_pct": R((r["minutes"] == 0).mean() * 100, 2)})
        else:
            row.update({"sim_frac_pct": None, "sim_min_mean": None, "sim_over_formula": None, "sim_count_mean": None,
                        "sim_total_episodes": None, "sim_zero_years_pct": None})
        rows.append(row)
    m5 = sims[5]["minutes"]
    with open(DATA / "five_minutes_by_year.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo); w.writerow(["year", "three_minutes", "four_minutes", "five_minutes"])
        for y in range(len(m5)):
            w.writerow([y + 1, int(sims[3]["minutes"][y]), int(sims[4]["minutes"][y]), int(m5[y])])
    del F
    main = three_four_five_from(sims, p)
    main["five_min_p90"] = float(q_inv(m5, .9)); main["five_min_p99"] = float(q_inv(m5, .99))
    main["five_years_positive"] = int((m5 > 0).sum())
    main["four_over_three_by_formula_terms"] = {
        "three_formula": "3p^2-2p^3", "four_formula": "6p^2(1-p)^2+4p^3(1-p)+p^4"}
    out["main"] = main
    out["by_machines"] = rows

    checks = [dict(label="共通の場", seed=2661, **main_short(main))]
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k, n=5)   # 5台だけを作る（企画の詳しい決まり の作り直しの見込みと同じ作り方）
        c = three_four_five(Fk, p); del Fk
        checks.append(dict(label="場の作り直し", seed=NO * 100 + k, **c))
    for pp in (0.005, 0.02):
        G = make_field(seed=NO, n=5, p=pp)
        c = three_four_five(G, pp); del G
        checks.append(dict(label=f"割合{pp * 100:g}%", seed=NO, **c))
    out["checks"] = checks
    rf = [c for c in checks if c["label"] == "場の作り直し"]
    out["refield_range"] = {k: [min(c[k] for c in rf), max(c[k] for c in rf)]
                            for k in ("min3", "min4", "min5", "ratio_3_over_5_sim", "ratio_4_over_3_sim", "zero_years5_pct")}

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    wcsv(RES / "by_machines.csv", rows)
    wcsv(RES / "checks.csv", checks)

    # 図1：台数1〜9 の1年に止まっている分（式、対数の目盛り）とシミュレーション（1〜6台）
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ns = [r["machines"] for r in rows]
    fm = [r["formula_min_per_year"] for r in rows]
    odd = [n % 2 == 1 for n in ns]
    ax.plot(ns, fm, color=GRAY, lw=1, zorder=1)
    ax.scatter([n for n, o in zip(ns, odd) if o], [v for v, o in zip(fm, odd) if o], color=BLUE, s=45, zorder=3, label="式（奇数の台数）")
    ax.scatter([n for n, o in zip(ns, odd) if not o], [v for v, o in zip(fm, odd) if not o], color=ORANGE, s=45, zorder=3,
               label="式（偶数の台数）")
    sn = [r["machines"] for r in rows if r["sim_min_mean"] is not None]
    sv = [r["sim_min_mean"] for r in rows if r["sim_min_mean"] is not None]
    ax.scatter(sn, sv, facecolor="none", edgecolor=INK, s=110, lw=1, zorder=2, label="シミュレーション（1〜6台、照らし）")
    for n, v in zip(ns, fm):
        lab = f"{v:,.1f}" if v >= 1 else (f"{v:.3f}" if v >= 0.01 else f"{v:.4f}")
        ax.text(n + 0.12, v * 1.6, lab, fontsize=8)
    ax.set_yscale("log"); ax.set_ylim(0.002, 30000)
    ax.set_xticks(ns); ax.set_xlabel("台数（先頭の n 台、過半数で動く）"); ax.set_ylabel("1年に全体が止まっている分（分、対数の目盛り）")
    ax.set_title("偶数の台数は、1つ少ない奇数の台数より止まりやすい（式）")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, f"a{NO}_by_machines.png", SRC + "。式は台が独立のときの二項の和")

    # 図2：5台の年ごとの分（ほとんどの年は0分）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = [0, 1, 25, 50, 100, 150, 200, 300, 10**9]
    lab = ["0分", "1〜24", "25〜49", "50〜99", "100〜149", "150〜199", "200〜299", "300分以上"]
    h = [int(((m5 >= bins[i]) & (m5 < bins[i + 1])).sum()) for i in range(len(lab))]
    ax.bar(np.arange(len(lab)), h, 0.65, color=[GRAY] + [BLUE] * (len(lab) - 1))
    for i, v in enumerate(h):
        ax.text(i, v + 120, f"{v:,}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(lab))); ax.set_xticklabels(lab, fontsize=9)
    ax.set_xlabel("その年に5台の全体が止まった分"); ax.set_ylabel("年の数（10,000年のうち）"); ax.set_ylim(0, 10000)
    ax.set_title(f"5台は{main['five_zero_years_pct']:.2f}%の年が0分。平均{main['min5']:.3f}分は少ない年で決まる")
    save(fig, f"a{NO}_five_by_year.png", SRC + "。もとの数は data/five_minutes_by_year.csv")

    # 図3：確かめ（作り直し・割合）での 3台÷5台 と 4台÷3台
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.4))
    labs = [("共通の場" if c["label"] == "共通の場" else (f"作り直し\n{c['seed']}" if c["label"] == "場の作り直し"
             else c["label"].replace("割合", "割合\n"))) for c in checks]
    xs = np.arange(len(checks))
    for ax, key, title, nd in ((axs[0], "ratio_3_over_5", "3台÷5台（何分の1か）", 1), (axs[1], "ratio_4_over_3", "4台÷3台（何倍か）", 3)):
        ax.bar(xs - 0.2, [c[key + "_formula"] for c in checks], 0.38, color=BLUE, label="式")
        ax.bar(xs + 0.2, [c[key + "_sim"] for c in checks], 0.38, color=ORANGE, label="シミュレーション（照らし）")
        for i, c in enumerate(checks):
            ax.text(i + 0.2, c[key + "_sim"] * 1.02, f"{c[key + '_sim']:.{nd}f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
        ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=6.5)
        ax.set_title(title, fontsize=11); ax.set_ylim(0, max(c[key + "_sim"] for c in checks) * 1.3)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("置き方を変えた確かめ：5台は振れが大きく、4台は3台の約2倍止まる", fontsize=12)
    fig.tight_layout()
    save(fig, f"a{NO}_ratio_checks.png", SRC + "。作り直しは種 266201〜266205、割合は種 2662")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("main", "refield_range")}, ensure_ascii=False, indent=1))
    for r in rows:
        print(r)
    for c in checks:
        print(c)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def three_four_five_from(sims, p):
    r = sims
    d = {"p_pct": p * 100,
         "min3": R(r[3]["minutes"].mean()), "min4": R(r[4]["minutes"].mean()), "min5": R(r[5]["minutes"].mean()),
         "ratio_3_over_5_sim": R(r[3]["minutes"].mean() / r[5]["minutes"].mean()),
         "ratio_4_over_3_sim": R(r[4]["minutes"].mean() / r[3]["minutes"].mean()),
         "formula_min3": R(formula_down(3, p) * T_YEAR), "formula_min4": R(formula_down(4, p) * T_YEAR),
         "formula_min5": R(formula_down(5, p) * T_YEAR),
         "ratio_3_over_5_formula": R(formula_down(3, p) / formula_down(5, p), 3),
         "ratio_4_over_3_formula": R(formula_down(4, p) / formula_down(3, p), 3),
         "zero_years5_pct": R((r[5]["minutes"] == 0).mean() * 100, 2),
         "formula_frac3_pct": R(formula_down(3, p) * 100, 6), "formula_frac4_pct": R(formula_down(4, p) * 100, 6),
         "formula_frac5_pct": R(formula_down(5, p) * 100, 8),
         "sim_frac3_pct": R(r[3]["frac"] * 100, 6), "sim_frac4_pct": R(r[4]["frac"] * 100, 6),
         "sim_frac5_pct": R(r[5]["frac"] * 100, 8),
         "five_sim_over_formula": R(r[5]["frac"] / formula_down(5, p)),
         "five_zero_years_pct": R((r[5]["minutes"] == 0).mean() * 100, 2),
         "count3_mean": R(r[3]["count"].mean()), "count4_mean": R(r[4]["count"].mean()), "count5_mean": R(r[5]["count"].mean()),
         "ep_len3_mean": R(r[3]["ep_len"].mean()), "ep_len4_mean": R(r[4]["ep_len"].mean()), "ep_len5_mean": R(r[5]["ep_len"].mean())}
    return d


def main_short(m):
    keys = ("p_pct", "min3", "min4", "min5", "ratio_3_over_5_sim", "ratio_4_over_3_sim", "formula_min3", "formula_min4",
            "formula_min5", "ratio_3_over_5_formula", "ratio_4_over_3_formula", "zero_years5_pct")
    d = {k: m[k] for k in keys}
    p = m["p_pct"] / 100
    d["ratio_3_over_5_formula"] = R(formula_down(3, p) / formula_down(5, p))
    d["ratio_4_over_3_formula"] = R(formula_down(4, p) / formula_down(3, p))
    return d


if __name__ == "__main__":
    main()
