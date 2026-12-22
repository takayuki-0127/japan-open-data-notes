"""2661 1台が止まっている割合が1%のとき、3台の過半数で動く仕組みが止まっている割合は、1台だけのときの何分の1になるのか？（台の多数決）

企画156の共通の場（場の種2661）のまま。1台＝M1 だけ、3台＝M1〜M3 の過半数（2台以上止まると全体が止まる）。
「何分の1」は式 p ÷ (3p²−2p³) で決まる値。シミュレーションは式と合うことの確かめと、年ごとの振れを数える。
確かめ：場の作り直し（make_field(seed=266101〜266105)）、割合0.5%・2%（make_field(seed=2661, n=3, p=…)）、
直す時間のばらつき係数0（make_field(seed=2661, n=3, cv=0)）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, system_stats, down_thr, formula_down, down_frac, field_check,
                    FIELD_EXPECTED, round_half_up, q_inv, T_YEAR, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2661
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画156の共通の場（乱数 seed 2661）"


def R(x, nd=4):
    return round_half_up(x, nd)


def one_and_three(F):
    """1台（M1）と3台（M1〜M3 の過半数）の止まり"""
    r1 = system_stats(count_sweep(take(F, range(1))), 1)
    r3 = system_stats(count_sweep(take(F, range(3))), down_thr(3))
    return r1, r3


def summ(r):
    m = r["minutes"]
    return {"frac_pct": R(r["frac"] * 100, 6), "min_mean": R(m.mean()), "count_mean": R(r["count"].mean()),
            "ep_len_mean": R(r["ep_len"].mean()), "ep_len_median": float(q_inv(r["ep_len"], .5)),
            "ep_len_p90": float(q_inv(r["ep_len"], .9)),
            "zero_years_pct": R((m == 0).mean() * 100, 2), "min_p10": float(q_inv(m, .1)), "min_median": float(q_inv(m, .5)),
            "min_p90": float(q_inv(m, .9)), "min_p99": float(q_inv(m, .99)), "min_max": float(m.max())}


def compare(r1, r3, p, label, seed):
    f1, f3 = formula_down(1, p), formula_down(3, p)
    return {"label": label, "seed": seed, "p_pct": p * 100,
            "one_frac_pct": R(r1["frac"] * 100, 6), "three_frac_pct": R(r3["frac"] * 100, 6),
            "three_min_mean": R(r3["minutes"].mean()),
            "ratio_sim": R(r1["frac"] / r3["frac"]), "formula_three_pct": R(f3 * 100, 6),
            "formula_three_min": R(f3 * T_YEAR), "ratio_formula": R(f1 / f3),
            "three_count_mean": R(r3["count"].mean()), "three_ep_len_mean": R(r3["ep_len"].mean())}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fr = down_frac(F)
    r1, r3 = one_and_three(F)
    del F
    p = 0.01
    main = {"one": summ(r1), "three": summ(r3),
            "one_machine_down_frac_pct_m1_m3": [R(x * 100) for x in fr[:3]],
            "formula_one_pct": R(formula_down(1, p) * 100, 6), "formula_three_pct": R(formula_down(3, p) * 100, 6),
            "formula_one_min": R(formula_down(1, p) * T_YEAR), "formula_three_min": R(formula_down(3, p) * T_YEAR),
            "ratio_formula": R(formula_down(1, p) / formula_down(3, p), 3),
            "ratio_sim": R(r1["frac"] / r3["frac"], 3),
            "three_sim_over_formula": R(r3["frac"] / formula_down(3, p)),
            "three_years_over_formula_min_pct": R((r3["minutes"] > formula_down(3, p) * T_YEAR).mean() * 100, 2)}
    out["main"] = main

    # 年ごとの3台の分（図のもと）
    m3 = r3["minutes"].astype(int)
    with open(DATA / "three_minutes_by_year.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["year", "three_minutes", "three_count", "one_minutes"])
        for y in range(len(m3)):
            w.writerow([y + 1, m3[y], int(r3["count"][y]), int(r1["minutes"][y])])

    # 確かめ
    checks = [compare(r1, r3, p, "共通の場", 2661)]
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        a, b = one_and_three(Fk); del Fk
        checks.append(compare(a, b, p, "場の作り直し", NO * 100 + k))
    for pp in (0.005, 0.02):
        G = make_field(seed=NO, n=3, p=pp)
        a, b = one_and_three(G); del G
        checks.append(compare(a, b, pp, f"割合{pp * 100:g}%", NO))
    G = make_field(seed=NO, n=3, cv=0)
    a, b = one_and_three(G); del G   # cv=0：直す時間はいつも120分
    c = compare(a, b, p, "直す時間いつも120分", NO); c["three_ep_len_median"] = float(q_inv(b["ep_len"], .5)); checks.append(c)
    out["checks"] = checks
    rf = [c["ratio_sim"] for c in checks if c["label"] == "場の作り直し"]
    mf = [c["three_min_mean"] for c in checks if c["label"] == "場の作り直し"]
    out["refield_range"] = {"ratio_sim": [min(rf), max(rf)], "three_min_mean": [min(mf), max(mf)]}

    with open(RES / "checks.csv", "w", newline="", encoding="utf-8") as f:
        keys = list(checks[0].keys()) + ["three_ep_len_median"]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(checks)
    with open(RES / "main_one_three.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["machines", "sim_frac_pct", "sim_min_mean", "formula_frac_pct", "formula_min", "count_mean", "ep_len_mean",
                    "zero_years_pct", "min_p90", "min_p99"])
        for n, s in (("1", main["one"]), ("3", main["three"])):
            w.writerow([n, s["frac_pct"], s["min_mean"], main[f"formula_{'one' if n == '1' else 'three'}_pct"],
                        main[f"formula_{'one' if n == '1' else 'three'}_min"], s["count_mean"], s["ep_len_mean"],
                        s["zero_years_pct"], s["min_p90"], s["min_p99"]])

    # 図1：1台と3台の1年に止まっている分（式とシミュレーション）
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    x = np.arange(2)
    sim = [main["one"]["min_mean"], main["three"]["min_mean"]]
    frm = [main["formula_one_min"], main["formula_three_min"]]
    ax.bar(x - 0.18, frm, 0.34, color=BLUE, label="式（台が独立）")
    ax.bar(x + 0.18, sim, 0.34, color=ORANGE, label="シミュレーション（10,000年の平均）")
    for i in range(2):
        ax.text(i - 0.18, frm[i] + 80, f"{frm[i]:,.1f}分", ha="center", fontsize=9)
        ax.text(i + 0.18, sim[i] + 80, f"{sim[i]:,.1f}分", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["1台だけ（M1）", "3台の過半数（M1〜M3）"])
    ax.set_ylabel("1年に止まっている分（分）"); ax.set_ylim(0, 6300)
    ax.set_title(f"3台の過半数は1台の{main['ratio_formula']:.3f}分の1（式）、{main['ratio_sim']:.3f}分の1（シミュレーション）",
                 fontsize=11.5)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.8))
    save(fig, f"a{NO}_one_vs_three.png", SRC)

    # 図2：3台の1年に止まった分の年ごとの散らばり
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.arange(0, 1000, 25)
    ax.hist(np.minimum(m3, 990), bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
    ax.axvline(main["formula_three_min"], color=ORANGE, lw=1.5)
    ax.text(main["formula_three_min"] + 10, ax.get_ylim()[1] * 0.92, f"式の平均 {main['formula_three_min']:.1f}分",
            color=ORANGE, fontsize=9)
    ax.set_xlabel("その年に3台の全体が止まった分（975分以上は右端にまとめた）"); ax.set_ylabel("年の数（10,000年のうち）")
    ax.set_title(f"0分の年が{main['three']['zero_years_pct']:.2f}%、90%点{main['three']['min_p90']:.0f}分・99%点{main['three']['min_p99']:.0f}分")
    ax.set_xlim(0, 1000)
    save(fig, f"a{NO}_three_by_year.png", SRC + "。もとの数は data/three_minutes_by_year.csv")

    # 図3：置き方を変えた確かめでの「何分の1」
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    labs = []
    for c in checks:
        if c["label"] == "場の作り直し":
            labs.append(f"作り直し\n{c['seed']}")
        elif c["label"] == "直す時間いつも120分":
            labs.append("直す時間\nいつも120分")
        else:
            labs.append(c["label"].replace("割合", "割合\n"))
    xs = np.arange(len(checks))
    ax.bar(xs - 0.2, [c["ratio_formula"] for c in checks], 0.38, color=BLUE, label="式")
    ax.bar(xs + 0.2, [c["ratio_sim"] for c in checks], 0.38, color=ORANGE, label="シミュレーション")
    for i, c in enumerate(checks):
        ax.text(i + 0.2, c["ratio_sim"] + 1.2, f"{c['ratio_sim']:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=7.5)
    ax.set_ylabel("1台÷3台（何分の1か）"); ax.set_ylim(0, max(c["ratio_sim"] for c in checks) * 1.15)
    ax.set_title("置き方を変えても、何分の1かは式 1÷(3p−2p²) のまわりに出る")
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_ratio_checks.png", SRC + "。作り直しは種 266101〜266105")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
