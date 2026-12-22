"""2669 少なくとも1台が止まっている時間は1年のうち何時間あり、そのうち全体が止まっている時間は何%なのか？（台の多数決）

企画156の共通の場（場の種2661）の M1〜M3。止まっている台が1台以上の分（少なくとも1台）と、
2台以上の分（全体が止まる。3台の過半数が欠ける）を数え、2つ目を1つ目で割る（分母は少なくとも1台が止まっている時間）。
確かめ：5台（M1〜M5）、割合0.5%・2%（make_field(seed=2669, n=3, p=…)）、場の作り直し（266901〜266905）。
"""
import csv
import json
import time
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, system_stats, down_thr, formula_down, field_check, FIELD_EXPECTED,
                    round_half_up, q_inv, T_YEAR, P_DOWN, YEARS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2669
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画156の共通の場（乱数 seed 2661）"


def r(x, nd=4):
    return round_half_up(x, nd)


def any1_formula(n, p):
    return 1 - (1 - p) ** n


def exact_k_formula(n, p, k):
    return comb(n, k) * p ** k * (1 - p) ** (n - k)


def measure(Fn, n, p):
    """少なくとも1台（thr=1）と全体（過半数が欠ける）を同じ区切りで数える"""
    S = count_sweep(Fn)
    a = system_stats(S, 1)
    s = system_stats(S, down_thr(n))
    by_k = {k: float((S["length"] * (S["cnt"] == k)).sum()) / YEARS for k in range(1, n + 1)}
    yrs = a["minutes"] > 0
    share_y = np.where(yrs, s["minutes"] / np.maximum(a["minutes"], 1), 0.0) * 100
    return {
        "n": n, "p_pct": p * 100,
        "any1_min_mean": r(a["minutes"].mean()), "any1_hours_mean": r(a["minutes"].mean() / 60, 3),
        "any1_hours_formula": r(any1_formula(n, p) * T_YEAR / 60, 3),
        "any1_frac_pct": r(a["frac"] * 100, 4), "any1_frac_formula_pct": r(any1_formula(n, p) * 100, 4),
        "any1_count_mean": r(a["count"].mean(), 3), "any1_ep_len_mean": r(a["ep_len"].mean(), 2),
        "sys_min_mean": r(s["minutes"].mean()), "sys_hours_mean": r(s["minutes"].mean() / 60, 3),
        "sys_min_formula": r(formula_down(n, p) * T_YEAR),
        "sys_frac_pct": r(s["frac"] * 100, 6), "sys_frac_formula_pct": r(formula_down(n, p) * 100, 6),
        "share_pct": r(s["minutes"].sum() / a["minutes"].sum() * 100, 4),
        "share_formula_pct": r(formula_down(n, p) / any1_formula(n, p) * 100, 4),
        "by_k_min_mean": {str(k): r(v) for k, v in by_k.items()},
        "by_k_min_formula": {str(k): r(exact_k_formula(n, p, k) * T_YEAR) for k in range(1, n + 1)},
        "years_any1_zero": int((~yrs).sum()),
        "year_share_p10_50_90_pct": [r(q_inv(share_y, q), 4) for q in (.1, .5, .9)],
        "year_share_zero_pct": r((share_y == 0).mean() * 100, 2),
        "year_share_max_pct": r(share_y.max(), 4),
    }, a, s, share_y


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    m3, a3, s3, share_y = measure(take(F, range(3)), 3, P_DOWN)
    out["main"] = m3
    out["main"]["sys_share_of_year_pct"] = m3["sys_frac_pct"]
    out["main"]["share_over_year_ratio"] = r(m3["share_pct"] / m3["sys_frac_pct"], 3)
    m5, *_ = measure(take(F, range(5)), 5, P_DOWN)
    out["n5"] = m5
    del F

    # 割合を変える（3台、make_field(seed=2669, n=3, p=…)）
    ps = []
    for p in (0.005, 0.02):
        G = make_field(seed=NO, n=3, p=p)
        mp, *_ = measure(G, 3, p)
        ps.append(mp)
        del G
    out["p_check"] = ps

    # 場を作り直す（266901〜266905、9台の場の M1〜M3）
    ref = []
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k)
        mk, *_ = measure(take(G, range(3)), 3, P_DOWN)
        ref.append({"seed": NO * 100 + k, "any1_hours_mean": mk["any1_hours_mean"], "sys_min_mean": mk["sys_min_mean"],
                    "share_pct": mk["share_pct"]})
        del G
    out["refield"] = ref
    out["refield_range_hours"] = [min(x["any1_hours_mean"] for x in ref), max(x["any1_hours_mean"] for x in ref)]
    out["refield_range_share_pct"] = [min(x["share_pct"] for x in ref), max(x["share_pct"] for x in ref)]

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    keys = ["n", "p_pct", "any1_hours_mean", "any1_hours_formula", "sys_min_mean", "sys_min_formula", "share_pct",
            "share_formula_pct", "any1_count_mean", "any1_ep_len_mean"]
    wcsv(RES / "settings.csv", [{k: x[k] for k in keys} for x in [m3, m5] + ps])
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "years_any1_sys_minutes.csv",
         [{"year": i + 1, "any1_min": int(a3["minutes"][i]), "sys_min": int(s3["minutes"][i]),
           "share_pct": r(share_y[i], 4)} for i in range(YEARS)])

    # 図1：1年の時間を、少なくとも1台と全体で（時間）と、2つの分母での割合
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axs[0]
    lab = ["少なくとも1台が\n止まっている", "全体が止まっている\n（2台以上）"]
    sim = [m3["any1_hours_mean"], m3["sys_hours_mean"]]
    fml = [m3["any1_hours_formula"], m3["sys_min_formula"] / 60]
    x = np.arange(2)
    ax.bar(x - 0.18, sim, 0.36, color=BLUE, label="シミュレーション（1年の平均）")
    ax.bar(x + 0.18, fml, 0.36, color=LIGHT, label="式（台が独立）")
    for i in range(2):
        ax.text(i - 0.18, sim[i] + 5, f"{sim[i]:.3f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, fml[i] + 5, f"{fml[i]:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel("1年の時間（時間）"); ax.set_ylim(0, 310)
    ax.set_title("3台：1年に止まっている時間")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax = axs[1]
    lab2 = ["分母＝1年\n（525,600分）", "分母＝少なくとも1台が\n止まっている時間"]
    v_sim = [m3["sys_frac_pct"], m3["share_pct"]]
    v_fml = [m3["sys_frac_formula_pct"], m3["share_formula_pct"]]
    ax.bar(x - 0.18, v_sim, 0.36, color=ORANGE, label="シミュレーション")
    ax.bar(x + 0.18, v_fml, 0.36, color=LIGHT, label="式")
    for i in range(2):
        ax.text(i - 0.18, v_sim[i] + 0.02, f"{v_sim[i]:.4f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v_fml[i] + 0.02, f"{v_fml[i]:.4f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(lab2, fontsize=9)
    ax.set_ylabel("全体が止まっている割合（%）"); ax.set_ylim(0, 1.25)
    ax.set_title("同じ止まりを2つの分母で割る")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_hours_and_share.png", SRC)

    # 図2：年ごとの「全体÷少なくとも1台」の割合
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bins = np.arange(0, 7.5, 0.25)
    ax.hist(share_y, bins=bins, color=BLUE, edgecolor="white")
    ax.axvline(m3["share_pct"], color=ORANGE, lw=1.5)
    ax.text(m3["share_pct"] + 0.1, ax.get_ylim()[1] * 0.9, f"10,000年を合わせた割合 {m3['share_pct']:.4f}%", color=ORANGE, fontsize=9)
    ax.set_xlabel("その年の、全体が止まった分÷少なくとも1台が止まっていた分（%）")
    ax.set_ylabel("年の数")
    ax.set_title(f"3台：年ごとの割合（0%の年 {m3['year_share_zero_pct']:.2f}%、中央値 {m3['year_share_p10_50_90_pct'][1]:.4f}%）")
    save(fig, f"a{NO}_year_share_hist.png", SRC + "。もとの数は data/years_any1_sys_minutes.csv")

    # 図3：割合 p と台数で、少なくとも1台が止まっている時間のうち全体が止まっている割合
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    pp = np.linspace(0.002, 0.025, 200)
    ax.plot(pp * 100, [formula_down(3, q) / any1_formula(3, q) * 100 for q in pp], color=BLUE, label="3台の式")
    ax.plot(pp * 100, [formula_down(5, q) / any1_formula(5, q) * 100 for q in pp], color=GREEN, label="5台の式")
    pts = [(m3["p_pct"], m3["share_pct"])] + [(x_["p_pct"], x_["share_pct"]) for x_ in ps]
    ax.scatter([a_ for a_, _ in pts], [b_ for _, b_ in pts], color=ORANGE, zorder=3, label="3台のシミュレーション")
    ax.scatter([m5["p_pct"]], [m5["share_pct"]], color=INK, marker="s", zorder=3, label="5台のシミュレーション（照らし）")
    for a_, b_ in pts:
        ax.text(a_ + 0.05, b_ - 0.12, f"{b_:.4f}%", fontsize=8.5)
    ax.set_xlabel("1台が止まっている割合（%）")
    ax.set_ylabel("全体が止まった分÷少なくとも1台の分（%）")
    ax.set_ylim(0, 2.6); ax.set_xlim(0, 2.6)
    ax.set_title("1台の割合が大きいほど、その割合は大きくなる")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, f"a{NO}_share_by_p.png", SRC + "。0.5%・2% は make_field(seed=2669, n=3, p=…)")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
