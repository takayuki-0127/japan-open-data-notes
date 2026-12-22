"""2663 1台が止まっている割合が1%の台と5%の台とで、3台から5台に増やして減る止まりの割合は何倍違うのか？（台の多数決）

1% は企画156の共通の場（場の種2661）の M1〜M5、5% は make_field(seed=2663, n=5, p=0.05) の M1〜M5。
主な値は「何分の1になるか（3台÷5台）」の比で、式（二項の和）で決まる。減った分（1年の分）の比を並べる。
5台の値はシミュレーションの振れが大きいので、シミュレーションは照らしとして書く。
確かめ：割合2%・3%（make_field(seed=2663, n=5, p=…)）、場の作り直し（make_field(seed=266301〜266305, n=5, p=0.01/0.05)）、
直す時間のばらつき係数0（make_field(seed=2663, n=5, p=…, cv=0)）、割合0.1〜10% の式の値。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, system_stats, down_thr, formula_down, down_frac, field_check,
                    FIELD_EXPECTED, round_half_up, q_inv, T_YEAR, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2663
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。1%は企画156の共通の場（乱数 seed 2661）、5%は seed 2663"


def R(x, nd=4):
    return round_half_up(x, nd)


def formula_row(p):
    f3, f5 = formula_down(3, p), formula_down(5, p)
    return {"p_pct": R(p * 100, 4), "formula_frac3_pct": R(f3 * 100, 8), "formula_frac5_pct": R(f5 * 100, 8),
            "formula_min3": R(f3 * T_YEAR), "formula_min5": R(f5 * T_YEAR),
            "formula_factor_3_over_5": R(f3 / f5), "formula_diff_min": R((f3 - f5) * T_YEAR),
            "formula_cut_share_pct": R((1 - f5 / f3) * 100)}


def stats_chunked(F, thr, chunk=2000):
    """count_sweep と system_stats を年 chunk 年ずつに切って流し、まとめる（年どうしは独立で、
    1回の止まりは年の境で切るので、切らずに流したときと同じ値。5% の場は区間が多いのでメモリを抑える）"""
    years = F["start"].shape[0]
    mins, cnts, lens = [], [], []
    for y0 in range(0, years, chunk):
        sl = slice(y0, min(years, y0 + chunk))
        r = system_stats(count_sweep({**F, "start": F["start"][sl], "end": F["end"][sl]}), thr)
        mins.append(r["minutes"]); cnts.append(r["count"]); lens.append(r["ep_len"])
    minutes = np.concatenate(mins)
    return {"minutes": minutes, "count": np.concatenate(cnts), "ep_len": np.concatenate(lens),
            "frac": minutes.sum() / (years * F["T"])}


def sim35(F5, p):
    r3 = stats_chunked(take(F5, range(3)), down_thr(3))
    r5 = stats_chunked(F5, down_thr(5))
    d = {"sim_min3": R(r3["minutes"].mean()), "sim_min5": R(r5["minutes"].mean()),
         "sim_frac3_pct": R(r3["frac"] * 100, 6), "sim_frac5_pct": R(r5["frac"] * 100, 6),
         "sim_factor_3_over_5": R(r3["minutes"].mean() / r5["minutes"].mean()),
         "sim_diff_min": R(r3["minutes"].mean() - r5["minutes"].mean()),
         "sim_count3_mean": R(r3["count"].mean()), "sim_count5_mean": R(r5["count"].mean()),
         "sim_zero_years5_pct": R((r5["minutes"] == 0).mean() * 100, 2),
         "sim_frac5_over_formula": R(r5["frac"] / formula_down(5, p)),
         "sim_frac3_over_formula": R(r3["frac"] / formula_down(3, p))}
    return d, r3, r5


def pair(F1, F5_, label, seed1, seed5):
    """1% の場と5% の場の組で、何分の1の比と減った分の比"""
    a, _, _ = sim35(F1, 0.01)
    b, _, _ = sim35(F5_, 0.05)
    return {"label": label, "seed_1pct": seed1, "seed_5pct": seed5,
            "factor_1pct_sim": a["sim_factor_3_over_5"], "factor_5pct_sim": b["sim_factor_3_over_5"],
            "factor_ratio_sim": R(a["sim_factor_3_over_5"] / b["sim_factor_3_over_5"]),
            "diff_1pct_sim": a["sim_diff_min"], "diff_5pct_sim": b["sim_diff_min"],
            "diff_ratio_sim": R(b["sim_diff_min"] / a["sim_diff_min"]),
            "min5_1pct_sim": a["sim_min5"], "min5_5pct_sim": b["sim_min5"]}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F1 = take(F, range(5)); del F
    G = make_field(seed=NO, n=5, p=0.05)

    f1, f5 = formula_row(0.01), formula_row(0.05)
    s1, _, r5a = sim35(F1, 0.01)
    s5, _, r5b = sim35(G, 0.05)
    main = {"p1": {**f1, **s1, "machine_down_frac_pct": [R(x * 100) for x in down_frac(F1)]},
            "p5": {**f5, **s5, "machine_down_frac_pct": [R(x * 100) for x in down_frac(G)]}}
    main["formula_factor_ratio_1_over_5"] = R(f1["formula_factor_3_over_5"] / f5["formula_factor_3_over_5"], 3)
    main["formula_diff_ratio_5_over_1"] = R(f5["formula_diff_min"] / f1["formula_diff_min"], 3)
    main["sim_factor_ratio_1_over_5"] = R(s1["sim_factor_3_over_5"] / s5["sim_factor_3_over_5"], 3)
    main["sim_diff_ratio_5_over_1"] = R(s5["sim_diff_min"] / s1["sim_diff_min"], 3)
    out["main"] = main
    with open(DATA / "five_minutes_by_year.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo); w.writerow(["year", "five_minutes_1pct", "five_minutes_5pct"])
        for y in range(len(r5a["minutes"])):
            w.writerow([y + 1, int(r5a["minutes"][y]), int(r5b["minutes"][y])])

    # 確かめ
    checks = [pair(F1, G, "主な比べ", 2661, NO)]
    del F1, G
    for k in range(1, 6):
        A = make_field(seed=NO * 100 + k, n=5, p=0.01)
        B = make_field(seed=NO * 100 + k, n=5, p=0.05)
        checks.append(pair(A, B, "場の作り直し", NO * 100 + k, NO * 100 + k)); del A, B
    A = make_field(seed=NO, n=5, p=0.01, cv=0); B = make_field(seed=NO, n=5, p=0.05, cv=0)
    checks.append(pair(A, B, "直す時間いつも120分", NO, NO)); del A, B
    for c in checks:
        c["factor_ratio_formula"] = main["formula_factor_ratio_1_over_5"]
        c["diff_ratio_formula"] = main["formula_diff_ratio_5_over_1"]
    out["checks"] = checks
    rf = [c for c in checks if c["label"] == "場の作り直し"]
    out["refield_range"] = {k: [min(c[k] for c in rf), max(c[k] for c in rf)]
                            for k in ("factor_1pct_sim", "factor_5pct_sim", "factor_ratio_sim", "diff_ratio_sim")}

    # 割合2%・3%（式とシミュレーション）
    mid = []
    for pp in (0.02, 0.03):
        H = make_field(seed=NO, n=5, p=pp)
        s, _, _ = sim35(H, pp); del H
        fr = formula_row(pp)
        mid.append({**fr, **s, "formula_factor_ratio_1pct_over_this": R(f1["formula_factor_3_over_5"] / fr["formula_factor_3_over_5"]),
                    "formula_diff_ratio_this_over_1pct": R(fr["formula_diff_min"] / f1["formula_diff_min"])})
    out["p_mid"] = mid

    # 割合0.1〜10% の式の値
    grid = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1]
    curve = [formula_row(pp) for pp in grid]
    out["formula_curve"] = curve

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    wcsv(RES / "checks.csv", checks)
    wcsv(RES / "p_mid.csv", mid)
    wcsv(DATA / "formula_curve.csv", curve)

    # 図1：1% と 5% の3台・5台（式とシミュレーション）
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.4))
    for ax, key, pl in ((axs[0], "p1", "1%"), (axs[1], "p5", "5%")):
        m = main[key]
        x = np.arange(2)
        fv = [m["formula_min3"], m["formula_min5"]]; sv = [m["sim_min3"], m["sim_min5"]]
        ax.bar(x - 0.18, fv, 0.34, color=BLUE, label="式")
        ax.bar(x + 0.18, sv, 0.34, color=ORANGE, label="シミュレーション（照らし）")
        top = max(fv + sv)
        for i in range(2):
            ax.text(i - 0.18, fv[i] + top * 0.015, f"{fv[i]:,.1f}", ha="center", fontsize=8.5)
            ax.text(i + 0.18, sv[i] + top * 0.015, f"{sv[i]:,.1f}", ha="center", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels(["3台", "5台"])
        ax.set_ylim(0, top * 1.3); ax.set_ylabel("1年に全体が止まっている分（分）")
        ax.set_title(f"1台{pl}：式で{m['formula_factor_3_over_5']:.3f}分の1、{m['formula_diff_min']:,.2f}分減る", fontsize=10.5)
        ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.suptitle(f"何分の1の比は1%が{main['formula_factor_ratio_1_over_5']:.3f}倍、減った分の比は5%が{main['formula_diff_ratio_5_over_1']:.3f}倍（式）",
                 fontsize=12)
    fig.tight_layout()
    save(fig, f"a{NO}_three_five_1_vs_5.png", SRC)

    # 図2：割合ごとの式の値（何分の1と、減った分）
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.2))
    ps = [c["p_pct"] for c in curve]
    axs[0].plot(ps, [c["formula_factor_3_over_5"] for c in curve], color=BLUE, marker="o")
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel("1台が止まっている割合（%、対数の目盛り）"); axs[0].set_ylabel("3台÷5台（何分の1か、対数の目盛り）")
    axs[0].set_title("割合が悪いほど、何分の1かは小さい", fontsize=11)
    axs[1].plot(ps, [c["formula_diff_min"] for c in curve], color=ORANGE, marker="o")
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel("1台が止まっている割合（%、対数の目盛り）"); axs[1].set_ylabel("3台→5台で減る分（1年の分、対数の目盛り）")
    axs[1].set_title("割合が悪いほど、減る分は大きい", fontsize=11)
    for ax, key in ((axs[0], "formula_factor_3_over_5"), (axs[1], "formula_diff_min")):
        for c in curve:
            if c["p_pct"] in (1.0, 5.0):
                ax.scatter([c["p_pct"]], [c[key]], s=80, facecolor="none", edgecolor=INK, zorder=3)
                ax.annotate(f"{c['p_pct']:g}%：{c[key]:,.2f}", (c["p_pct"], c[key]), textcoords="offset points",
                            xytext=(6, 8) if key == "formula_factor_3_over_5" else (9, -14), fontsize=8.5)
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    fig.tight_layout()
    save(fig, f"a{NO}_formula_by_p.png", SRC + "。式は台が独立のときの二項の和。もとの数は data/formula_curve.csv")

    # 図3：確かめ（何分の1の比、1%÷5%）
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    labs = [("主な比べ" if c["label"] == "主な比べ" else (f"作り直し\n{c['seed_1pct']}" if c["label"] == "場の作り直し"
             else "直す時間\nいつも120分")) for c in checks]
    xs = np.arange(len(checks))
    ax.bar(xs, [c["factor_ratio_sim"] for c in checks], 0.6, color=[ORANGE] + [GRAY] * (len(checks) - 1))
    ax.axhline(main["formula_factor_ratio_1_over_5"], color=BLUE, lw=1.5)
    ax.text(-0.45, main["formula_factor_ratio_1_over_5"] * 1.02, f"式 {main['formula_factor_ratio_1_over_5']:.3f}倍",
            color=BLUE, ha="left", fontsize=9)
    for i, c in enumerate(checks):
        ax.text(i, c["factor_ratio_sim"] * 0.5, f"{c['factor_ratio_sim']:.2f}", ha="center", fontsize=8.5, color="white")
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("何分の1の比（1%の台÷5%の台）"); ax.set_ylim(0, max(c["factor_ratio_sim"] for c in checks) * 1.2)
    ax.set_title("シミュレーションの比は、5台の振れで式のまわりに散らばる（照らし）")
    save(fig, f"a{NO}_ratio_checks.png", SRC + "。作り直しは種 266301〜266305")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("main", "refield_range", "p_mid")}, ensure_ascii=False, indent=1))
    for c in checks:
        print(c)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
