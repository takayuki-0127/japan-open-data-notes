"""2664 3台を同じ部屋に置き、部屋ごと止まる割合が0.1%あると、3台を独立と見て掛けた見込みより、止まっている割合は何倍になるのか？（台の多数決）

企画156の共通の場（場の種2661）の M1〜M3 を1つの部屋に置く。部屋が止まると中の3台は全部止まる。
部屋の止まりは make_field(seed=2664, n=1, p=0.001)（直すまで平均120分、台と同じ作り方）。
system_stats_all(F3, 2, groups=[((部屋の start, end), [0, 1, 2])]) で全体の止まりを数える。
比べる式：部屋が止まるか3台の過半数が止まる割合＝q＋(1−q)(3p²−2p³)。独立と見た式 3p²−2p³ と比べる。
確かめ：部屋の止まり0.01%（seed 266401）・0.5%（seed 266402）、部屋の作り直し（0.1%、seed 266403〜266405）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, system_stats, system_stats_all, down_thr, formula_down, down_frac,
                    field_check, FIELD_EXPECTED, round_half_up, q_inv, T_YEAR, YEARS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2664
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。台は企画156の共通の場（乱数 seed 2661）、部屋は seed 2664"
P = 0.01


def R(x, nd=4):
    return round_half_up(x, nd)


def summ(r):
    m = r["minutes"]
    return {"frac_pct": R(r["frac"] * 100, 6), "min_mean": R(m.mean()), "count_mean": R(r["count"].mean()),
            "ep_len_mean": R(r["ep_len"].mean()), "ep_len_median": float(q_inv(r["ep_len"], .5)),
            "ep_len_p90": float(q_inv(r["ep_len"], .9)), "zero_years_pct": R((m == 0).mean() * 100, 2),
            "min_median": float(q_inv(m, .5)), "min_p90": float(q_inv(m, .9)), "min_p99": float(q_inv(m, .99))}


def with_room(F3, q, seed, indep_frac):
    Rm = make_field(seed=seed, n=1, p=q)
    rs, re_ = Rm["start"][:, 0], Rm["end"][:, 0]
    r = system_stats_all(F3, down_thr(3), groups=[((rs, re_), [0, 1, 2])])
    room_min = (re_ - rs).sum(1)                       # 年ごとの部屋が止まっている分（その間は全体も止まっている）
    ind = formula_down(3, P)
    fq = q + (1 - q) * ind
    d = {"q_pct": q * 100, "seed": seed, **summ(r),
         "room_frac_pct": R(down_frac(Rm)[0] * 100, 6), "room_min_mean": R(room_min.mean()),
         "room_share_of_system_pct": R(room_min.sum() / r["minutes"].sum() * 100, 2),
         "machine_only_min_mean": R((r["minutes"] - room_min).mean()),
         "room_stops_mean": R(((Rm["end"] > Rm["start"]) & (Rm["start"] > 0)).sum() / YEARS),
         "formula_pct": R(fq * 100, 6), "formula_min": R(fq * T_YEAR),
         "ratio_formula": R(fq / ind, 3), "ratio_sim_vs_indep_formula": R(r["frac"] / ind, 3),
         "ratio_sim_vs_indep_sim": R(r["frac"] / indep_frac, 3)}
    return d, r, room_min


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F3 = take(F, range(3)); del F
    r0 = system_stats(count_sweep(F3), down_thr(3))
    ind = formula_down(3, P)
    indep = {**summ(r0), "formula_pct": R(ind * 100, 6), "formula_min": R(ind * T_YEAR)}
    main, r1, room_min = with_room(F3, 0.001, NO, r0["frac"])
    out["main"] = {"independent": indep, "room": main}

    with open(DATA / "minutes_by_year.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo); w.writerow(["year", "independent_minutes", "room_case_minutes", "room_down_minutes"])
        for y in range(YEARS):
            w.writerow([y + 1, int(r0["minutes"][y]), int(r1["minutes"][y]), int(room_min[y])])
    # 1回の長さの散らばり（図2のもと）
    edges = [1, 15, 30, 60, 90, 120, 180, 240, 360, 10**9]
    lab = ["1〜14", "15〜29", "30〜59", "60〜89", "90〜119", "120〜179", "180〜239", "240〜359", "360分以上"]
    hist = []
    for i, l in enumerate(lab):
        a = int(((r0["ep_len"] >= edges[i]) & (r0["ep_len"] < edges[i + 1])).sum())
        b = int(((r1["ep_len"] >= edges[i]) & (r1["ep_len"] < edges[i + 1])).sum())
        hist.append({"ep_len_bin": l, "independent_eps": a, "room_case_eps": b})
    with open(DATA / "ep_len_hist.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(hist[0].keys())); w.writeheader(); w.writerows(hist)

    checks = [main]
    for q, sd in ((0.0001, 266401), (0.005, 266402), (0.001, 266403), (0.001, 266404), (0.001, 266405)):
        d, _, _ = with_room(F3, q, sd, r0["frac"])
        checks.append(d)
    out["checks"] = checks
    rf = [c for c in checks if c["q_pct"] == 0.1 and c["seed"] != NO]
    out["room_refield_range"] = {k: [min(c[k] for c in rf), max(c[k] for c in rf)]
                                 for k in ("ratio_sim_vs_indep_formula", "room_frac_pct", "min_mean")}
    with open(RES / "checks.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(checks[0].keys())); w.writeheader(); w.writerows(checks)

    # 図1：独立の見込みと部屋ありの1年の分（部屋が止まっている分と、そのほかの分）
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = np.arange(4)
    labs = ["独立の式\n3p²−2p³", "独立の\nシミュレーション", "部屋ありの式\nq＋(1−q)(3p²−2p³)", "部屋ありの\nシミュレーション"]
    ax.bar(x[0], indep["formula_min"], 0.6, color=BLUE)
    ax.bar(x[1], indep["min_mean"], 0.6, color=ORANGE)
    ax.bar(x[2], main["formula_min"], 0.6, color=BLUE)
    ax.bar(x[3], main["room_min_mean"], 0.6, color=GRAY, label="部屋が止まっている分")
    ax.bar(x[3], main["machine_only_min_mean"], 0.6, bottom=main["room_min_mean"], color=ORANGE, label="部屋は動いていて2台以上止まった分")
    vals = [indep["formula_min"], indep["min_mean"], main["formula_min"], main["min_mean"]]
    for i, v in enumerate(vals):
        ax.text(i, v + 12, f"{v:,.1f}分", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("1年に全体が止まっている分（分）"); ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title(f"部屋ごと止まる0.1%を入れると、独立の式の{main['ratio_formula']:.3f}倍（式）・{main['ratio_sim_vs_indep_formula']:.3f}倍（シミュレーション）",
                 fontsize=10.5)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    save(fig, f"a{NO}_room_vs_independent.png", SRC + "。もとの数は data/minutes_by_year.csv")

    # 図2：1回の止まりの長さ（独立と部屋あり）
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    xs = np.arange(len(hist))
    ax.bar(xs - 0.2, [h["independent_eps"] / YEARS for h in hist], 0.38, color=BLUE, label=f"独立（1年{indep['count_mean']:.2f}回）")
    ax.bar(xs + 0.2, [h["room_case_eps"] / YEARS for h in hist], 0.38, color=ORANGE, label=f"部屋あり（1年{main['count_mean']:.2f}回）")
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_xlabel("1回の止まりの長さ（分）"); ax.set_ylabel("1年あたりの回数")
    ax.set_title(f"1回の長さの平均 独立{indep['ep_len_mean']:.2f}分、部屋あり{main['ep_len_mean']:.2f}分")
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"a{NO}_episode_length.png", SRC + "。もとの数は data/ep_len_hist.csv")

    # 図3：部屋の止まりを変えた確かめ（独立の式の何倍か）
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    cl = [f"部屋{c['q_pct']:g}%\n" + ("主な比べ" if c["seed"] == NO else f"種{c['seed']}") for c in checks]
    xs = np.arange(len(checks))
    ax.bar(xs - 0.2, [c["ratio_formula"] for c in checks], 0.38, color=BLUE, label="式")
    ax.bar(xs + 0.2, [c["ratio_sim_vs_indep_formula"] for c in checks], 0.38, color=ORANGE, label="シミュレーション")
    for i, c in enumerate(checks):
        ax.text(i + 0.2, c["ratio_sim_vs_indep_formula"] + 0.3, f"{c['ratio_sim_vs_indep_formula']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(cl, fontsize=8)
    ax.set_ylabel("独立の式（0.0298%）の何倍か"); ax.set_ylim(0, max(c["ratio_sim_vs_indep_formula"] for c in checks) * 1.15)
    ax.set_title("部屋の止まりの割合が大きいほど、独立の見込みから離れる")
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_room_checks.png", SRC + "。確かめの部屋は種 266401〜266405")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("main", "room_refield_range")}, ensure_ascii=False, indent=1))
    for c in checks:
        print(c)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
