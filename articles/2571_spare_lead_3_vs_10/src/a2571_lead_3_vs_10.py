"""2571 週1回の補充で届くまで3日と10日とでは、足りない日2%に要る予備は何倍違い、まとめたときの減り方は変わるのか？（予備の置き分け）

企画148の共通の場（場の種2565）で、届くまでの日数（共通の場は5日）を3日と10日にする。
分けて置く（16×S）と1か所にまとめる（S）の S を式（common.need_S）で決め、シミュレーション（common.short_days）で確かめる。
確かめに、届くまで1〜14日の曲線と上限1%・5% を並べる。場面の乱数は使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, protect, short_rate, need_S, short_days, field_check, round_half_up, FIELD_EXPECTED,
                    N_SITES, MU, REVIEW, TARGET, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2571
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"
LEADS = list(range(1, 15))
MAIN_LEADS = [3, 5, 10]


def one(lead, target=TARGET):
    k = protect(lead, REVIEW)
    a, b = need_S(MU, lead, REVIEW, target), need_S(MU * N_SITES, lead, REVIEW, target)
    km = float(k.mean())
    return {"lead": lead, "target_pct": 100 * target, "protect": [int(v) for v in k], "protect_mean": km,
            "S_site": a, "S_sep_total": N_SITES * a, "S_pool": b, "cut_pct": 100 * (1 - b / (N_SITES * a)),
            "ratio_sep_pool": N_SITES * a / b,
            "mean_need_site": MU * km, "mean_need_pool": MU * N_SITES * km,
            "buffer_site": a - MU * km, "buffer_sep_total": N_SITES * (a - MU * km), "buffer_pool": b - MU * N_SITES * km,
            "rate_site_formula_pct": 100 * short_rate(a, MU, lead), "rate_pool_formula_pct": 100 * short_rate(b, MU * N_SITES, lead)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    pool = dem.sum(axis=2)
    curve = [one(L) for L in LEADS]
    by = {r["lead"]: r for r in curve}
    for L in MAIN_LEADS:
        r = by[L]
        r["rate_site_sim_pct"] = 100 * float(short_days(dem, r["S_site"], lead=L).mean())
        r["rate_pool_sim_pct"] = 100 * float(short_days(pool, r["S_pool"], lead=L).mean())
    a3, a10 = by[3], by[10]
    out["main"] = {
        "lead3": a3, "lead5": by[5], "lead10": a10,
        "ratio_site_10_over_3": a10["S_site"] / a3["S_site"], "ratio_sep_10_over_3": a10["S_sep_total"] / a3["S_sep_total"],
        "ratio_pool_10_over_3": a10["S_pool"] / a3["S_pool"],
        "ratio_protect_mean_10_over_3": a10["protect_mean"] / a3["protect_mean"],
        "cut_diff_pt_3_minus_10": a3["cut_pct"] - a10["cut_pct"],
        "saved_3": a3["S_sep_total"] - a3["S_pool"], "saved_10": a10["S_sep_total"] - a10["S_pool"],
    }
    out["curve"] = curve
    tg = []
    for t in (0.01, 0.05):
        for L in (3, 10):
            tg.append(one(L, t))
    out["target"] = tg
    out["target_ratio"] = {f"{int(100 * t)}%": {"ratio_site_10_over_3": [r for r in tg if r["lead"] == 10 and r["target_pct"] == 100 * t][0]["S_site"]
                                                / [r for r in tg if r["lead"] == 3 and r["target_pct"] == 100 * t][0]["S_site"]}
                           for t in (0.01, 0.05)}

    # 書き出し
    keys = ["lead", "target_pct", "protect_mean", "S_site", "S_sep_total", "S_pool", "cut_pct", "ratio_sep_pool",
            "mean_need_site", "buffer_site", "buffer_sep_total", "buffer_pool", "rate_site_formula_pct", "rate_pool_formula_pct"]

    def fmt(v):
        return f"{v:.6f}" if isinstance(v, float) else v
    with open(RES / "by_lead_formula.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys + ["protect"])
        for r in curve + tg:
            w.writerow([fmt(r[k]) for k in keys] + ["・".join(map(str, r["protect"]))])
    with open(RES / "sim_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lead", "S_site", "rate_site_formula_pct", "rate_site_sim_pct", "S_pool", "rate_pool_formula_pct", "rate_pool_sim_pct"])
        for L in MAIN_LEADS:
            r = by[L]
            w.writerow([L, r["S_site"], fmt(r["rate_site_formula_pct"]), fmt(r["rate_site_sim_pct"]), r["S_pool"],
                        fmt(r["rate_pool_formula_pct"]), fmt(r["rate_pool_sim_pct"])])
    with open(DATA / "curve_by_lead.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lead", "protect_mean", "S_sep_total", "S_pool", "cut_pct"])
        for r in curve:
            w.writerow([r["lead"], fmt(r["protect_mean"]), r["S_sep_total"], r["S_pool"], fmt(r["cut_pct"])])

    # 図1：届くまでの日数と予備（分けた合計・まとめた S）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(LEADS, [by[L]["S_sep_total"] for L in LEADS], "o-", color=GRAY, label="分けて置く合計（16×S）")
    ax.plot(LEADS, [by[L]["S_pool"] for L in LEADS], "o-", color=BLUE, label="1か所にまとめた S")
    for L in (3, 10):
        for key, col, dy in (("S_sep_total", INK, 8), ("S_pool", BLUE, -16)):
            ax.annotate(f"{by[L][key]}", (L, by[L][key]), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=9, color=col)
    ax.axvline(5, color=LIGHT, lw=1, ls="--")
    ax.text(5.1, 40, "共通の場（5日）", color=GRAY, fontsize=8.5)
    ax.set_ylim(0, 480)
    ax.set_xticks(LEADS)
    ax.set_xlabel("届くまでの日数")
    ax.set_ylabel("予備（個）")
    ax.set_title("足りない日2% に要る予備（週1回の補充、式）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_S_by_lead.png", SRC)

    # 図2：まとめて減る割合
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(LEADS, [by[L]["cut_pct"] for L in LEADS], "o-", color=BLUE)
    for L in (3, 5, 10):
        ax.annotate(f"{round_half_up(by[L]['cut_pct'], 2):.2f}%", (L, by[L]["cut_pct"]), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9, color=ORANGE if L != 5 else GRAY)
    ax.set_ylim(0, 40)
    ax.set_xticks(LEADS)
    ax.set_xlabel("届くまでの日数")
    ax.set_ylabel("まとめて減る予備の割合（%）")
    ax.set_title("届くまでの日数とまとめて減る割合（式。S が整数なので上下する）")
    save(fig, f"a{NO}_cut_by_lead.png", SRC)

    # 図3：要る数の平均と、ばらつきに備える分（3日・5日・10日）
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=False)
    for ax, (title, mk, bk, unit) in zip(axes, (("1拠点", "mean_need_site", "buffer_site", ""), ("1か所にまとめた所", "mean_need_pool", "buffer_pool", ""))):
        xs = np.arange(3)
        m = [by[L][mk] for L in MAIN_LEADS]; b = [by[L][bk] for L in MAIN_LEADS]
        ax.bar(xs, m, color=LIGHT, label="守る日数の要る数の平均")
        ax.bar(xs, b, bottom=m, color=BLUE, label="ばらつきに備える分（S−平均）")
        for i in range(3):
            ax.text(i, m[i] + b[i] * 1.0 + max(m) * 0.02, f"S＝{m[i] + b[i]:.0f}\n（備え{b[i]:.0f}）", ha="center", fontsize=8.5)
        ax.set_xticks(xs, [f"{L}日" for L in MAIN_LEADS])
        ax.set_ylim(0, max(np.add(m, b)) * 1.3)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("届くまでの日数")
    axes[0].set_ylabel("個")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("S の内わけ（式）", fontsize=13)
    save(fig, f"a{NO}_buffer_split.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    m = out["main"]
    print(json.dumps({"field_ok": out["field_check"]["all_equal"],
                      **{k: v for k, v in m.items() if not k.startswith("lead")},
                      "l3": {k: a3[k] for k in ("S_site", "S_sep_total", "S_pool", "cut_pct", "rate_site_sim_pct", "rate_pool_sim_pct")},
                      "l10": {k: a10[k] for k in ("S_site", "S_sep_total", "S_pool", "cut_pct", "rate_site_sim_pct", "rate_pool_sim_pct")},
                      "target_ratio": out["target_ratio"]}, ensure_ascii=False))
    print("sec", out["run_sec"])


if __name__ == "__main__":
    main()
