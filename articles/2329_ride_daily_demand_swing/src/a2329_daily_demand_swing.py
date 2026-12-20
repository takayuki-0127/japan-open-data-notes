"""2329 1時間に来る人の平均が日ごとに150〜250人と振れると、1日の最長の待ちは、平均の来る人数で見込んだ最長の待ちより何分長いのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日、基準の乗せ方）。
振れる場：日ごとの倍率 f＝np.random.default_rng(2329).uniform(0.75, 1.25, 60) を make_field(seed=2325, day_factor=f) に渡す。
見込み：平均の来る人数の場（基準の場、f＝1）。1日の最長の待ち（ふつうの列）の60日平均を比べる。
確かめ：f の平均にそろえた一定の倍率の場、振れ幅±10%・±40%（同じ一様の乱数を幅だけ変える）、
くり返しの場（k＝1〜10：f は default_rng([2329, k]) から幅±10%・±25%・±40% で、場は make_field(seed=[2329, k])）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, line_stats, seat_stats, field_check, q_inv, round_half_up, FIELD_EXPECTED,
                    DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2329）。企画128の共通の場（乱数 seed 2325）"


def day_max(res, line=0):
    """日ごとの1日の最長の待ち（分）と、日ごとに来た人の数"""
    mx, ppl = [], []
    for g, c in res:
        ok = (g["board"] >= 0) & (g["line"] == line)
        mx.append(float((g["board"] - g["t"])[ok].max()) / 60)
        ppl.append(int(g["size"].sum()))
    return np.array(mx), np.array(ppl)


def stats(res):
    ls = line_stats(res, 0); ss = seat_stats(res)
    mx, ppl = day_max(res)
    return {"mean_wait_min": ls["mean"], "daymax_mean_min": ls["max_mean"], "daymax_max_min": ls["max_max"],
            "daymax_min_min": float(mx.min()), "daymax_q10": float(q_inv(mx, 0.1)), "daymax_q50": float(q_inv(mx, 0.5)),
            "daymax_q90": float(q_inv(mx, 0.9)), "people_per_day": float(ppl.mean()), "cars_per_day": ss["cars"]}, mx, ppl


def factors(seed, a):
    return np.random.default_rng(seed).uniform(1 - a, 1 + a, DAYS)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ ----
    f = factors(2329, 0.25)
    sf, mx_f, ppl_f = stats(run_field(make_field(seed=2325)))
    sv, mx_v, ppl_v = stats(run_field(make_field(seed=2325, day_factor=f)))
    sm, mx_m, ppl_m = stats(run_field(make_field(seed=2325, day_factor=np.full(DAYS, f.mean()))))
    hi = f >= 1
    out["main"] = {
        "factor": {"min": float(f.min()), "max": float(f.max()), "mean": float(f.mean()),
                   "rate_min_per_h": float(200 * f.min()), "rate_max_per_h": float(200 * f.max()),
                   "days_ge1": int(hi.sum()), "days_lt1": int((~hi).sum())},
        "fixed": sf, "varied": sv, "mean_factor_const": sm,
        "diff_daymax_mean_min": sv["daymax_mean_min"] - sf["daymax_mean_min"],
        "ratio_daymax_mean": sv["daymax_mean_min"] / sf["daymax_mean_min"],
        "diff_mean_wait_min": sv["mean_wait_min"] - sf["mean_wait_min"],
        "diff_daymax_vs_meanconst_min": sv["daymax_mean_min"] - sm["daymax_mean_min"],
        "varied_daymax_mean_f_ge1": float(mx_v[hi].mean()), "varied_daymax_mean_f_lt1": float(mx_v[~hi].mean()),
        "varied_f_mean_f_ge1": float(f[hi].mean()), "varied_f_mean_f_lt1": float(f[~hi].mean()),
        "days_varied_over_fixed_mean": int((mx_v > sf["daymax_mean_min"]).sum()),
        "corr_f_daymax": float(np.corrcoef(f, mx_v)[0, 1]),
    }
    # 倍率を0.05刻みの組に分けた日ごとの最長の待ちの平均
    bins = [(0.75, 0.85), (0.85, 0.95), (0.95, 1.05), (1.05, 1.15), (1.15, 1.25)]
    by_bin = []
    for lo, hi_ in bins:
        m = (f >= lo) & (f < hi_)
        by_bin.append({"f_lo": lo, "f_hi": hi_, "days": int(m.sum()), "daymax_mean_min": float(mx_v[m].mean()),
                       "daymax_min_min": float(mx_v[m].min()), "daymax_max_min": float(mx_v[m].max())})
    out["by_factor_bin"] = by_bin

    # ---- 振れ幅を変える（同じ一様の乱数で幅だけ変える） ----
    amp = []
    for a in (0.10, 0.25, 0.40):
        fa = factors(2329, a)
        s, _, _ = stats(run_field(make_field(seed=2325, day_factor=fa)))
        amp.append({"amp": a, "rate_min_per_h": float(200 * fa.min()), "rate_max_per_h": float(200 * fa.max()),
                    "daymax_mean_min": s["daymax_mean_min"], "fixed_daymax_mean_min": sf["daymax_mean_min"],
                    "diff_min": s["daymax_mean_min"] - sf["daymax_mean_min"], "mean_wait_min": s["mean_wait_min"],
                    "daymax_max_min": s["daymax_max_min"], "people_per_day": s["people_per_day"]})
    out["amplitude"] = amp

    # ---- くり返しの場 ----
    rep = []
    for k in range(1, 11):
        a, _, _ = stats(run_field(make_field(seed=[2329, k])))
        row = {"k": k, "fixed_daymax_mean_min": a["daymax_mean_min"], "fixed_mean_wait_min": a["mean_wait_min"],
               "fixed_people_per_day": a["people_per_day"]}
        for amp_a, nm in ((0.10, "a10"), (0.25, "a25"), (0.40, "a40")):
            fk = np.random.default_rng([2329, k]).uniform(1 - amp_a, 1 + amp_a, DAYS)
            b, _, _ = stats(run_field(make_field(seed=[2329, k], day_factor=fk)))
            row[f"f_mean_{nm}"] = float(fk.mean())
            row[f"varied_daymax_mean_min_{nm}"] = b["daymax_mean_min"]
            row[f"diff_min_{nm}"] = b["daymax_mean_min"] - a["daymax_mean_min"]
            row[f"varied_people_per_day_{nm}"] = b["people_per_day"]
        rep.append(row)
    out["repeat"] = rep
    out["repeat_summary"] = {nm: {"diff_min_mean": float(np.mean([x[f"diff_min_{nm}"] for x in rep])),
                                  "diff_min_min": min(x[f"diff_min_{nm}"] for x in rep),
                                  "diff_min_max": max(x[f"diff_min_{nm}"] for x in rep),
                                  "n_positive": int(sum(x[f"diff_min_{nm}"] > 0 for x in rep))} for nm in ("a10", "a25", "a40")}
    out["estimate_kbrief"] = {"varied_daymax_mean_min": 71.590, "fixed_daymax_mean_min": 60.969, "diff_min": 10.621,
                              "varied_mean_wait_min": 38.846, "varied_people_per_day": 2011.45}
    out["estimate_match"] = bool(round_half_up(sv["daymax_mean_min"], 3) == 71.590 and round_half_up(sf["daymax_mean_min"], 3) == 60.969
                                 and round_half_up(sv["mean_wait_min"], 3) == 38.846 and round_half_up(sv["people_per_day"], 2) == 2011.45)

    with open(RES / "a2329_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "amplitude.csv", amp)
    wcsv(RES / "repeat.csv", rep)
    wcsv(RES / "by_factor_bin.csv", by_bin)
    days = [{"day": d + 1, "factor": float(f[d]), "people_varied": int(ppl_v[d]), "daymax_varied_min": float(mx_v[d]),
             "people_fixed": int(ppl_f[d]), "daymax_fixed_min": float(mx_f[d])} for d in range(DAYS)]
    wcsv(DATA / "days_daymax.csv", days)

    # ---- 図1：最長の待ちの60日平均 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    lab = ["平均の来る人数\n（倍率1、見込み）", "倍率を f の平均に\nそろえた一定の日", "日ごとに振れる\n（0.75〜1.25倍）"]
    v = [sf["daymax_mean_min"], sm["daymax_mean_min"], sv["daymax_mean_min"]]
    ax.bar(range(3), v, color=[GRAY, LIGHT, BLUE], width=0.6)
    for k, vv in enumerate(v):
        ax.text(k, vv + 1.2, f"{vv:.3f}分", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylim(0, max(v) * 1.18); ax.set_ylabel("1日の最長の待ちの60日平均（分）")
    ax.set_title("日ごとに来る人数が振れると、最長の待ちの平均は長くなる")
    save(fig, "a2329_daymax_mean.png", SRC)

    # ---- 図2：倍率と日ごとの最長の待ち ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.scatter(f, mx_v, s=22, color=BLUE, label="日ごとに振れる場の1日")
    ax.axhline(sf["daymax_mean_min"], color=GRAY, lw=1.2, ls="--", label=f"見込み（倍率1の60日平均 {sf['daymax_mean_min']:.1f}分）")
    for b in by_bin:
        x0, x1 = b["f_lo"], b["f_hi"]
        ax.plot([x0 + 0.005, x1 - 0.005], [b["daymax_mean_min"]] * 2, color=ORANGE, lw=2.2)
    ax.plot([], [], color=ORANGE, lw=2.2, label="倍率の組（0.1刻み）ごとの平均")
    ax.set_xlabel("その日の倍率 f（1時間に来る人の平均＝200人×f）"); ax.set_ylabel("その日の最長の待ち（分）")
    ax.set_ylim(0, max(mx_v) * 1.1)
    ax.set_title("来る人が多い日ほど最長の待ちが大きく延びる")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a2329_factor_vs_daymax.png", SRC)

    # ---- 図3：振れ幅とくり返しの場 ----
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [3, 5]})
    ax = axs[0]
    va = [x["diff_min"] for x in amp]
    ax.bar(range(3), va, color=[LIGHT, BLUE, ORANGE], width=0.6)
    ax.axhline(0, color=INK, lw=0.8)
    for k, vv in enumerate(va):
        ax.text(k, vv + (0.6 if vv >= 0 else -2.2), f"{vv:+.2f}分", ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(["±10%", "±25%", "±40%"])
    ax.set_xlabel("日ごとの振れ幅"); ax.set_ylabel("最長の待ちの延び（分、見込みとの差）")
    ax.set_ylim(min(0, min(va)) - 3, max(va) * 1.2); ax.set_title("振れ幅（場の種2325）", fontsize=11)
    ax = axs[1]
    w = 0.26
    for j, (nm, col, lb) in enumerate((("a10", LIGHT, "±10%"), ("a25", BLUE, "±25%"), ("a40", ORANGE, "±40%"))):
        vr = [x[f"diff_min_{nm}"] for x in rep]
        ax.bar(np.arange(len(rep)) + (j - 1) * w, vr, width=w, color=col, label=lb)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(rep))); ax.set_xticklabels([str(x["k"]) for x in rep])
    ax.set_xlabel("くり返しの場 k（種 [2329, k]）")
    ax.set_title("くり返しの場（10個）", fontsize=11)
    ax.legend(fontsize=8.5, frameon=False, ncol=3, loc="upper left")
    lo = min(min(x[f"diff_min_{nm}"] for x in rep) for nm in ("a10", "a25", "a40"))
    hi2 = max(max(x[f"diff_min_{nm}"] for x in rep) for nm in ("a10", "a25", "a40"))
    ax.set_ylim(min(0, lo) * 1.2 - 1, hi2 * 1.2)
    fig.suptitle("最長の待ちの延び（振れる場−平均の来る人数の場）", fontsize=12.5, y=1.03)
    save(fig, "a2329_amplitude_repeat.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
