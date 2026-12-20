"""2482 1時間の往復を20から40に倍にすると、待ち時間は倍になるのか、何倍になるのか？（狭い通路）

企画141の共通の場（場の種2481）の乱数を、来る量に合わせて伸び縮みさせて使う（arrivals(field, 台数)）。
120m・すれ違える場所なし・先に待ち始めた方が先のまま、行き帰りとも1時間20台と40台で、1回あたりの待ち時間の平均の比を数える。
比べる目安（推測）：窓口の式「埋まり具合÷空いている割合」に、埋まり具合＝往復÷（頭打ちの量）を当てる。
頭打ちの量＝1時間80往復のときの、8時間のうちに奥に着いた行きの台数÷8 の30日の平均（この記事で数える）。
確かめ：10・30往復も並べる（10〜40往復を2往復ずつ）、40往復の日ごとの値の散らばり、通路60・200m、場の種を変える（248201〜248205）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2482×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS)

NO = 2482
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の倉庫の狭い通路、共通の場（120m・30日、乱数 seed 2481）"


def summarize(r, trips, label=""):
    w = r["wait"].astype(float); g = r["dir"] == 1
    day_means = np.array([w[r["day"] == d].mean() for d in range(DAYS)])
    return {"variant": label, "trips_per_h": trips, "n": int(len(w)),
            "mean_wait": float(w.mean()), "mean_wait_go": float(w[g].mean()), "mean_wait_back": float(w[~g].mean()),
            "share_waited": float((w > 0).mean()), "q90": float(q_inv(w, 0.9)), "max_wait": int(w.max()),
            "day_mean_min": float(day_means.min()), "day_mean_q10": float(q_inv(day_means, 0.1)),
            "day_mean_q50": float(q_inv(day_means, 0.5)), "day_mean_q90": float(q_inv(day_means, 0.9)),
            "day_mean_max": float(day_means.max()),
            "done_go_per_h": float(r["done_go_in_day"].mean() / 8)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 10〜40往復を2往復ずつ ----
    runs = {}
    by_trips = []
    for tr in range(10, 42, 2):
        runs[tr] = run(F, tr)
        by_trips.append(summarize(runs[tr], tr, f"{tr}往復"))
    bt = {x["trips_per_h"]: x for x in by_trips}
    print("trips", round(time.time() - t0, 1))

    # ---- 頭打ちの量（80往復で8時間のうちに奥に着いた行き÷8、30日の平均） ----
    cap = float(run(F, 80)["done_go_in_day"].mean() / 8)
    print("cap", round(time.time() - t0, 1))

    def guide(tr):
        rho = tr / cap
        return rho / (1 - rho)
    main_ = {"trips_a": 20, "trips_b": 40,
             "mean_wait_20": bt[20]["mean_wait"], "mean_wait_40": bt[40]["mean_wait"],
             "ratio_40_over_20": bt[40]["mean_wait"] / bt[20]["mean_wait"],
             "ratio_go": bt[40]["mean_wait_go"] / bt[20]["mean_wait_go"],
             "ratio_back": bt[40]["mean_wait_back"] / bt[20]["mean_wait_back"],
             "ratio_20_over_10": bt[20]["mean_wait"] / bt[10]["mean_wait"],
             "ratio_30_over_20": bt[30]["mean_wait"] / bt[20]["mean_wait"],
             "ratio_40_over_30": bt[40]["mean_wait"] / bt[30]["mean_wait"],
             "cap_per_h_at_80": cap,
             "guide_rho_20": 20 / cap, "guide_rho_40": 40 / cap,
             "guide_20": guide(20), "guide_40": guide(40), "guide_ratio_40_over_20": guide(40) / guide(20)}
    # 日ごとの比（同じ日の40往復÷20往復）
    w20 = runs[20]["wait"]; w40 = runs[40]["wait"]
    day_ratio = np.array([w40[runs[40]["day"] == d].mean() / w20[runs[20]["day"] == d].mean() for d in range(DAYS)])
    main_["day_ratio_min"] = float(day_ratio.min()); main_["day_ratio_q10"] = float(q_inv(day_ratio, 0.1))
    main_["day_ratio_q50"] = float(q_inv(day_ratio, 0.5)); main_["day_ratio_q90"] = float(q_inv(day_ratio, 0.9))
    main_["day_ratio_max"] = float(day_ratio.max())
    out["main"] = main_
    out["by_trips"] = by_trips

    # ---- 確かめ：通路の長さ・場の種 ----
    robust = [{"variant": "共通の場（120m・seed 2481）", "mean_wait_20": bt[20]["mean_wait"], "mean_wait_40": bt[40]["mean_wait"],
               "ratio_40_over_20": main_["ratio_40_over_20"], "done_go_per_h_40": bt[40]["done_go_per_h"]}]
    for L in (60, 200):
        a = run(F, 20, length=L); b = run(F, 40, length=L)
        robust.append({"variant": f"通路{L}m", "mean_wait_20": float(a["wait"].mean()), "mean_wait_40": float(b["wait"].mean()),
                       "ratio_40_over_20": float(b["wait"].mean() / a["wait"].mean()),
                       "done_go_per_h_40": float(b["done_go_in_day"].mean() / 8)})
    for k in range(1, 6):
        seed = NO * 100 + k
        Fk = make_field(seed=seed)
        a = run(Fk, 20); b = run(Fk, 40)
        robust.append({"variant": f"場の種{seed}", "mean_wait_20": float(a["wait"].mean()), "mean_wait_40": float(b["wait"].mean()),
                       "ratio_40_over_20": float(b["wait"].mean() / a["wait"].mean()),
                       "done_go_per_h_40": float(b["done_go_in_day"].mean() / 8)})
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_trips.csv", by_trips)
    wcsv(RES / "robust.csv", robust)
    daily_rows = [{"day": d + 1, "mean_wait_20": float(w20[runs[20]["day"] == d].mean()),
                   "mean_wait_40": float(w40[runs[40]["day"] == d].mean()), "ratio_40_over_20": float(day_ratio[d])}
                  for d in range(DAYS)]
    wcsv(DATA / "daily_20_40.csv", daily_rows)
    curve = [{"trips_per_h": x["trips_per_h"], "mean_wait": x["mean_wait"], "ratio_to_20": x["mean_wait"] / bt[20]["mean_wait"],
              "guide_ratio_to_20": guide(x["trips_per_h"]) / guide(20)} for x in by_trips]
    wcsv(DATA / "ratio_curve.csv", curve)

    # ---- 図1：20往復を1とした比と目安 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    tr = np.array([c["trips_per_h"] for c in curve])
    ax.plot(tr, [c["ratio_to_20"] for c in curve], "o-", color=BLUE, label="数えた待ち時間の平均（20往復を1とした比）")
    ax.plot(tr, [c["guide_ratio_to_20"] for c in curve], "s--", color=ORANGE, ms=4,
            label=f"目安：埋まり具合÷空いている割合（埋まり具合＝往復÷{cap:.1f}）")
    ax.plot(tr, tr / 20, ":", color=GRAY, label="来る量に比例（倍なら倍）")
    for t, dx, dy, ha in ((10, 0, 0.35, "center"), (20, 0.6, -0.15, "left"), (30, 0.6, -0.25, "left"), (40, -0.6, 0.0, "right")):
        c = [x for x in curve if x["trips_per_h"] == t][0]
        ax.text(t + dx, c["ratio_to_20"] + dy, f"{c['ratio_to_20']:.3f}", ha=ha, va="center", fontsize=9, color=BLUE)
    c40 = [x for x in curve if x["trips_per_h"] == 40][0]
    ax.text(40, c40["guide_ratio_to_20"] + 0.2, f"{c40['guide_ratio_to_20']:.3f}", ha="center", va="bottom", fontsize=9, color=ORANGE)
    ax.set_xlabel("1時間の往復の数（行き・帰りとも同じ台数）"); ax.set_ylabel("待ち時間の平均（20往復＝1）")
    ax.set_xticks(range(10, 42, 2)); ax.set_ylim(0, 9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("往復を倍にすると、待ちは倍ではなく7倍ほどになった")
    save(fig, f"a{NO}_ratio_curve.png", SRC + "。同じ乱数を来る量に合わせて伸び縮みさせた")

    # ---- 図2：日ごとの平均 ----
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axs[0]
    d = np.arange(1, DAYS + 1)
    ax.plot(d, [x["mean_wait_20"] for x in daily_rows], "o-", color=LIGHT, ms=4, label="20往復")
    ax.plot(d, [x["mean_wait_40"] for x in daily_rows], "o-", color=BLUE, ms=4, label="40往復")
    ax.set_xlabel("日"); ax.set_ylabel("その日の待ち時間の平均（秒）"); ax.set_ylim(0, 440)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("日ごとの平均", fontsize=11)
    ax = axs[1]
    ax.hist(day_ratio, bins=np.arange(0, np.ceil(day_ratio.max()) + 1, 1), color=BLUE, edgecolor="white")
    ax.axvline(main_["ratio_40_over_20"], color=INK, ls="--", lw=1)
    ax.text(main_["ratio_40_over_20"] + 0.3, ax.get_ylim()[1] * 0.9, f"30日まとめた比 {main_['ratio_40_over_20']:.3f}", fontsize=9)
    ax.set_xlabel("同じ日の 40往復÷20往復"); ax.set_ylabel("日数")
    ax.set_title("日ごとの比の分かれ方", fontsize=11)
    fig.suptitle("40往復の日は、日による振れも大きい", fontsize=13)
    save(fig, f"a{NO}_daily.png", SRC)

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    labs = [x["variant"] for x in robust]; vals = [x["ratio_40_over_20"] for x in robust]
    yy = np.arange(len(robust))[::-1]
    XMAX = 10
    ax.barh(yy, [min(v, XMAX) for v in vals], color=[BLUE] + [GRAY] * (len(robust) - 1))
    for y, v, x in zip(yy, vals, robust):
        if v < XMAX:
            ax.text(v + 0.1, y, f"{v:.3f}倍", va="center", ha="left", fontsize=8.5)
        else:   # 頭打ちを超える置き方は図の外
            ax.text(XMAX - 0.1, y, f"{v:.3f}倍（棒は図の右端で切った）", va="center", ha="right", fontsize=8.5, color="white")
    ax.axvline(2, color=ORANGE, ls=":", lw=1)
    ax.text(2.1, yy[-1] - 0.6, "2倍", color=ORANGE, fontsize=8.5)
    ax.set_xlim(0, XMAX)
    ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=9)
    ax.set_xlabel("待ち時間の平均の比（40往復÷20往復）")
    ax.set_title("どの置き方でも2倍を大きく超えた")
    save(fig, f"a{NO}_robust.png", SRC + "。場の種を変えた5通りは make_field(seed=248201〜248205)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
