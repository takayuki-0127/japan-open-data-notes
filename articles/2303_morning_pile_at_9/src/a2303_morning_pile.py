"""2303 夜に来た注文が積み上がると、翌朝9時の残りは何件で、片づくのは何時なのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）を既定のまま使い、90日の9時の山（その日の9:00より前に来て9:00までに詰め終わっていない注文）と、
山が片づく時刻（山の最後の1件が詰め終わった時刻）を数え、曜日ごとに並べる。8:00の山（作業の始まりの残り）も並べる。
比べる式：9時の山の目安＝前日14:00〜24:00と当日0:00〜9:00に来た件数＋前日の積み残し−400件（20人×60分÷3分）。
片づく時刻の目安＝8:00＋山の仕事量÷手の量（山の仕事量＝9:00より前に来て8:00に残っていた注文の1件の時間の合計。昼は16人）。
確かめ：締め13:00・15:00／夜の山を20:00中心にした場（eve_mu=1200）／場の種10個（rng(2303).integers(10_000, 100_000, size=10)）。
場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, summary, daily, morning_pile, staff_minutes, field_check, FIELD_EXPECTED, hhmm,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, WARM_DAYS, FIELD_DAYS, MIN_DAY)

NO = 2303
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
WD = "月火水木金土日"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def formulas(od, res, cutoff=840, cap=None):
    """日ごとの9時の山の目安と、片づく時刻の目安"""
    if cap is None:
        cap = staff_minutes()
    a = od["arr_s"]; ccap = np.cumsum(cap[480:])
    # 前の日の積み残し（場の6日目から）
    dprev = daily(od, res, days=range(WARM_DAYS - 1, FIELD_DAYS - 1))["left"]
    f_pile, f_clear, n_in = [], [], []
    for i, D in enumerate(range(WARM_DAYS, FIELD_DAYS)):
        lo = np.searchsorted(a, ((D - 1) * MIN_DAY + cutoff) * 60, side="left")
        hi = np.searchsorted(a, (D * MIN_DAY + 540) * 60, side="left")
        cnt = hi - lo
        n_in.append(int(cnt))
        f_pile.append(cnt + int(dprev[i]) - 400)
        t8 = D * MIN_DAY + 480
        pend = (a < (D * MIN_DAY + 540) * 60) & ((res["done_min"] >= t8) | (res["done_min"] < 0))
        W = int(od["proc_s"][pend].sum())
        k = int(np.searchsorted(ccap, W, side="left"))
        f_clear.append(480 + k + 1 if k < len(ccap) else np.nan)
    return np.array(f_pile), np.array(f_clear, dtype=float), np.array(n_in), dprev


def stats(od, res):
    p9, c9 = morning_pile(od, res)
    p8, _ = morning_pile(od, res, at=480)
    return p9, c9, p8


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fld = draw_field(); od = make_orders(fld)
    res = simulate(od)
    p9, c9, p8 = stats(od, res)
    fp, fc, n_in, dprev = formulas(od, res)
    done89 = p8 + np.array([int(((od["arr_s"] >= (D * MIN_DAY + 480) * 60) & (od["arr_s"] < (D * MIN_DAY + 540) * 60)).sum())
                            for D in range(WARM_DAYS, FIELD_DAYS)]) - p9
    wd = np.arange(90) % 7
    byw = []
    for k in range(7):
        m = wd == k
        byw.append({"weekday": WD[k], "days": int(m.sum()), "pile9_mean": float(p9[m].mean()), "pile8_mean": float(p8[m].mean()),
                    "clear_mean_min": float(np.nanmean(c9[m])), "clear_mean_hhmm": hhmm(np.nanmean(c9[m])),
                    "pile9_min": int(p9[m].min()), "pile9_max": int(p9[m].max()),
                    "clear_min_hhmm": hhmm(np.nanmin(c9[m])), "clear_max_hhmm": hhmm(np.nanmax(c9[m])),
                    "formula_pile9_mean": float(fp[m].mean()), "formula_clear_mean_min": float(np.nanmean(fc[m]))})
    imax, imin = int(np.argmax(p9)), int(np.argmin(p9))
    out["main"] = {
        "pile9_mean": float(p9.mean()), "pile9_min": int(p9.min()), "pile9_max": int(p9.max()),
        "pile9_min_day": imin + 1, "pile9_min_weekday": WD[imin % 7], "pile9_max_day": imax + 1, "pile9_max_weekday": WD[imax % 7],
        "pile8_mean": float(p8.mean()), "done_8_to_9_mean": float(done89.mean()),
        "clear_mean_min": float(np.nanmean(c9)), "clear_mean_hhmm": hhmm(np.nanmean(c9)),
        "clear_earliest_hhmm": hhmm(np.nanmin(c9)), "clear_latest_hhmm": hhmm(np.nanmax(c9)),
        "clear_latest_day": int(np.nanargmax(c9)) + 1, "clear_latest_weekday": WD[int(np.nanargmax(c9)) % 7],
        "days_not_cleared": int(np.isnan(c9).sum()), "days_clear_after_14": int((c9 > 840).sum()),
        "formula_pile9_mean": float(fp.mean()), "formula_pile9_minus_sim_mean": float((fp - p9).mean()),
        "formula_pile9_abs_diff_max": int(np.abs(fp - p9).max()),
        "arrivals_prev14_to_9_mean": float(n_in.mean()), "prev_left_mean": float(dprev.mean()),
        "formula_clear_mean_min": float(np.nanmean(fc)), "formula_clear_minus_sim_mean_min": float(np.nanmean(fc - c9)),
        "formula_clear_abs_diff_max_min": float(np.nanmax(np.abs(fc - c9))),
        "by_weekday": byw,
    }
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = [{"variant": "既定の場", "seed": 2301, "cutoff": "14:00", "eve_mu": "21:00",
            "pile9_mean": float(p9.mean()), "pile8_mean": float(p8.mean()), "clear_mean_min": float(np.nanmean(c9)),
            "clear_mean_hhmm": hhmm(np.nanmean(c9)), "days_not_cleared": int(np.isnan(c9).sum()),
            "tue_pile9_mean": byw[1]["pile9_mean"], "sun_pile9_mean": byw[6]["pile9_mean"]}]

    def add(name, sd, cut, eve, o, r):
        a9, b9, a8 = stats(o, r)
        w = np.arange(90) % 7
        rob.append({"variant": name, "seed": sd, "cutoff": f"{cut // 60}:00", "eve_mu": eve,
                    "pile9_mean": float(a9.mean()), "pile8_mean": float(a8.mean()), "clear_mean_min": float(np.nanmean(b9)),
                    "clear_mean_hhmm": hhmm(np.nanmean(b9)), "days_not_cleared": int(np.isnan(b9).sum()),
                    "tue_pile9_mean": float(a9[w == 1].mean()), "sun_pile9_mean": float(a9[w == 6].mean())})
    for cut in (780, 900):
        add(f"締め{cut // 60}:00", 2301, cut, "21:00", od, simulate(od, cutoff=cut))
    o20 = make_orders(fld, eve_mu=1200.0)
    add("夜の山を20:00中心", 2301, 840, "20:00", o20, simulate(o20))
    print("variants", round(time.time() - t0, 1))
    seeds = np.random.default_rng(NO).integers(10_000, 100_000, size=10)
    for sd in seeds:
        o2 = make_orders(draw_field(int(sd)))
        add("場の種", int(sd), 840, "21:00", o2, simulate(o2))
        print("seed", sd, round(time.time() - t0, 1))
    out["robust"] = rob
    sr = [r for r in rob if r["variant"] == "場の種"]
    out["seed_range"] = {"pile9_mean": [min(r["pile9_mean"] for r in sr), max(r["pile9_mean"] for r in sr)],
                         "clear_mean_min": [min(r["clear_mean_min"] for r in sr), max(r["clear_mean_min"] for r in sr)],
                         "clear_mean_hhmm": [hhmm(min(r["clear_mean_min"] for r in sr)), hhmm(max(r["clear_mean_min"] for r in sr))],
                         "days_not_cleared": [min(r["days_not_cleared"] for r in sr), max(r["days_not_cleared"] for r in sr)]}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_weekday.csv", byw)
    wcsv(RES / "robust.csv", rob)
    rows = [{"day": i + 1, "weekday": WD[i % 7], "pile8": int(p8[i]), "pile9": int(p9[i]), "clear_min": float(c9[i]),
             "clear_hhmm": hhmm(c9[i]), "formula_pile9": int(fp[i]), "formula_clear_min": float(fc[i]),
             "arrivals_prev14_to_9": int(n_in[i]), "prev_left": int(dprev[i])} for i in range(90)]
    wcsv(DATA / "daily_pile.csv", rows)

    # ---- 図1：90日の9時の山 ----
    fig, ax = plt.subplots(figsize=(10, 4.3))
    x = np.arange(1, 91)
    ax.bar(x, p8, color=LIGHT, width=0.85, label="8:00の山（作業の始まり）")
    ax.bar(x, p9, color=BLUE, width=0.85, label="9時の山（8:00〜9:00に片づけたあと）")
    tue = x[wd == 1]
    ax.plot(tue, p9[wd == 1], "v", color=ORANGE, ms=5, label="火曜日")
    ax.axhline(p9.mean(), color=INK, lw=1, ls="--")
    ax.text(91, 3050, f"破線：9時の山の平均 {round_half_up(p9.mean(), 1):,.1f}件", ha="right", fontsize=8.5)
    ax.set_xlim(0, 91.5); ax.set_ylim(0, 3400)
    ax.set_xlabel("数える日（1日目＝月曜）"); ax.set_ylabel("件")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    ax.set_title("毎朝、前の日の締めのあとの注文が山になって残る")
    save(fig, f"a{NO}_pile_by_day.png", SRC + "。締め14:00、17:00に1便、20人")

    # ---- 図2：曜日ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    xx = np.arange(7)
    v = [b["pile9_mean"] for b in byw]
    ax.bar(xx, v, color=[ORANGE if k == 1 else BLUE for k in range(7)], width=0.6)
    for xi, vv in zip(xx, v):
        ax.text(xi, vv + 30, f"{round_half_up(vv, 1):,.1f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(list(WD)); ax.set_ylim(0, 2500)
    ax.set_ylabel("9時の山（件、曜日ごとの平均）"); ax.set_title("9時の山")
    ax = axes[1]
    v = [b["clear_mean_min"] / 60 for b in byw]
    ax.bar(xx, v, color=[ORANGE if k == 1 else BLUE for k in range(7)], width=0.6)
    for xi, b in zip(xx, byw):
        ax.text(xi, b["clear_mean_min"] / 60 + 0.12, b["clear_mean_hhmm"], ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(list(WD)); ax.set_ylim(8, 16)
    ax.set_yticks(range(8, 17)); ax.set_yticklabels([f"{h}:00" for h in range(8, 17)])
    ax.set_ylabel("山が片づく時刻（曜日ごとの平均）"); ax.set_title("片づく時刻（縦軸は8:00から）")
    save(fig, f"a{NO}_by_weekday.png", SRC + "。90日（各曜日13日または12日）")

    # ---- 図3：確かめ ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    labs = ["既定の場", "締め13:00", "締め15:00", "夜の山20:00"] + [f"種{r['seed']}" for r in sr]
    cols = [BLUE, GREEN, GREEN, ORANGE] + [GRAY] * len(sr)
    yy = np.arange(len(rob))[::-1]
    ax = axes[0]
    ax.barh(yy, [r["pile9_mean"] for r in rob], color=cols, height=0.65)
    for yi, r in zip(yy, rob):
        ax.text(r["pile9_mean"] + 20, yi, f"{round_half_up(r['pile9_mean'], 1):,.1f}", va="center", fontsize=8)
    ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=8.5); ax.set_xlim(0, 2300)
    ax.set_xlabel("9時の山の平均（件）")
    ax = axes[1]
    ax.barh(yy, [r["clear_mean_min"] / 60 - 8 for r in rob], left=8, color=cols, height=0.65)
    for yi, r in zip(yy, rob):
        ax.text(r["clear_mean_min"] / 60 + 0.08, yi, r["clear_mean_hhmm"], va="center", fontsize=8)
    ax.set_yticks(yy); ax.set_yticklabels([]); ax.set_xlim(8, 15)
    ax.set_xticks(range(8, 16)); ax.set_xticklabels([f"{h}:00" for h in range(8, 16)], fontsize=8.5)
    ax.set_xlabel("山が片づく時刻の平均（横軸は8:00から）")
    fig.suptitle("置き方を変えても、山は千数百件、片づくのは昼すぎ", y=1.0)
    save(fig, f"a{NO}_checks.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
