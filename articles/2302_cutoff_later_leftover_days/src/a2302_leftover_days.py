"""2302 締め時刻を遅らせると、締めまでの注文を17:00のトラックに積み残す日は、90日のうち何日になるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）で、締め12:00・13:00・14:00・15:00・16:00の5通りを同じ場で比べる。
積み残し＝締めまでに来たのにその日のトラックに間に合わなかった注文。積み残した日＝積み残しが1件以上の日。
50件以上・100件以上・300件以上の日数、積み残しの合計件数、締めまでの注文の1日平均も並べる。
作りどおりの見方：17:00便までに片づける仕事は「前の日の締めから今日の締めまでの24時間分の注文」で、
締めをずらしても量はほぼ同じ（その仕事量を人・分で数えて並べる）。
確かめ：場の種10個（rng(2302).integers(10_000, 100_000, size=10)）／人数19人・21人。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, summary, daily, staff_minutes, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, WARM_DAYS, FIELD_DAYS, MIN_DAY)

NO = 2302
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
CUTS = (720, 780, 840, 900, 960)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def window_work(od, cut):
    """数える日ごとの、前の日の締めから今日の締めまでに来た注文の仕事量（人・分）と、今日0:00〜締めに来た注文の仕事量"""
    a = od["arr_s"]; p = od["proc_s"]
    cs = np.concatenate([[0], np.cumsum(p)])
    w24, wpre = [], []
    for D in range(WARM_DAYS, FIELD_DAYS):
        lo = np.searchsorted(a, ((D - 1) * MIN_DAY + cut) * 60, side="left")
        mid = np.searchsorted(a, (D * MIN_DAY) * 60, side="left")
        hi = np.searchsorted(a, (D * MIN_DAY + cut) * 60, side="left")
        w24.append((cs[hi] - cs[lo]) / 60); wpre.append((cs[hi] - cs[mid]) / 60)
    return np.array(w24), np.array(wpre)


def one(od, cut, cap=None):
    r = simulate(od, cutoff=cut, cap_day=cap)
    dl = daily(od, r); s = summary(od, r)
    left = dl["left"]
    return r, dl, {"cutoff": f"{cut // 60}:00", "cutoff_min": cut, "days_left": int((left > 0).sum()),
                   "days_left_ge50": int((left >= 50).sum()), "days_left_ge100": int((left >= 100).sum()),
                   "days_left_ge300": int((left >= 300).sum()), "left_total": int(left.sum()),
                   "left_max": int(left.max()), "n_pre_mean": float(dl["n_pre"].mean()),
                   "rate_pre_pct": 100 * s["rate_pre"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fld = draw_field(); od = make_orders(fld)
    cap = staff_minutes()
    cap_pm = float(cap.sum() / 60)
    rows, lefts = [], {}
    for c in CUTS:
        r, dl, row = one(od, c)
        w24, wpre = window_work(od, c)
        row.update({"work24_mean_pm": float(w24.mean()), "work24_max_pm": float(w24.max()),
                    "days_work24_over_cap": int((w24 > cap_pm).sum()),
                    "work_pre_mean_pm": float(wpre.mean()), "cap_pm": cap_pm})
        rows.append(row); lefts[c] = dl["left"]
    sets = {c: set(np.nonzero(lefts[c] > 0)[0].tolist()) for c in CUTS}
    out["main"] = {"by_cutoff": rows,
                   "left_days_14_and_15_both": len(sets[840] & sets[900]),
                   "left_days_14_only": len(sets[840] - sets[900]), "left_days_15_only": len(sets[900] - sets[840]),
                   "left_days_any_cutoff": len(set().union(*sets.values())),
                   "left_days_all_cutoffs": len(set.intersection(*sets.values())),
                   "left_days_14_weekday": {w: sum(1 for d in sets[840] if d % 7 == i) for i, w in enumerate("月火水木金土日")},
                   "cap_person_min_per_day": cap_pm}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：人数19人・21人、場の種10個 ----
    rob = []
    for c, row in zip(CUTS, rows):
        rob.append({"variant": "既定の場（20人）", "seed": 2301, "people": 20, "cutoff": row["cutoff"],
                    "days_left": row["days_left"], "days_left_ge50": row["days_left_ge50"], "left_total": row["left_total"],
                    "rate_pre_pct": row["rate_pre_pct"]})
    for pp in (19, 21):
        cp = staff_minutes(people=pp)
        for c in CUTS:
            row = one(od, c, cp)[2]
            rob.append({"variant": f"人数{pp}人", "seed": 2301, "people": pp, "cutoff": row["cutoff"],
                        "days_left": row["days_left"], "days_left_ge50": row["days_left_ge50"],
                        "left_total": row["left_total"], "rate_pre_pct": row["rate_pre_pct"]})
        print("people", pp, round(time.time() - t0, 1))
    seeds = np.random.default_rng(NO).integers(10_000, 100_000, size=10)
    for sd in seeds:
        o2 = make_orders(draw_field(int(sd)))
        for c in CUTS:
            row = one(o2, c)[2]
            rob.append({"variant": "場の種", "seed": int(sd), "people": 20, "cutoff": row["cutoff"],
                        "days_left": row["days_left"], "days_left_ge50": row["days_left_ge50"],
                        "left_total": row["left_total"], "rate_pre_pct": row["rate_pre_pct"]})
        print("seed", sd, round(time.time() - t0, 1))
    out["robust"] = rob
    sr = [r for r in rob if r["variant"] == "場の種"]
    ch = []
    for sd in seeds:
        dd = {r["cutoff"]: r["days_left"] for r in sr if r["seed"] == int(sd)}
        ch.append({"seed": int(sd), **{f"days_left_{k.replace(':00', '')}": v for k, v in dd.items()},
                   "change_14_to_15": dd["15:00"] - dd["14:00"], "change_12_to_16": dd["16:00"] - dd["12:00"]})
    out["seed_change"] = ch
    out["seed_range"] = {"change_14_to_15": [min(x["change_14_to_15"] for x in ch), max(x["change_14_to_15"] for x in ch)],
                         "change_12_to_16": [min(x["change_12_to_16"] for x in ch), max(x["change_12_to_16"] for x in ch)],
                         "days_left_14": [min(x["days_left_14"] for x in ch), max(x["days_left_14"] for x in ch)]}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_cutoff.csv", rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "seed_change.csv", ch)
    drows = []
    for i in range(len(lefts[840])):
        drows.append({"day": i + 1, "weekday": "月火水木金土日"[i % 7],
                      **{f"left_{c // 60}": int(lefts[c][i]) for c in CUTS}})
    wcsv(DATA / "daily_left.csv", drows)

    # ---- 図1：積み残した日 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(CUTS)); w = 0.2
    keys = [("days_left", "1件以上", BLUE), ("days_left_ge50", "50件以上", LIGHT), ("days_left_ge100", "100件以上", GRAY),
            ("days_left_ge300", "300件以上", ORANGE)]
    for k, (key, lab, col) in enumerate(keys):
        v = [r[key] for r in rows]
        ax.bar(x + (k - 1.5) * w, v, width=w, color=col, label=f"積み残し{lab}の日")
        for xi, vv in zip(x, v):
            ax.text(xi + (k - 1.5) * w, vv + 0.4, str(vv), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([r["cutoff"] for r in rows])
    ax.set_xlabel("締め時刻"); ax.set_ylabel("日数（90日のうち）"); ax.set_ylim(0, 34)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
    ax.set_title("締めを遅らせても、積み残した日はほぼ増えない")
    save(fig, f"a{NO}_left_days.png", SRC + "。17:00に1便、20人")

    # ---- 図2：仕事の量 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    v = [r["n_pre_mean"] for r in rows]
    ax.bar(x, v, color=BLUE, width=0.55)
    for xi, vv in zip(x, v):
        ax.text(xi, vv + 30, f"{round_half_up(vv, 1):,.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([r["cutoff"] for r in rows]); ax.set_ylim(0, 1900)
    ax.set_xlabel("締め時刻"); ax.set_ylabel("件（1日平均）"); ax.set_title("締めまでに来た注文は増える")
    ax = axes[1]
    v24 = [r["work24_mean_pm"] for r in rows]; vp = [r["work_pre_mean_pm"] for r in rows]
    ax.bar(x - 0.18, v24, width=0.36, color=INK, label="前の日の締め〜今日の締め（24時間分）")
    ax.bar(x + 0.18, vp, width=0.36, color=LIGHT, label="今日0:00〜締め")
    ax.axhline(cap_pm, color=ORANGE, lw=1.5, ls="--")
    ax.text(4.45, cap_pm + 150, f"1日の手の量 {cap_pm:,.0f}人・分", ha="right", fontsize=8.5, color=ORANGE)
    for xi, vv in zip(x, v24):
        ax.text(xi - 0.18, vv + 150, f"{round_half_up(vv, 0):,.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([r["cutoff"] for r in rows]); ax.set_ylim(0, 13500)
    ax.set_xlabel("締め時刻"); ax.set_ylabel("仕事の量（人・分、1日平均）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("24時間分の仕事の量は、平均ではほぼ同じ")
    save(fig, f"a{NO}_work_window.png", SRC + "。仕事の量＝その時間に来た注文の1件の時間の合計")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for sd in seeds:
        vv = [r["days_left"] for r in sr if r["seed"] == int(sd)]
        ax.plot(x, vv, "-", color=GRAY, lw=1, alpha=0.8)
    ax.plot([], [], "-", color=GRAY, lw=1, label="場の種10個")
    for pp, col in ((19, ORANGE), (21, GREEN)):
        vv = [r["days_left"] for r in rob if r["variant"] == f"人数{pp}人"]
        ax.plot(x, vv, "s-", color=col, label=f"人数{pp}人")
    ax.plot(x, [r["days_left"] for r in rows], "o-", color=BLUE, lw=2.2, label="既定の場（20人）")
    ax.set_xticks(x); ax.set_xticklabels([r["cutoff"] for r in rows])
    ax.set_xlabel("締め時刻"); ax.set_ylabel("積み残した日（90日のうち）"); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title("人数で日数は大きく動くが、締め時刻ではあまり動かない")
    save(fig, f"a{NO}_checks.png", SRC, y=-0.13)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
