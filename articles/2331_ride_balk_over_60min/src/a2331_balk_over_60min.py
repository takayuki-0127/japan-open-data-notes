"""2331 待ちが60分を超えると並ばずに帰る人がいると、ふつうの列の待ちの平均は何分短く見え、乗れなかった人は1日に何人なのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日、基準の乗せ方）。
帰る決まり：ふつうの列の組は、着いたとき、ふつうの列に並んでいる人数が216人（60分×3.6人/分）を超えていたら並ばずに帰る（balk_people=216）。
比べは帰る人なし（基準）。乗った人の待ちの平均、帰った人の1日の平均、1日の最長の待ちを数える。
確かめ：基準の数を144・180・252・288人（40・50・70・80分×3.6）に変える、帰った人の着いた時間帯、くり返しの場 seed=[2331, k]（k＝1〜10）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, line_stats, seat_stats, field_check, round_half_up, FIELD_EXPECTED, HOURS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2331）。企画128の共通の場（乱数 seed 2325）"


def summary(res):
    ls = line_stats(res, 0); ss = seat_stats(res)
    came = float(np.mean([int(g["size"].sum()) for g, c in res]))
    days_balk = int(sum(1 for g, c in res if g["balk"].any()))
    bg = float(np.mean([int(g["balk"].sum()) for g, c in res]))
    return {"mean_wait_min": ls["mean"], "daymax_mean_min": ls["max_mean"], "daymax_max_min": ls["max_max"],
            "rode_per_day": ls["people"], "balk_people_per_day": ls["balk"], "balk_groups_per_day": bg,
            "came_per_day": came, "balk_share": ls["balk"] / came, "days_with_balk": days_balk,
            "cars_per_day": ss["cars"], "waste_per_car": ss["waste_per_car"]}


def by_hour(res):
    """着いた時間帯ごとの、帰った人と来た人（1日平均）、乗った人の待ちの平均（分）"""
    b = np.zeros(HOURS); c = np.zeros(HOURS); w = np.zeros(HOURS); p = np.zeros(HOURS)
    for g, _ in res:
        h = np.minimum(g["t"] // 3600, HOURS - 1)
        for k in range(HOURS):
            m = h == k
            b[k] += g["size"][m & g["balk"]].sum(); c[k] += g["size"][m].sum()
            ok = m & (g["board"] >= 0)
            w[k] += g["wait_person_sum"][ok].sum(); p[k] += g["size"][ok].sum()
    n = len(res)
    return b / n, c / n, w / p / 60


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(seed=2325)

    r0 = run_field(F); s0 = summary(r0)
    r1 = run_field(F, balk_people=216); s1 = summary(r1)
    b0, c0, w0 = by_hour(r0); b1, c1, w1 = by_hour(r1)
    # 分けて見る：同じ組で、帰らなかった組の「帰る人なしの場合の待ち」と、帰った組の「帰る人なしの場合の待ち」
    ws = ps = wb = pb = 0
    for (g0, _), (g1, _) in zip(r0, r1):
        stay = (g1["line"] == 0) & (~g1["balk"]); bk = g1["balk"]
        ws += int(g0["wait_person_sum"][stay].sum()); ps += int(g0["size"][stay].sum())
        wb += int(g0["wait_person_sum"][bk].sum()); pb += int(g0["size"][bk].sum())
    stay_nb = ws / ps / 60; balk_nb = wb / pb / 60
    out["main"] = {"no_balk": s0, "balk216": s1,
                   "diff_mean_wait_min": s0["mean_wait_min"] - s1["mean_wait_min"],
                   "diff_daymax_mean_min": s0["daymax_mean_min"] - s1["daymax_mean_min"],
                   "rode_plus_balk_equals_came": bool(abs(s1["rode_per_day"] + s1["balk_people_per_day"] - s1["came_per_day"]) < 1e-9),
                   "rode_diff_per_day": s0["rode_per_day"] - s1["rode_per_day"],
                   "stayers_wait_if_no_balk_min": stay_nb, "balkers_wait_if_no_balk_min": balk_nb,
                   "part_balkers_removed_min": s0["mean_wait_min"] - stay_nb,
                   "part_stayers_shorter_min": stay_nb - s1["mean_wait_min"]}
    hrs = [{"hour": f"{9 + k}時台", "came_per_day": float(c1[k]), "balk_per_day": float(b1[k]),
            "balk_share": float(b1[k] / c1[k]), "mean_wait_no_balk_min": float(w0[k]), "mean_wait_balk216_min": float(w1[k])}
           for k in range(HOURS)]
    out["by_hour"] = hrs

    th = []
    for minutes in (40, 50, 60, 70, 80):
        people = int(round(minutes * 3.6))
        s = s1 if people == 216 else summary(run_field(F, balk_people=people))
        th.append({"minutes": minutes, "balk_people": people, "mean_wait_min": s["mean_wait_min"],
                   "diff_mean_wait_min": s0["mean_wait_min"] - s["mean_wait_min"], "daymax_mean_min": s["daymax_mean_min"],
                   "daymax_max_min": s["daymax_max_min"], "balk_people_per_day": s["balk_people_per_day"],
                   "balk_share": s["balk_share"], "days_with_balk": s["days_with_balk"]})
    out["thresholds"] = th

    rep = []
    for k in range(1, 11):
        F2 = make_field(seed=[2331, k])
        a = summary(run_field(F2)); b = summary(run_field(F2, balk_people=216))
        rep.append({"k": k, "no_balk_mean_wait_min": a["mean_wait_min"], "balk_mean_wait_min": b["mean_wait_min"],
                    "diff_mean_wait_min": a["mean_wait_min"] - b["mean_wait_min"], "balk_people_per_day": b["balk_people_per_day"],
                    "no_balk_daymax_mean_min": a["daymax_mean_min"], "balk_daymax_mean_min": b["daymax_mean_min"],
                    "days_with_balk": b["days_with_balk"]})
    out["repeat"] = rep
    out["repeat_range"] = {"diff_mean_wait_min": [min(x["diff_mean_wait_min"] for x in rep), max(x["diff_mean_wait_min"] for x in rep)],
                           "balk_people_per_day": [min(x["balk_people_per_day"] for x in rep), max(x["balk_people_per_day"] for x in rep)]}
    out["estimate_kbrief"] = {"mean_wait_min": 26.056, "diff_from_rounded_values": 3.001, "balk_people_per_day": 25.933, "daymax_mean_min": 54.607,
                              "balk180_mean_wait_min": 23.421, "balk180_people_per_day": 48.083}
    t180 = th[1]
    out["estimate_match"] = bool(round_half_up(s1["mean_wait_min"], 3) == 26.056
                                 and round_half_up(s1["balk_people_per_day"], 3) == 25.933 and round_half_up(s1["daymax_mean_min"], 3) == 54.607
                                 and round_half_up(t180["mean_wait_min"], 3) == 23.421 and round_half_up(t180["balk_people_per_day"], 3) == 48.083)

    with open(RES / "a2331_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "thresholds.csv", th)
    wcsv(RES / "repeat.csv", rep)
    wcsv(RES / "by_hour.csv", hrs)
    days = []
    for d, ((g0, _), (g1, _)) in enumerate(zip(r0, r1)):
        ok0 = (g0["board"] >= 0) & (g0["line"] == 0); ok1 = (g1["board"] >= 0) & (g1["line"] == 0)
        days.append({"day": d + 1, "came": int(g0["size"].sum()), "balk_people": int(g1["size"][g1["balk"]].sum()),
                     "daymax_no_balk_min": float((g0["board"] - g0["t"])[ok0].max() / 60),
                     "daymax_balk216_min": float((g1["board"] - g1["t"])[ok1].max() / 60)})
    wcsv(DATA / "days_balk.csv", days)

    # ---- 図1：待ちの平均と最長の待ち ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    lab = ["待ちの平均", "1日の最長の待ち\n（60日平均）"]
    x = np.arange(2); w = 0.36
    v0 = [s0["mean_wait_min"], s0["daymax_mean_min"]]; v1 = [s1["mean_wait_min"], s1["daymax_mean_min"]]
    ax.bar(x - w / 2, v0, width=w, color=GRAY, label="帰る人なし（全員が並ぶ）")
    ax.bar(x + w / 2, v1, width=w, color=BLUE, label="216人を超えていたら帰る（乗った人だけ）")
    for xx, a, b in zip(x, v0, v1):
        ax.text(xx - w / 2, a + 1, f"{a:.3f}分", ha="center", fontsize=9.5)
        ax.text(xx + w / 2, b + 1, f"{b:.3f}分", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylim(0, max(v0) * 1.2); ax.set_ylabel("ふつうの列の待ち（分）")
    ax.set_title(f"帰る人がいると、乗った人の待ちの平均は{out['main']['diff_mean_wait_min']:.3f}分短く見える")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2331_wait_with_balk.png", SRC)

    # ---- 図2：帰った人の時間帯 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.bar(range(HOURS), b1, color=ORANGE, width=0.6)
    for k in range(HOURS):
        if b1[k] > 0:
            ax.text(k, b1[k] + 0.2, f"{b1[k]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(HOURS)); ax.set_xticklabels([f"{9 + k}時" for k in range(HOURS)])
    ax.set_xlabel("着いた時間帯"); ax.set_ylabel("並ばずに帰った人（1日平均）")
    ax.set_ylim(0, max(b1) * 1.2)
    ax.set_title(f"帰った人は1日{s1['balk_people_per_day']:.3f}人。山の時間帯のあとに集まる")
    save(fig, "a2331_balk_by_hour.png", SRC)

    # ---- 図3：帰る基準の人数を変える ----
    fig, ax1 = plt.subplots(figsize=(8.6, 4.4))
    xs = np.arange(len(th) + 1)
    lab = [f"{t['minutes']}分\n（{t['balk_people']}人）" for t in th] + ["帰る人\nなし"]
    mw = [t["mean_wait_min"] for t in th] + [s0["mean_wait_min"]]
    bp = [t["balk_people_per_day"] for t in th] + [0.0]
    ax1.bar(xs, bp, color=ORANGE, width=0.55, alpha=0.85, label="帰った人（1日平均、左の軸）")
    for xx, v in zip(xs, bp):
        ax1.text(xx, v + 1, f"{v:.1f}人", ha="center", fontsize=8.5, color=ORANGE)
    ax1.set_ylabel("帰った人（1日平均）"); ax1.set_ylim(0, max(bp) * 1.35)
    ax2 = ax1.twinx()
    ax2.plot(xs, mw, color=BLUE, marker="o", lw=2, label="乗った人の待ちの平均（右の軸）")
    for xx, v in zip(xs, mw):
        ax2.text(xx, v + 0.9, f"{v:.2f}分", ha="center", fontsize=8.5, color=BLUE,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax2.set_ylim(0, max(mw) * 1.3); ax2.set_ylabel("乗った人の待ちの平均（分）")
    ax2.spines["right"].set_visible(True)
    ax1.set_xticks(xs); ax1.set_xticklabels(lab, fontsize=9)
    ax1.set_xlabel("帰る基準（並んでいる人数＝分×3.6人）")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8.5, frameon=False, loc="upper left")
    ax1.set_title("帰る基準が低いほど、待ちは短く見え、帰る人は増える")
    save(fig, "a2331_thresholds.png", SRC, y=-0.04)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
