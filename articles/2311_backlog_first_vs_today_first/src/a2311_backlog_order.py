"""2311 前の日の残りを朝から片づけると、その日の締めまでの注文の当日の割合は何ポイント下がるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）。既定（rule="arrival"：前の日までの残りを先に、来た順）と
rule="today_first"（その日に来た締めまでの注文を先に、前の日までの残りはあと）を同じ場で流して比べる。
下がり＝today_first−既定 の当日の割合（締めまで）（既定のほうが何ポイント低いか）。その代わりに起きることとして、来た日の2日以上あとに出た注文の件数と、
来てから出るまでの日数（出た日−来た日）の平均を並べる。
確かめ：人数19人・21人／締め13:00・15:00／場の種10個（np.random.default_rng(2311).integers(10_000, 100_000, size=10)）。
この場面は場面の乱数を使わない（記事の番号2311は場の種を引くのにだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, daily, summary, staff_minutes, field_check, FIELD_EXPECTED, round_half_up,
                    WARM_DAYS, FIELD_DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2311
SRC = f"作成者が置いた架空のデータ（記事{NO}）"


def measure(od, res):
    s = summary(od, res)
    cnt = (od["day"] >= WARM_DAYS) & (od["day"] < FIELD_DAYS)
    lag = res["ship_day"][cnt] - od["day"][cnt]
    pre = res["pre"][cnt]
    return {"rate_pre_pct": 100 * float(s["rate_pre"]), "rate_all_pct": 100 * float(s["rate_all"]),
            "n_all": int(cnt.sum()), "not_shipped": int((res["ship_day"][cnt] < 0).sum()),
            "lag0": int((lag == 0).sum()), "lag1": int((lag == 1).sum()), "lag2plus": int((lag >= 2).sum()),
            "lag_max": int(lag.max()), "lag_mean_days": float(lag.mean()),
            "lag2plus_pre": int(((lag >= 2) & pre).sum()), "lag2plus_post": int(((lag >= 2) & ~pre).sum()),
            "lag1_pre": int(((lag == 1) & pre).sum()), "lag1_post": int(((lag == 1) & ~pre).sum()),
            "days_left": s["days_left"], "left_total": s["left_total"]}


def compare(od, **kw):
    a = measure(od, simulate(od, rule="arrival", **kw))
    b = measure(od, simulate(od, rule="today_first", **kw))
    return {"arrival": a, "today_first": b, "drop_rate_pre_pt": b["rate_pre_pct"] - a["rate_pre_pct"],
            "drop_rate_all_pt": b["rate_all_pct"] - a["rate_all_pct"],
            "lag2plus_increase": b["lag2plus"] - a["lag2plus"],
            "lag_mean_diff_days": b["lag_mean_days"] - a["lag_mean_days"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fld = draw_field(); od = make_orders(fld)
    r0 = simulate(od, rule="arrival"); r1 = simulate(od, rule="today_first")
    a, b = measure(od, r0), measure(od, r1)
    d0, d1 = daily(od, r0), daily(od, r1)
    cnt = (od["day"] >= WARM_DAYS) & (od["day"] < FIELD_DAYS)
    lag1 = (r1["ship_day"] - od["day"])
    late_by_day = np.bincount(od["day"][cnt & (lag1 >= 2)] - WARM_DAYS, minlength=90)
    m = {"arrival": a, "today_first": b, "drop_rate_pre_pt": b["rate_pre_pct"] - a["rate_pre_pct"],
         "drop_rate_all_pt": b["rate_all_pct"] - a["rate_all_pct"],
         "lag2plus_increase": b["lag2plus"] - a["lag2plus"], "lag_mean_diff_days": b["lag_mean_days"] - a["lag_mean_days"],
         "days_with_lag2plus_today_first": int((late_by_day > 0).sum()),
         "max_lag2plus_one_day": int(late_by_day.max()),
         "days_rate_pre_lower_arrival": int((d0["rate_pre"] < d1["rate_pre"]).sum()),
         "total_shipped_same": {"arrival": int(d0["n_same"].sum()), "today_first": int(d1["n_same"].sum())}}
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：人数19人・21人、締め13:00・15:00 ----
    rob = []
    for name, kw in [("共通の場（20人・締め14:00）", None), ("人数19人", {"cap_day": staff_minutes(people=19)}),
                     ("人数21人", {"cap_day": staff_minutes(people=21)}), ("締め13:00", {"cutoff": 780}),
                     ("締め15:00", {"cutoff": 900})]:
        c = m if kw is None else compare(od, **kw)
        rob.append({"variant": name, "rate_pre_arrival": c["arrival"]["rate_pre_pct"],
                    "rate_pre_today_first": c["today_first"]["rate_pre_pct"], "drop_rate_pre_pt": c["drop_rate_pre_pt"],
                    "lag2plus_arrival": c["arrival"]["lag2plus"], "lag2plus_today_first": c["today_first"]["lag2plus"],
                    "lag_max_today_first": c["today_first"]["lag_max"],
                    "lag_mean_arrival": c["arrival"]["lag_mean_days"], "lag_mean_today_first": c["today_first"]["lag_mean_days"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 確かめ：場の種10個 ----
    seeds = [int(x) for x in np.random.default_rng(NO).integers(10_000, 100_000, size=10)]
    sd = []
    for s in seeds:
        c = compare(make_orders(draw_field(s)))
        sd.append({"seed": s, "rate_pre_arrival": c["arrival"]["rate_pre_pct"],
                   "rate_pre_today_first": c["today_first"]["rate_pre_pct"], "drop_rate_pre_pt": c["drop_rate_pre_pt"],
                   "lag2plus_arrival": c["arrival"]["lag2plus"], "lag2plus_today_first": c["today_first"]["lag2plus"],
                   "lag_mean_arrival": c["arrival"]["lag_mean_days"], "lag_mean_today_first": c["today_first"]["lag_mean_days"]})
        print("seed", s, round(time.time() - t0, 1))
    out["seeds"] = {"rows": sd, "drop_rate_pre_pt_min": min(x["drop_rate_pre_pt"] for x in sd),
                    "drop_rate_pre_pt_max": max(x["drop_rate_pre_pt"] for x in sd),
                    "lag2plus_today_first_min": min(x["lag2plus_today_first"] for x in sd),
                    "lag2plus_today_first_max": max(x["lag2plus_today_first"] for x in sd),
                    "lag2plus_arrival_max": max(x["lag2plus_arrival"] for x in sd),
                    "rate_pre_today_first_min": min(x["rate_pre_today_first"] for x in sd),
                    "lag_mean_absdiff_max": max(abs(x["lag_mean_today_first"] - x["lag_mean_arrival"]) for x in sd)}

    # ---- 書き出し ----
    with open(RES / "a2311_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "seeds.csv", sd)
    wcsv(DATA / "daily.csv", [{"day": i + 1, "n_all": int(d0["n_all"][i]), "n_pre": int(d0["n_pre"][i]),
                               "n_same_arrival": int(d0["n_same"][i]), "n_same_today_first": int(d1["n_same"][i]),
                               "rate_pre_arrival": float(d0["rate_pre"][i]), "rate_pre_today_first": float(d1["rate_pre"][i]),
                               "lag2plus_today_first": int(late_by_day[i])} for i in range(90)])

    # ---- 図1：当日の割合（締めまで） ----
    fig, ax = plt.subplots(figsize=(7, 4.3))
    v = [a["rate_pre_pct"], b["rate_pre_pct"]]
    ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 1.5, f"{round_half_up(vv, 3):.3f}%", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["前の日の残りが先\n（来た順、既定）", "その日の締めまでの\n注文が先"], fontsize=9.5)
    ax.set_ylim(0, 112); ax.set_ylabel("当日の割合（締めまで、%）")
    ax.set_title(f"片づける順で {round_half_up(m['drop_rate_pre_pt'], 3):.3f}ポイント違う")
    save(fig, "a2311_rate_pre.png", SRC + "。締め14:00・20人・17:00便、90日の合計どうしの比")

    # ---- 図2：来てから出るまでの日数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    labs = ["来た日に出た", "1日あと", "2日以上あと"]
    va = [a["lag0"], a["lag1"], a["lag2plus"]]; vb = [b["lag0"], b["lag1"], b["lag2plus"]]
    x = np.arange(3)
    ax.bar(x - 0.2, va, width=0.4, color=BLUE, label="前の日の残りが先（既定）")
    ax.bar(x + 0.2, vb, width=0.4, color=ORANGE, label="その日の締めまでの注文が先")
    for i in range(3):
        ax.text(i - 0.2, va[i] + 2500, f"{va[i]:,}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, vb[i] + 2500, f"{vb[i]:,}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylim(0, max(va + vb) * 1.15); ax.set_ylabel("注文の件数（90日）")
    ax.set_title("2日以上あとに出る注文が生まれる")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2311_lag_days.png", SRC + "。90日に来た注文全部")

    # ---- 図3：確かめ（置き方を変えた場合と場の種10個） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    names = [r["variant"].replace("共通の場（20人・締め14:00）", "共通の場") for r in rob]
    y = np.arange(len(rob))[::-1]
    axes[0].barh(y, [r["drop_rate_pre_pt"] for r in rob], color=BLUE, height=0.55)
    axes[1].barh(y, [r["lag2plus_today_first"] for r in rob], color=ORANGE, height=0.55)
    for yy, r in zip(y, rob):
        axes[0].text(r["drop_rate_pre_pt"] + 0.2, yy, f"{round_half_up(r['drop_rate_pre_pt'], 3):.3f}", va="center", fontsize=8.5)
        axes[1].text(r["lag2plus_today_first"] + 200, yy, f"{r['lag2plus_today_first']:,}", va="center", fontsize=8.5)
    for ax in axes:
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    axes[0].set_xlim(0, max(r["drop_rate_pre_pt"] for r in rob) * 1.3)
    axes[1].set_xlim(0, max(r["lag2plus_today_first"] for r in rob) * 1.3)
    axes[0].set_title("当日の割合（締めまで）の差（ポイント）", fontsize=11)
    axes[1].set_title("2日以上あとに出る注文（件、締めまでの注文が先）", fontsize=11)
    sdd = out["seeds"]
    fig.text(0.5, -0.01, f"場の種10個では、差 {round_half_up(sdd['drop_rate_pre_pt_min'], 3):.3f}〜"
             f"{round_half_up(sdd['drop_rate_pre_pt_max'], 3):.3f}ポイント、2日以上あと {sdd['lag2plus_today_first_min']:,}〜"
             f"{sdd['lag2plus_today_first_max']:,}件", ha="center", fontsize=9.5)
    save(fig, "a2311_robust.png", SRC, y=-0.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
