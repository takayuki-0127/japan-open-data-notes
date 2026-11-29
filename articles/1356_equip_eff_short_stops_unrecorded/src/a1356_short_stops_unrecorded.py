"""1356 5分に満たない短い停止を記録しないと、稼働率・速さの率・設備の総合効率はどう動くのか？（架空のデータ）

作成者が置いた架空の工場の包装機。1日の計画の時間は480分、仕様の速さは1分あたり60個。
停止は2種類：短い停止（1日平均30回、1回の長さは中央値2分の右に長い乱数）と、長い停止（1日平均1.5回、中央値25分）。
動いているあいだの速さは仕様の95%（1日ごとに1%ほど上下）。作った品の2%が不良。これを250日、1日ずつ動かす。
本当の数え方：止まった時間をすべて停止に数える。
記録しない数え方：5分（基本）に満たない停止は記録に残らず、動いていた時間に入る。
3つの率：稼働率＝動いていた時間÷計画の時間、速さの率＝作った数÷（動いていた時間×仕様の速さ）、良品の率＝良品÷作った数。
設備の総合効率＝3つの掛け算＝良品÷（計画の時間×仕様の速さ）なので、記録のしかたでは変わらない（式どおり）。
損失を分に直した内訳：停止の損失＝停止の時間、速さの損失＝動いていた時間−作った数÷仕様の速さ、不良の損失＝不良÷仕様の速さ。
2台の比べ：台A（短い停止が多く、速さは仕様の98%）と台B（短い停止は少なく、長い停止がやや多く、速さは仕様の87%）。
確かめ：短い停止の回数（10・30・60回）×短い停止の長さの中央値（1・2・3分）×記録する下限（2・5・10分）の27通り（各250日）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1356
SRC = "架空の工場の包装機（作成者が置いた停止の回数・長さ・速さ・不良の割合からの乱数、seed 1356）"
P = 480.0      # 1日の計画の時間（分）
SPEC = 60.0    # 仕様の速さ（個/分）
DAYS = 250


def r(x, d=2):
    return round(float(x), d)


def sim(rng, days, n_short=30, med_short=2.0, n_long=1.5, med_long=25.0, speed=0.95, defect=0.02, sd_log=0.6):
    """1日ずつ動かし、停止の1回ずつの長さと、作った数・不良を返す"""
    out = []
    for _ in range(days):
        ks = rng.poisson(n_short)
        kl = rng.poisson(n_long)
        stops = np.concatenate([med_short * np.exp(sd_log * rng.standard_normal(ks)),
                                med_long * np.exp(sd_log * rng.standard_normal(kl))])
        if stops.sum() > P * 0.9:  # 念のため（基本の置き方ではまず起きない）
            stops = stops * (P * 0.9 / stops.sum())
        run = P - stops.sum()
        v = SPEC * speed * (1 + 0.01 * rng.standard_normal())
        made = int(np.floor(v * run))
        bad = int(rng.binomial(made, defect))
        out.append((stops, run, made, bad))
    return out


def measure(days, thr):
    rows = []
    for stops, run, made, bad in days:
        hidden = stops[stops < thr].sum() if thr > 0 else 0.0
        good = made - bad
        d = {}
        for tag, rr in (("true", run), ("shown", run + hidden)):
            d[f"avail_{tag}"] = rr / P
            d[f"perf_{tag}"] = made / (rr * SPEC)
            d[f"qual_{tag}"] = good / made
            d[f"eff_{tag}"] = d[f"avail_{tag}"] * d[f"perf_{tag}"] * d[f"qual_{tag}"]
            d[f"loss_stop_{tag}"] = P - rr
            d[f"loss_speed_{tag}"] = rr - made / SPEC
            d[f"loss_defect_{tag}"] = bad / SPEC
        d["hidden_min"] = hidden
        d["n_stops"] = len(stops)
        d["n_hidden"] = int((stops < thr).sum())
        rows.append(d)
    df = pd.DataFrame(rows)
    for tag in ("true", "shown"):
        L = df[[f"loss_stop_{tag}", f"loss_speed_{tag}", f"loss_defect_{tag}"]].values
        df[f"top_{tag}"] = np.array(["stop", "speed", "defect"])[L.argmax(1)]
    return df


def summary(df):
    s = {}
    for k in ("avail", "perf", "qual", "eff"):
        for tag in ("true", "shown"):
            s[f"{k}_{tag}_pct"] = r(100 * df[f"{k}_{tag}"].mean(), 2)
    for k in ("stop", "speed", "defect"):
        for tag in ("true", "shown"):
            s[f"loss_{k}_{tag}_min"] = r(df[f"loss_{k}_{tag}"].mean(), 2)
    s["hidden_min"] = r(df.hidden_min.mean(), 2)
    s["stops_per_day"] = r(df.n_stops.mean(), 2)
    s["hidden_stops_per_day"] = r(df.n_hidden.mean(), 2)
    s["hidden_share_of_stops_count_pct"] = r(100 * df.n_hidden.sum() / df.n_stops.sum(), 2)
    s["hidden_share_of_shown_speed_loss_pct"] = r(100 * df.hidden_min.sum() / df.loss_speed_shown.sum(), 2)
    s["avail_diff_pt"] = r(100 * (df.avail_shown - df.avail_true).mean(), 2)
    s["perf_diff_pt"] = r(100 * (df.perf_shown - df.perf_true).mean(), 2)
    s["eff_max_abs_diff_pt"] = float(f"{100 * (df.eff_shown - df.eff_true).abs().max():.1e}")
    s["days_top_stop_true_pct"] = r(100 * (df.top_true == "stop").mean(), 1)
    s["days_top_speed_shown_pct"] = r(100 * (df.top_shown == "speed").mean(), 1)
    s["days_top_changed_pct"] = r(100 * (df.top_true != df.top_shown).mean(), 1)
    return s


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "planned_min": P, "spec_per_min": SPEC, "days": DAYS,
           "params": {"short_per_day": 30, "short_median_min": 2.0, "long_per_day": 1.5, "long_median_min": 25.0,
                      "speed_vs_spec": 0.95, "speed_day_sd": 0.01, "defect": 0.02, "length_log_sd": 0.6, "threshold_min": 5.0,
                      "machine_A": {"short_per_day": 30, "long_per_day": 1.5, "speed_vs_spec": 0.98},
                      "machine_B": {"short_per_day": 3, "long_per_day": 2.2, "speed_vs_spec": 0.87}}}

    # 基本
    base_days = sim(rng, DAYS)
    df = measure(base_days, 5.0)
    res["base"] = summary(df)
    df_out = df[["avail_true", "avail_shown", "perf_true", "perf_shown", "qual_true", "eff_true", "eff_shown",
                 "loss_stop_true", "loss_speed_true", "loss_stop_shown", "loss_speed_shown", "loss_defect_true",
                 "hidden_min", "n_stops", "n_hidden", "top_true", "top_shown"]].copy()
    df_out.insert(0, "day", np.arange(1, DAYS + 1))
    df_out.round(5).to_csv(RES / "base_days.csv", index=False)
    # data：1日ずつの停止の記録
    recs = []
    for i, (stops, run, made, bad) in enumerate(base_days, 1):
        for j, x in enumerate(stops, 1):
            recs.append({"day": i, "stop_no": j, "minutes": round(float(x), 3), "recorded_if_5min_rule": int(x >= 5.0)})
    pd.DataFrame(recs).to_csv(DATA / "stops_base.csv", index=False)
    pd.DataFrame([{"day": i, "run_min_true": round(float(run), 3), "made": made, "defects": bad}
                  for i, (stops, run, made, bad) in enumerate(base_days, 1)]).to_csv(DATA / "days_base.csv", index=False)

    # 記録する下限を変える（基本の250日のまま）
    thr_rows = []
    for thr in (0, 1, 2, 3, 5, 10, 15):
        s = summary(measure(base_days, float(thr)))
        thr_rows.append({"threshold_min": thr, **{k: s[k] for k in ("avail_shown_pct", "perf_shown_pct", "eff_shown_pct",
                         "loss_stop_shown_min", "loss_speed_shown_min", "hidden_min", "hidden_share_of_shown_speed_loss_pct",
                         "days_top_speed_shown_pct")}})
    pd.DataFrame(thr_rows).to_csv(RES / "by_threshold.csv", index=False)
    res["by_threshold"] = thr_rows

    # 2台の比べ
    a_days = sim(rng, DAYS, n_short=30, med_short=2.0, n_long=1.5, med_long=25.0, speed=0.98)
    b_days = sim(rng, DAYS, n_short=3, med_short=2.0, n_long=2.2, med_long=25.0, speed=0.87)
    da, db = measure(a_days, 5.0), measure(b_days, 5.0)
    two = {"A": summary(da), "B": summary(db)}
    two["days_A_perf_lower_true_pct"] = r(100 * (da.perf_true.values < db.perf_true.values).mean(), 1)
    two["days_A_perf_lower_shown_pct"] = r(100 * (da.perf_shown.values < db.perf_shown.values).mean(), 1)
    two["days_A_avail_higher_shown_pct"] = r(100 * (da.avail_shown.values > db.avail_shown.values).mean(), 1)
    two["days_A_avail_higher_true_pct"] = r(100 * (da.avail_true.values > db.avail_true.values).mean(), 1)
    res["two_machines"] = two
    pd.DataFrame([{"machine": m, **{k: two[m][k] for k in ("avail_true_pct", "avail_shown_pct", "perf_true_pct", "perf_shown_pct",
                   "qual_true_pct", "eff_true_pct", "loss_stop_true_min", "loss_speed_true_min", "loss_stop_shown_min",
                   "loss_speed_shown_min", "hidden_min")}} for m in ("A", "B")]).to_csv(RES / "two_machines.csv", index=False)

    # 確かめ：27通り
    grid = []
    for ns in (10, 30, 60):
        for med in (1.0, 2.0, 3.0):
            days = sim(rng, DAYS, n_short=ns, med_short=med)
            for thr in (2.0, 5.0, 10.0):
                s = summary(measure(days, thr))
                grid.append({"short_per_day": ns, "short_median_min": med, "threshold_min": thr,
                             **{k: s[k] for k in ("avail_true_pct", "avail_shown_pct", "perf_true_pct", "perf_shown_pct",
                                                  "eff_true_pct", "eff_shown_pct", "avail_diff_pt", "perf_diff_pt",
                                                  "loss_stop_true_min", "loss_speed_true_min", "loss_stop_shown_min",
                                                  "loss_speed_shown_min", "hidden_share_of_shown_speed_loss_pct",
                                                  "days_top_stop_true_pct", "days_top_speed_shown_pct", "eff_max_abs_diff_pt")}})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    g["top_true_mean"] = np.where(g.loss_stop_true_min >= g.loss_speed_true_min, "stop", "speed")
    g["top_shown_mean"] = np.where(g.loss_stop_shown_min >= g.loss_speed_shown_min, "stop", "speed")
    res["grid_summary"] = {
        "n": len(g),
        "avail_diff_pt_min": r(g.avail_diff_pt.min()), "avail_diff_pt_max": r(g.avail_diff_pt.max()),
        "perf_diff_pt_min": r(g.perf_diff_pt.min()), "perf_diff_pt_max": r(g.perf_diff_pt.max()),
        "eff_max_abs_diff_pt": float(g.eff_max_abs_diff_pt.max()),
        "hidden_share_min_pct": r(g.hidden_share_of_shown_speed_loss_pct.min()),
        "hidden_share_max_pct": r(g.hidden_share_of_shown_speed_loss_pct.max()),
        "n_top_stop_true": int((g.top_true_mean == "stop").sum()),
        "n_top_flip_to_speed": int(((g.top_true_mean == "stop") & (g.top_shown_mean == "speed")).sum()),
        "n_top_flip_by_threshold": {str(t): int(((g.top_true_mean == "stop") & (g.top_shown_mean == "speed") &
                                                 (g.threshold_min == t)).sum()) for t in (2.0, 5.0, 10.0)},
    }
    res["run_sec"] = r(time.time() - t0, 1)
    (RES / "a1356_main.json").write_text(json.dumps({k: v for k, v in res.items() if k != "run_sec"}, ensure_ascii=False, indent=1))

    # 図1：損失の内訳（分/日）
    b = res["base"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labs = ["停止", "速さ", "不良"]
    tv = [b["loss_stop_true_min"], b["loss_speed_true_min"], b["loss_defect_true_min"]]
    sv = [b["loss_stop_shown_min"], b["loss_speed_shown_min"], b["loss_defect_shown_min"]]
    x = np.arange(3)
    ax.bar(x - 0.2, tv, 0.4, color=BLUE, label="すべての停止を記録")
    ax.bar(x + 0.2, sv, 0.4, color=ORANGE, label="5分未満の停止を記録しない")
    for i in range(3):
        ax.text(x[i] - 0.2, tv[i] + 1.5, f"{tv[i]}", ha="center", fontsize=9)
        ax.text(x[i] + 0.2, sv[i] + 1.5, f"{sv[i]}", ha="center", fontsize=9)
    ax.set_xticks(x, labs)
    ax.set_ylim(0, max(tv + sv) * 1.2)
    ax.set_ylabel("1日あたりの損失（分、250日の平均）")
    ax.set_title("短い停止を記録しないと、停止の損失が速さの損失へ移る")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.99, 0.74, f"設備の総合効率はどちらも {b['eff_true_pct']}%", transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=INK)
    save(fig, "a1356_losses.png", SRC)

    # 図2：2台の速さの率
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    A, B = two["A"], two["B"]
    vals = [[A["perf_true_pct"], B["perf_true_pct"]], [A["perf_shown_pct"], B["perf_shown_pct"]]]
    x = np.arange(2)
    ax.bar(x - 0.2, vals[0], 0.4, color=BLUE, label="すべての停止を記録")
    ax.bar(x + 0.2, vals[1], 0.4, color=ORANGE, label="5分未満の停止を記録しない")
    for i in range(2):
        ax.text(x[i] - 0.2, vals[0][i] + 1.5, f"{vals[0][i]}%", ha="center", fontsize=9)
        ax.text(x[i] + 0.2, vals[1][i] + 1.5, f"{vals[1][i]}%", ha="center", fontsize=9)
    ax.set_xticks(x, ["台A（短い停止が多い）", "台B（動きが遅い）"])
    ax.set_ylim(0, 130)
    ax.set_ylabel("速さの率（%、250日の平均）")
    ax.set_title("記録しないと、台Aの速さの率が台Bより低く見えた")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9.5)
    save(fig, "a1356_two_machines.png", SRC)

    # 図3：27通り、速さの損失のうち記録されなかった停止の割合
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cols = {2.0: LIGHT, 5.0: BLUE, 10.0: ORANGE}
    for thr in (2.0, 5.0, 10.0):
        sub = g[g.threshold_min == thr]
        xs = np.arange(len(sub)) + {2.0: -0.2, 5.0: 0.0, 10.0: 0.2}[thr]
        ax.bar(xs, sub.hidden_share_of_shown_speed_loss_pct, 0.2, color=cols[thr], label=f"{thr:.0f}分未満を記録しない")
    sub = g[g.threshold_min == 2.0]
    ax.set_xticks(np.arange(len(sub)), [f"{int(a)}回\n{b:.0f}分" for a, b in zip(sub.short_per_day, sub.short_median_min)], fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("短い停止の1日の回数（上）と1回の長さの中央値（下）")
    ax.set_ylabel("見かけの速さの損失のうち\n記録されなかった停止の割合（%）")
    ax.set_title("見かけの速さの損失の中身（27通り）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1356_grid.png", SRC, y=-0.06)
    print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
