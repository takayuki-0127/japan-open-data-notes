"""2301 締め時刻を14:00から15:00に1時間遅らせると、当日に出せる注文の割合は何ポイント上がるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）で、締め14:00（既定）と15:00を同じ場で比べる。
主な量は当日の割合（全部）＝当日に出た件数の合計÷その日に来た件数の合計（分母が締めで変わらない）。
上がりを「14:00〜15:00に来て当日に出た分」と「14:00より前に来た注文の当日に出た数が変わった分」に分ける。
確かめ：締め12:00〜16:00を1時間ずつ／場の種10個（rng(2301).integers(10_000, 100_000, size=10)）／人数22人。
この場面は場面の乱数を使わない（場の種の確かめの生成器だけ記事番号2301で作る）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, summary, daily, morning_pile, staff_minutes, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, WARM_DAYS, FIELD_DAYS)

NO = 2301
SRC = f"作成者が置いた架空のデータ（記事{NO}）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def split_gain(od, r14, r15, lo=840, hi=900):
    """14:00→15:00 の当日の割合（全部）の上がりを、その1時間に来た注文の分と、14:00より前に来た注文の分に分ける"""
    cnt = od["day"] >= WARM_DAYS
    n_all = int(cnt.sum())
    t = od["tod_s"]
    hour = cnt & (t >= lo * 60) & (t < hi * 60)
    before = cnt & (t < lo * 60)
    s14_b = int((r14["same"] & before).sum()); s15_b = int((r15["same"] & before).sum())
    s15_h = int((r15["same"] & hour).sum()); s14_h = int((r14["same"] & hour).sum())
    return dict(n_all=n_all, n_hour=int(hour.sum()), n_before=int(before.sum()),
                hour_share_pct=100 * hour.sum() / n_all,
                hour_same_rate_pct=100 * s15_h / hour.sum(), hour_same_under14=s14_h,
                part_hour_pt=100 * (s15_h - s14_h) / n_all, part_before_pt=100 * (s15_b - s14_b) / n_all,
                before_same_14=s14_b, before_same_15=s15_b,
                before_rate_14_pct=100 * s14_b / before.sum(), before_rate_15_pct=100 * s15_b / before.sum())


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fld = draw_field(); od = make_orders(fld)
    r14 = simulate(od, cutoff=840); r15 = simulate(od, cutoff=900)
    s14 = summary(od, r14); s15 = summary(od, r15)
    sp = split_gain(od, r14, r15)
    gain_all = 100 * (s15["rate_all"] - s14["rate_all"])
    gain_pre = 100 * (s15["rate_pre"] - s14["rate_pre"])
    p14, c14 = morning_pile(od, r14); p15, c15 = morning_pile(od, r15)
    out["main"] = {
        "cut14": {"rate_all_pct": 100 * s14["rate_all"], "rate_pre_pct": 100 * s14["rate_pre"],
                  "pile9_mean": float(p14.mean()), "clear_mean_min": float(np.nanmean(c14)),
                  "days_left": s14["days_left"], "left_total": s14["left_total"]},
        "cut15": {"rate_all_pct": 100 * s15["rate_all"], "rate_pre_pct": 100 * s15["rate_pre"],
                  "pile9_mean": float(p15.mean()), "clear_mean_min": float(np.nanmean(c15)),
                  "days_left": s15["days_left"], "left_total": s15["left_total"]},
        "gain_rate_all_pt": gain_all, "gain_rate_pre_pt": gain_pre,
        "split": sp, "split_sum_pt": sp["part_hour_pt"] + sp["part_before_pt"],
        "formula_gain_pt_hour_share": sp["hour_share_pct"],
    }
    print("main", round(time.time() - t0, 1))

    # ---- 締め12:00〜16:00 ----
    by_cut = []
    for c in (720, 780, 840, 900, 960):
        r = r14 if c == 840 else (r15 if c == 900 else simulate(od, cutoff=c))
        s = summary(od, r)
        cnt = od["day"] >= WARM_DAYS
        by_cut.append({"cutoff": f"{c // 60}:00", "cutoff_min": c, "rate_all_pct": 100 * s["rate_all"],
                       "rate_pre_pct": 100 * s["rate_pre"], "pre_share_pct": float(100 * r["pre"][cnt].mean()),
                       "days_left": s["days_left"], "pile9_mean": s["pile9_mean"]})
    for i, b in enumerate(by_cut):
        b["gain_from_prev_hour_pt"] = float(b["rate_all_pct"] - by_cut[i - 1]["rate_all_pct"]) if i else float("nan")
        b["prev_hour_share_pct"] = float(b["pre_share_pct"] - by_cut[i - 1]["pre_share_pct"]) if i else float("nan")
        b["gain_minus_hour_share_pt"] = float(b["gain_from_prev_hour_pt"] - b["prev_hour_share_pct"]) if i else float("nan")
    out["by_cutoff"] = by_cut
    print("by_cut", round(time.time() - t0, 1))

    # ---- 確かめ：人数22人、場の種10個 ----
    rob = [{"variant": "既定の場（20人）", "seed": 2301, "people": 20, "rate_all_14_pct": by_cut[2]["rate_all_pct"],
            "rate_all_15_pct": by_cut[3]["rate_all_pct"], "gain_all_pt": gain_all, "gain_pre_pt": gain_pre,
            "part_hour_pt": sp["part_hour_pt"], "part_before_pt": sp["part_before_pt"], "hour_share_pct": sp["hour_share_pct"]}]
    cap22 = staff_minutes(people=22)
    a = simulate(od, cutoff=840, cap_day=cap22); b = simulate(od, cutoff=900, cap_day=cap22)
    sa, sb = summary(od, a), summary(od, b); spx = split_gain(od, a, b)
    rob.append({"variant": "人数22人", "seed": 2301, "people": 22, "rate_all_14_pct": 100 * sa["rate_all"],
                "rate_all_15_pct": 100 * sb["rate_all"], "gain_all_pt": 100 * (sb["rate_all"] - sa["rate_all"]),
                "gain_pre_pt": 100 * (sb["rate_pre"] - sa["rate_pre"]), "part_hour_pt": spx["part_hour_pt"],
                "part_before_pt": spx["part_before_pt"], "hour_share_pct": spx["hour_share_pct"]})
    seeds = np.random.default_rng(NO).integers(10_000, 100_000, size=10)
    for sd in seeds:
        o2 = make_orders(draw_field(int(sd)))
        a = simulate(o2, cutoff=840); b = simulate(o2, cutoff=900)
        sa, sb = summary(o2, a), summary(o2, b); spx = split_gain(o2, a, b)
        rob.append({"variant": "場の種", "seed": int(sd), "people": 20, "rate_all_14_pct": 100 * sa["rate_all"],
                    "rate_all_15_pct": 100 * sb["rate_all"], "gain_all_pt": 100 * (sb["rate_all"] - sa["rate_all"]),
                    "gain_pre_pt": 100 * (sb["rate_pre"] - sa["rate_pre"]), "part_hour_pt": spx["part_hour_pt"],
                    "part_before_pt": spx["part_before_pt"], "hour_share_pct": spx["hour_share_pct"]})
        print("seed", sd, round(time.time() - t0, 1))
    out["robust"] = rob
    sr = [r for r in rob if r["variant"] == "場の種"]
    out["seed_range"] = {k: [min(r[k] for r in sr), max(r[k] for r in sr)]
                         for k in ("gain_all_pt", "gain_pre_pt", "part_hour_pt", "part_before_pt", "rate_all_14_pct")}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_cutoff.csv", by_cut)
    wcsv(RES / "robust.csv", rob)
    d14, d15 = daily(od, r14), daily(od, r15)
    rows = []
    for i, D in enumerate(range(WARM_DAYS, FIELD_DAYS)):
        rows.append({"day": i + 1, "weekday": "月火水木金土日"[i % 7], "n_all": int(d14["n_all"][i]),
                     "n_same_14": int(d14["n_same"][i]), "n_same_15": int(d15["n_same"][i]),
                     "rate_all_14_pct": float(100 * d14["rate_all"][i]), "rate_all_15_pct": float(100 * d15["rate_all"][i]),
                     "pile9_14": int(p14[i]), "pile9_15": int(p15[i])})
    wcsv(DATA / "daily_14_15.csv", rows)

    # ---- 図1：上がりの内わけ ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    v = [out["main"]["cut14"]["rate_all_pct"], out["main"]["cut15"]["rate_all_pct"]]
    ax.bar([0, 1], v, color=[GRAY, BLUE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 1, f"{round_half_up(vv, 3):.3f}%", ha="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["締め14:00", "締め15:00"])
    ax.set_ylim(0, 60); ax.set_ylabel("当日の割合（全部、%）")
    ax.set_title("当日の割合（全部）")
    ax = axes[1]
    lab = ["14〜15時に来て\n当日に出た分", "14時より前の\n注文の分", "上がり\n（合計）", "（目安）14〜15時に\n来た注文の割合"]
    vv = [sp["part_hour_pt"], sp["part_before_pt"], gain_all, sp["hour_share_pct"]]
    ax.bar(range(4), vv, color=[BLUE, ORANGE, INK, LIGHT], width=0.6)
    for i, x in enumerate(vv):
        ax.text(i, x + 0.08, f"+{round_half_up(x, 3):.3f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_ylim(0, 4.2); ax.set_ylabel("ポイント")
    ax.set_title("1時間遅らせた上がりの内わけ")
    save(fig, f"a{NO}_gain_breakdown.png", SRC + "。90日の合計どうしの比")

    # ---- 図2：締め時刻ごとの2つの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = [b["cutoff_min"] / 60 for b in by_cut]
    ya = [b["rate_all_pct"] for b in by_cut]; yp = [b["rate_pre_pct"] for b in by_cut]
    ax.plot(x, yp, "o-", color=ORANGE, label="当日の割合（締めまで）")
    ax.plot(x, ya, "o-", color=BLUE, label="当日の割合（全部）")
    for xi, a1, p1 in zip(x, ya, yp):
        ax.text(xi, a1 - 4.5, f"{round_half_up(a1, 3):.3f}", ha="center", fontsize=8.5, color=BLUE)
        ax.text(xi, p1 + 2.2, f"{round_half_up(p1, 3):.3f}", ha="center", fontsize=8.5, color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels([b["cutoff"] for b in by_cut])
    ax.set_ylim(0, 108); ax.set_xlabel("締め時刻"); ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.02, 0.62))
    ax.set_title("締めを遅らせると、当日の割合（全部）が上がる")
    save(fig, f"a{NO}_by_cutoff.png", SRC + "。17:00に1便、20人")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["既定の場", "人数22人"] + [f"種{r['seed']}" for r in sr]
    g = [r["gain_all_pt"] for r in rob]
    h = [r["part_hour_pt"] for r in rob]
    xx = np.arange(len(rob))
    ax.bar(xx, h, color=BLUE, width=0.6, label="14〜15時に来て当日に出た分")
    ax.bar(xx, [gi - hi for gi, hi in zip(g, h)], bottom=h, color=ORANGE, width=0.6, label="14時より前の注文の分")
    ax.plot(xx, [r["hour_share_pct"] for r in rob], "_", color=INK, ms=16, mew=2, label="（目安）14〜15時に来た注文の割合")
    ax.set_xticks(xx); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylim(0, 4.6); ax.set_ylabel("当日の割合（全部）の上がり（ポイント）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("場の種と人数を変えても、上がりは目安の近くにある")
    save(fig, f"a{NO}_checks.png", SRC + "。締め14:00→15:00", y=-0.1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
