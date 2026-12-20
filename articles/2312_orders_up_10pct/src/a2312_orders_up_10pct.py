"""2312 1日の注文が3,000件から3,300件に1割増えると、当日の割合は何ポイント下がり、翌朝の残りは何倍になるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）。make_orders(fld, base=3300)（同じ乱数で件数だけ増える。先頭の注文は同じ）を
共通の場と同じ締め14:00・20人・17:00便・来た順で流し、当日の割合2つと9時の山の平均の倍率を比べる。
9時の山の最初の30日と最後の30日の平均も並べる（増え続けていないか）。
確かめ：3,150件・3,450件・3,500件／3,300件で人数22人／場の種10個（np.random.default_rng(2312).integers(10_000, 100_000, size=10)）。
この場面は場面の乱数を使わない（記事の番号2312は場の種を引くのにだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, daily, summary, morning_pile, staff_minutes, field_check, FIELD_EXPECTED,
                    round_half_up, hhmm, WARM_DAYS, FIELD_DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2312
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
HAND_MIN = 10_560   # 1日の手の量（人・分）＝20×480＋16×60


def run(fld, base, people=20):
    od = make_orders(fld, base=base)
    cap = staff_minutes(people=people)
    res = simulate(od, cap_day=cap)
    s = summary(od, res)
    piles, clears = morning_pile(od, res)
    cnt = (od["day"] >= WARM_DAYS) & (od["day"] < FIELD_DAYS)
    work_min_day = float(od["proc_s"][cnt].sum() / 60 / 90)
    return {"base": base, "people": people, "n_all_mean": float(cnt.sum() / 90),
            "rate_all_pct": 100 * float(s["rate_all"]), "rate_pre_pct": 100 * float(s["rate_pre"]),
            "pile9_mean": float(piles.mean()), "pile9_first30": float(piles[:30].mean()), "pile9_last30": float(piles[-30:].mean()),
            "pile9_max": int(piles.max()), "clear_mean_min": float(np.nanmean(clears)), "days_not_cleared": int(np.isnan(clears).sum()),
            "days_left": s["days_left"], "left_total": s["left_total"], "days_pre_lt70": s["days_pre_lt70"],
            "load_formula": 3.0 * base / (HAND_MIN * people / 20), "load_actual": work_min_day / (cap.sum() / 60),
            "work_min_per_day": work_min_day}, (od, res, piles, clears)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fld = draw_field()
    a, (o0, r0, p0, c0) = run(fld, 3000)
    b, (o1, r1, p1, c1) = run(fld, 3300)
    d0, d1 = daily(o0, r0), daily(o1, r1)
    m = {"base3000": a, "base3300": b,
         "drop_rate_all_pt": a["rate_all_pct"] - b["rate_all_pct"], "drop_rate_pre_pt": a["rate_pre_pct"] - b["rate_pre_pct"],
         "pile9_ratio": b["pile9_mean"] / a["pile9_mean"], "n_ratio": b["n_all_mean"] / a["n_all_mean"],
         "pile9_ratio_first30": b["pile9_first30"] / a["pile9_first30"], "pile9_ratio_last30": b["pile9_last30"] / a["pile9_last30"],
         "clear_later_min": b["clear_mean_min"] - a["clear_mean_min"]}
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：件数3,150・3,450・3,500、3,300件で22人 ----
    rob = [a]
    for base, ppl in [(3150, 20), (3300, 20), (3450, 20), (3500, 20), (3300, 22)]:
        r = b if (base, ppl) == (3300, 20) else run(fld, base, ppl)[0]
        rob.append(r)
        print(base, ppl, round(time.time() - t0, 1))
    for r in rob:
        r["pile9_ratio_vs_3000"] = r["pile9_mean"] / a["pile9_mean"]
        r["drop_rate_all_pt"] = a["rate_all_pct"] - r["rate_all_pct"]
        r["drop_rate_pre_pt"] = a["rate_pre_pct"] - r["rate_pre_pct"]
    out["robust"] = rob

    # ---- 確かめ：場の種10個 ----
    seeds = [int(x) for x in np.random.default_rng(NO).integers(10_000, 100_000, size=10)]
    sd = []
    for s in seeds:
        f2 = draw_field(s)
        x0 = run(f2, 3000)[0]; x1 = run(f2, 3300)[0]
        sd.append({"seed": s, "rate_all_3000": x0["rate_all_pct"], "rate_all_3300": x1["rate_all_pct"],
                   "drop_rate_all_pt": x0["rate_all_pct"] - x1["rate_all_pct"],
                   "rate_pre_3000": x0["rate_pre_pct"], "rate_pre_3300": x1["rate_pre_pct"],
                   "drop_rate_pre_pt": x0["rate_pre_pct"] - x1["rate_pre_pct"],
                   "pile9_3000": x0["pile9_mean"], "pile9_3300": x1["pile9_mean"], "pile9_ratio": x1["pile9_mean"] / x0["pile9_mean"],
                   "pile9_first30_3300": x1["pile9_first30"], "pile9_last30_3300": x1["pile9_last30"]})
        print("seed", s, round(time.time() - t0, 1))
    out["seeds"] = {"rows": sd}
    for k in ("drop_rate_all_pt", "drop_rate_pre_pt", "pile9_ratio"):
        out["seeds"][k + "_min"] = min(x[k] for x in sd); out["seeds"][k + "_max"] = max(x[k] for x in sd)
    out["seeds"]["seeds_last30_gt_first30"] = int(sum(x["pile9_last30_3300"] > x["pile9_first30_3300"] for x in sd))

    # ---- 書き出し ----
    with open(RES / "a2312_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "seeds.csv", sd)
    wcsv(DATA / "daily.csv", [{"day": i + 1, "n_all_3000": int(d0["n_all"][i]), "n_all_3300": int(d1["n_all"][i]),
                               "rate_pre_3000": float(d0["rate_pre"][i]), "rate_pre_3300": float(d1["rate_pre"][i]),
                               "rate_all_3000": float(d0["rate_all"][i]), "rate_all_3300": float(d1["rate_all"][i]),
                               "pile9_3000": int(p0[i]), "pile9_3300": int(p1[i]),
                               "clear_3000": float(c0[i]), "clear_3300": float(c1[i])} for i in range(90)])

    # ---- 図1：9時の山（日ごと） ----
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(1, 91)
    ax.plot(x, p0, color=BLUE, lw=1.3, label=f"3,000件（平均 {round_half_up(a['pile9_mean'], 1):,.1f}件）")
    ax.plot(x, p1, color=ORANGE, lw=1.3, label=f"3,300件（平均 {round_half_up(b['pile9_mean'], 1):,.1f}件）")
    for (lo, hi) in [(1, 30), (61, 90)]:
        v = p1[lo - 1:hi].mean()
        ax.hlines(v, lo, hi, color=ORANGE, ls="--", lw=1)
        ax.text((lo + hi) / 2, 450, f"3,300件の{lo}〜{hi}日目の平均（破線）\n{round_half_up(v, 1):,.1f}件", ha="center", fontsize=8.5,
                color=ORANGE, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_ylim(0, max(p1.max(), p0.max()) * 1.15); ax.set_xlim(0, 91)
    ax.set_xlabel("数える日（1日目＝月曜）"); ax.set_ylabel("9時の山（件）")
    ax.set_title(f"1日の注文を1割増やすと、9時の山の平均は{round_half_up(m['pile9_ratio'], 3):.3f}倍")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2312_pile9_daily.png", SRC + "。締め14:00・20人・17:00便")

    # ---- 図2：当日の割合2つ ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, key, tt in [(axes[0], "rate_all_pct", "当日の割合（全部）"), (axes[1], "rate_pre_pct", "当日の割合（締めまで）")]:
        v = [a[key], b[key]]
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv + 1.5, f"{round_half_up(vv, 3):.3f}%", ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["3,000件", "3,300件"])
        ax.set_ylim(0, 112); ax.set_ylabel("%"); ax.set_title(tt, fontsize=12)
        ax.text(0.5, 104, f"{round_half_up(b[key] - a[key], 3):+.3f}ポイント", ha="center", fontsize=10)
    fig.suptitle("締め14:00・20人・17:00便（90日の合計どうしの比）", y=1.02)
    save(fig, "a2312_rates.png", SRC)

    # ---- 図3：件数を変えた場合 ----
    rr = [r for r in rob if r["people"] == 20]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    xs = [r["base"] for r in rr]
    axes[0].plot(xs, [r["pile9_ratio_vs_3000"] for r in rr], "o-", color=ORANGE, label="9時の山の倍率")
    axes[0].plot(xs, [r["base"] / 3000 for r in rr], "s--", color=GRAY, label="件数の倍率")
    for xx, r in zip(xs, rr):
        axes[0].text(xx, r["pile9_ratio_vs_3000"] + 0.05, f"{round_half_up(r['pile9_ratio_vs_3000'], 3):.3f}", ha="center", fontsize=8.5)
    axes[0].set_ylim(0.9, max(r["pile9_ratio_vs_3000"] for r in rr) * 1.12)
    axes[0].set_ylabel("3,000件に対する倍率"); axes[0].set_title("9時の山の平均", fontsize=11)
    axes[0].legend(fontsize=9, frameon=False, loc="upper left")
    axes[1].plot(xs, [r["rate_pre_pct"] for r in rr], "o-", color=BLUE, label="締めまで")
    axes[1].plot(xs, [r["rate_all_pct"] for r in rr], "o-", color=ORANGE, label="全部")
    for xx, r in zip(xs, rr):
        axes[1].text(xx, r["rate_pre_pct"] + 2.5, f"{round_half_up(r['rate_pre_pct'], 1):.1f}", ha="center", fontsize=8.5)
        axes[1].text(xx, r["rate_all_pct"] + 2.5, f"{round_half_up(r['rate_all_pct'], 1):.1f}", ha="center", fontsize=8.5)
    axes[1].set_ylim(0, 110); axes[1].set_ylabel("%"); axes[1].set_title("当日の割合", fontsize=11)
    axes[1].legend(fontsize=9, frameon=False, loc="lower left")
    for ax in axes:
        ax.set_xticks(xs); ax.set_xticklabels([f"{v:,}" for v in xs], fontsize=8.5, rotation=40); ax.set_xlabel("1日の注文の基準の件数")
    fig.suptitle("件数を変えた場合（20人・締め14:00）", y=1.02)
    save(fig, "a2312_by_orders.png", SRC, y=-0.08)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
