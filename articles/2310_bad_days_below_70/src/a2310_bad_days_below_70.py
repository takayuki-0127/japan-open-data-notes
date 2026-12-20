"""2310 90日の平均で当日の割合が9割を超えていても、7割を下回る日は何日あるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）のまま（締め14:00・20人・17:00便・来た順）。
日ごとの当日の割合（締めまで）の分け方（7割・8割・9割未満の日数）、曜日ごとの値、悪い日とその前の日を並べる。
確かめ：場の種10個（np.random.default_rng(2310).integers(10_000, 100_000, size=10)）／人数21人／締め13:00・15:00。
この場面は場面の乱数を使わない（記事の番号2310は場の種を引くのにだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, daily, summary, morning_pile, staff_minutes, field_check, FIELD_EXPECTED,
                    round_half_up, WARM_DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2310
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
WD = ["月", "火", "水", "木", "金", "土", "日"]


def spread(od, res):
    """日ごとの当日の割合（締めまで）の分け方"""
    dl = daily(od, res)
    r = dl["rate_pre"]
    s = summary(od, res)
    i_min = int(np.argmin(r))
    return {"rate_pre_total_pct": 100 * float(s["rate_pre"]), "rate_pre_daily_mean_pct": 100 * float(r.mean()),
            "days_lt70": int((r < 0.7).sum()), "days_lt80": int((r < 0.8).sum()), "days_lt90": int((r < 0.9).sum()),
            "days_100": int((r == 1.0).sum()),
            "min_day": i_min + 1, "min_day_weekday": WD[i_min % 7], "min_rate_pct": 100 * float(r[i_min])}, dl


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    fld = draw_field(); od = make_orders(fld); res = simulate(od)
    sp, dl = spread(od, res)
    r = dl["rate_pre"]
    piles, clears = morning_pile(od, res)
    wd = np.arange(90) % 7
    # 曜日ごと（合計どうしの比と、日ごとの値の平均）
    week = []
    for k in range(7):
        m = wd == k
        week.append({"weekday": WD[k], "days": int(m.sum()), "n_all_mean": float(dl["n_all"][m].mean()),
                     "n_pre_mean": float(dl["n_pre"][m].mean()),
                     "rate_pre_ratio_pct": 100 * float(dl["n_same"][m].sum() / dl["n_pre"][m].sum()),
                     "rate_pre_daily_mean_pct": 100 * float(r[m].mean()),
                     "rate_pre_min_pct": 100 * float(r[m].min()),
                     "days_lt80": int((r[m] < 0.8).sum()), "days_left": int((dl["left"][m] > 0).sum()),
                     "pile9_mean": float(piles[m].mean())})
    # 悪い日（8割未満）とその前の日
    bad = []
    for i in np.argsort(r, kind="stable"):
        if r[i] >= 0.8:
            break
        i = int(i)
        bad.append({"day": i + 1, "weekday": WD[i % 7], "rate_pre_pct": 100 * float(r[i]),
                    "n_pre": int(dl["n_pre"][i]), "n_same": int(dl["n_same"][i]), "left": int(dl["left"][i]),
                    "pile9": int(piles[i]), "prev_weekday": WD[(i - 1) % 7], "prev_n_all": int(dl["n_all"][i - 1]) if i > 0 else -1,
                    "prev_rate_pre_pct": 100 * float(r[i - 1]) if i > 0 else -1.0})
    sp["lt80_weekdays"] = sorted(set(b["weekday"] for b in bad))
    sp["lt80_all_tue_wed"] = all(b["weekday"] in ("火", "水") for b in bad)
    # 前の日の件数と、その日の当日の割合
    prev_n = dl["n_all"][:-1]; nxt = r[1:]
    sp["corr_prev_n_all_vs_rate_pre"] = float(np.corrcoef(prev_n, nxt)[0, 1])
    sp["corr_pile9_vs_rate_pre"] = float(np.corrcoef(piles, r)[0, 1])
    sp["pile9_mean_lt80_days"] = float(np.mean([b["pile9"] for b in bad]))
    sp["pile9_mean_other_days"] = float(piles[r >= 0.8].mean())
    sp["n_all_mean_monday"] = float(dl["n_all"][wd == 0].mean())
    sp["n_all_mean_all"] = float(dl["n_all"].mean())
    out["main"] = {"spread": sp, "weekday": week, "bad_days_lt80": bad}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：人数21人、締め13:00・15:00 ----
    rob = []
    for name, kw in [("共通の場（20人・締め14:00）", {}), ("人数21人", {"cap_day": staff_minutes(people=21)}),
                     ("締め13:00", {"cutoff": 780}), ("締め15:00", {"cutoff": 900})]:
        rr = res if not kw else simulate(od, **kw)
        s2, _ = spread(od, rr)
        rob.append({"variant": name, **{k: v for k, v in s2.items()}})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 確かめ：場の種10個 ----
    seeds = [int(x) for x in np.random.default_rng(NO).integers(10_000, 100_000, size=10)]
    sd = []
    for s in seeds:
        o2 = make_orders(draw_field(s)); s2, _ = spread(o2, simulate(o2))
        sd.append({"seed": s, **s2})
        print("seed", s, round(time.time() - t0, 1))
    out["seeds"] = {"rows": sd,
                    "rate_pre_total_pct_min": min(x["rate_pre_total_pct"] for x in sd),
                    "rate_pre_total_pct_max": max(x["rate_pre_total_pct"] for x in sd),
                    "days_lt70_min": min(x["days_lt70"] for x in sd), "days_lt70_max": max(x["days_lt70"] for x in sd),
                    "min_rate_pct_min": min(x["min_rate_pct"] for x in sd),
                    "min_rate_pct_max": max(x["min_rate_pct"] for x in sd),
                    "seeds_total_over90": int(sum(x["rate_pre_total_pct"] > 90 for x in sd)),
                    "seeds_total_over90_and_lt70_ge1": int(sum((x["rate_pre_total_pct"] > 90) and (x["days_lt70"] >= 1) for x in sd))}

    # ---- 書き出し ----
    with open(RES / "a2310_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else
                                 ("/".join(x[k]) if isinstance(x[k], list) else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "seeds.csv", sd)
    wcsv(RES / "weekday.csv", week)
    wcsv(RES / "bad_days_lt80.csv", bad)
    wcsv(DATA / "daily.csv", [{"day": i + 1, "weekday": WD[i % 7], "n_all": int(dl["n_all"][i]), "n_pre": int(dl["n_pre"][i]),
                               "n_same": int(dl["n_same"][i]), "left": int(dl["left"][i]), "rate_pre": float(r[i]),
                               "pile9": int(piles[i])} for i in range(90)])

    # ---- 図1：日ごとの当日の割合（締めまで） ----
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(1, 91)
    col = [ORANGE if v < 0.7 else (LIGHT if v >= 0.8 else BLUE) for v in r]
    ax.bar(x, 100 * r, color=col, width=0.8)
    ax.axhline(sp["rate_pre_total_pct"], color=INK, lw=1.2)
    ax.text(91, sp["rate_pre_total_pct"] + 1, f"90日の合計どうしの比\n{round_half_up(sp['rate_pre_total_pct'], 3):.3f}%",
            fontsize=8.5, ha="left", va="bottom")
    ax.axhline(70, color=ORANGE, lw=1, ls="--")
    ax.text(91, 71, "7割", fontsize=9, color=ORANGE, va="bottom")
    for b, yy in zip(bad[:2], (30, 18)):
        ax.annotate(f"{b['day']}日目（{b['weekday']}）{round_half_up(b['rate_pre_pct'], 3):.3f}%", xy=(b["day"], b["rate_pre_pct"]),
                    xytext=(b["day"], yy), ha="center", fontsize=8.5, color=ORANGE,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"),
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 108)
    ax.set_xlabel("数える日（1日目＝月曜）"); ax.set_ylabel("当日の割合（締めまで、%）")
    ax.set_title("平均は9割を超えても、7割を下回る日がある")
    save(fig, "a2310_daily_rate.png", SRC + "。濃い青は7割以上8割未満、橙は7割未満の日")

    # ---- 図2：日数の分け方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    edges = [0, 60, 70, 80, 90, 99.9999, 100.0001]
    labs = ["60%未満", "60〜70%", "70〜80%", "80〜90%", "90%以上\n100%未満", "100%"]
    rp = 100 * r
    cnts = [int(((rp >= edges[i]) & (rp < edges[i + 1])).sum()) for i in range(6)]
    ax.bar(range(6), cnts, color=[ORANGE, ORANGE, BLUE, LIGHT, LIGHT, LIGHT], width=0.6)
    for i, c in enumerate(cnts):
        ax.text(i, c + 1, f"{c}日", ha="center", fontsize=9.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, max(cnts) * 1.15); ax.set_ylabel("日数（90日のうち）")
    ax.set_xlabel("その日の当日の割合（締めまで）")
    ax.set_title("90日の日ごとの当日の割合（締めまで）の分け方")
    save(fig, "a2310_days_by_band.png", SRC, y=-0.06)

    # ---- 図3：曜日ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    v1 = [w["rate_pre_ratio_pct"] for w in week]; v2 = [w["n_all_mean"] for w in week]
    axes[0].bar(range(7), v2, color=GRAY, width=0.6)
    for i, v in enumerate(v2):
        axes[0].text(i, v + 40, f"{round_half_up(v, 1):,.1f}", ha="center", fontsize=8)
    axes[0].set_ylim(0, max(v2) * 1.15); axes[0].set_title("その日に来た件数の平均（置いた曜日の倍率）", fontsize=11)
    axes[0].set_ylabel("件")
    axes[1].bar(range(7), v1, color=BLUE, width=0.6)
    for i, v in enumerate(v1):
        axes[1].text(i, v + 1.5, f"{round_half_up(v, 1):.1f}", ha="center", fontsize=8)
    axes[1].set_ylim(0, 112); axes[1].set_title("当日の割合（締めまで、%）", fontsize=11)
    for ax in axes:
        ax.set_xticks(range(7)); ax.set_xticklabels(WD)
    fig.suptitle("曜日ごと（90日、曜日ごとに合計どうしの比）", y=1.02)
    save(fig, "a2310_weekday.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
