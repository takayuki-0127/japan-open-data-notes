"""2275 平日の来ない人が6%、休みの日が13.5%のとき、60日の平均8%で見込んだ館内の人数の山は、
平日と休みの日でそれぞれ何人外れるのか？（時間指定の入場）

企画123の共通の場（場の種2265、60日）を使う。
本当：来ない割合を、休みの日（(d−1)%7 が5・6、16日）は13.5%、平日（44日）は6%にする（場の u をそのまま使い、u < 割合 なら来ない）。
見込み：共通の場（全日8%）。日数で重みを付けた平均は (6%×44＋13.5%×16)÷60＝8.0%。
数える量：平日・休みの日ごとの、館内の人数の山（1日の511点の最大）の平均と、その差（見込み−本当）。
この場面は場面の乱数を使わない（場面の種2275は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, iter_field, build_day, count_inside, is_holiday, field_check, FIELD_EXPECTED, GRID,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2275）。架空の展示館、共通の場の種2265、60日"
MID = (GRID >= 5400) & (GRID <= 27000)     # 10:30〜16:30


def run(p_week=0.06, p_hol=0.135, hol=is_holiday):
    """日ごとの本当（日の種類で来ない割合を変える）と見込み（全日8%）"""
    rows = []
    for d, (u, za, zp, zr) in enumerate(iter_field(), start=1):
        h = bool(hol(d))
        p_true = p_hol if h else p_week
        a = build_day(u, za, zp, zr, noshow_p=p_true)
        b = build_day(u, za, zp, zr)
        ia, ib = count_inside(a["entry"], a["exit"]), count_inside(b["entry"], b["exit"])
        rows.append({"day": d, "holiday": int(h), "noshow_true": p_true, "come_true": int(len(a["j"])), "come_fc": int(len(b["j"])),
                     "peak_true": int(ia.max()), "peak_fc": int(ib.max()), "mid_true": float(ia[MID].mean()), "mid_fc": float(ib[MID].mean())})
    return rows


def group(rows):
    out = {}
    for name, h in [("weekday", 0), ("holiday", 1), ("all", None)]:
        r = [x for x in rows if h is None or x["holiday"] == h]
        f = lambda k: float(np.mean([x[k] for x in r]))
        diff = np.array([x["peak_fc"] - x["peak_true"] for x in r], dtype=float)
        out[name] = {"days": len(r), "noshow_true_mean": f("noshow_true"), "peak_true_mean": f("peak_true"), "peak_fc_mean": f("peak_fc"),
                     "peak_fc_minus_true": f("peak_fc") - f("peak_true"),
                     "peak_diff_min": float(diff.min()), "peak_diff_max": float(diff.max()),
                     "abs_peak_diff_mean": float(np.abs(diff).mean()),
                     "come_true_mean": f("come_true"), "come_fc_mean": f("come_fc"), "come_fc_minus_true": f("come_fc") - f("come_true"),
                     "mid_true_mean": f("mid_true"), "mid_fc_mean": f("mid_fc"), "mid_fc_minus_true": f("mid_fc") - f("mid_true")}
    return out


def hol3(d):
    """確かめ：休みの日を週3日（(d−1)%7 が4・5・6、24日）にした暦"""
    return (d - 1) % 7 in (4, 5, 6)


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    rows = run()
    g = group(rows)
    nh = sum(r["holiday"] for r in rows)
    out["main"] = {"days_weekday": 60 - nh, "days_holiday": nh,
                   "noshow_weighted_mean": float(np.mean([r["noshow_true"] for r in rows])), **g,
                   "holiday_minus_weekday_true": g["holiday"]["peak_true_mean"] - g["weekday"]["peak_true_mean"],
                   "holiday_minus_weekday_fc": g["holiday"]["peak_fc_mean"] - g["weekday"]["peak_fc_mean"],
                   "formula_mid_weekday": 150 * (1 - 0.06) * 2.5, "formula_mid_holiday": 150 * (1 - 0.135) * 2.5,
                   "formula_mid_fc": 150 * (1 - 0.08) * 2.5, "formula_note": "枠の上限×来る割合×（75分÷30分）",
                   "days_fc_below_true_weekday": int(sum(r["peak_fc"] < r["peak_true"] for r in rows if not r["holiday"])),
                   "days_fc_above_true_holiday": int(sum(r["peak_fc"] > r["peak_true"] for r in rows if r["holiday"]))}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []
    for name, kw, nhd in [("平日6%・休み13.5%（主な比べ）", None, 16), ("平日7%・休み10.75%", dict(p_week=0.07, p_hol=0.1075), 16),
                          ("平日5%・休み16.25%", dict(p_week=0.05, p_hol=0.1625), 16),
                          ("休みの日を週3日：平日6%・休み11%", dict(p_week=0.06, p_hol=0.11, hol=hol3), 24),
                          ("企画案の平日5%・休み12%（平均6.87%）", dict(p_week=0.05, p_hol=0.12), 16)]:
        gg = g if kw is None else group(run(**kw))
        pw = 0.06 if kw is None else kw["p_week"]; ph = 0.135 if kw is None else kw["p_hol"]
        rob.append({"variant": name, "p_weekday": pw, "p_holiday": ph, "holiday_days": nhd,
                    "noshow_weighted_mean": (pw * (60 - nhd) + ph * nhd) / 60,
                    "weekday_true": gg["weekday"]["peak_true_mean"], "weekday_fc": gg["weekday"]["peak_fc_mean"],
                    "weekday_fc_minus_true": gg["weekday"]["peak_fc_minus_true"],
                    "holiday_true": gg["holiday"]["peak_true_mean"], "holiday_fc": gg["holiday"]["peak_fc_mean"],
                    "holiday_fc_minus_true": gg["holiday"]["peak_fc_minus_true"],
                    "all_fc_minus_true": gg["all"]["peak_fc_minus_true"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a2275_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    def wcsv(path, rr):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rr[0].keys()); f.write(",".join(ks) + "\n")
            for x in rr:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_daytype.csv", [{"daytype": k, **v} for k, v in g.items()])
    wcsv(DATA / "daily_peak.csv", rows)

    # ---- 図1：平日と休みの日の山（本当と見込み） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    lab = [f"平日（{60 - nh}日）\n来ない人6%", f"休みの日（{nh}日）\n来ない人13.5%"]
    tv = [g["weekday"]["peak_true_mean"], g["holiday"]["peak_true_mean"]]
    fv = [g["weekday"]["peak_fc_mean"], g["holiday"]["peak_fc_mean"]]
    x = np.arange(2)
    ax.bar(x - 0.2, tv, 0.4, color=BLUE, label="本当")
    ax.bar(x + 0.2, fv, 0.4, color=LIGHT, label="見込み（全日8%）")
    for xi, a, b in zip(x, tv, fv):
        ax.text(xi - 0.2, a + 4, f"{round_half_up(a, 3):.3f}", ha="center", fontsize=9)
        ax.text(xi + 0.2, b + 4, f"{round_half_up(b, 3):.3f}", ha="center", fontsize=9)
        ax.text(xi, max(a, b) + 30, f"見込み−本当：{round_half_up(b - a, 3):+.3f}人", ha="center", fontsize=9.5, color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=10)
    ax.set_ylim(0, max(tv + fv) * 1.35); ax.set_ylabel("館内の人数の山（日の種類ごとの平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("平均8%の見込みは、平日に少なく、休みの日に多く外れる")
    save(fig, "a2275_peak_by_daytype.png", SRC)

    # ---- 図2：日ごとの山 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    dd = np.array([r["day"] for r in rows]); hh = np.array([r["holiday"] for r in rows], bool)
    pt = np.array([r["peak_true"] for r in rows]); pf = np.array([r["peak_fc"] for r in rows])
    for d in dd[hh]:
        ax.axvspan(d - 0.5, d + 0.5, color="#fbe3d8", zorder=0, lw=0)
    ax.plot(dd, pf, "o", color=GRAY, ms=4, mfc="white", label="見込み（全日8%）")
    ax.plot(dd[~hh], pt[~hh], "o", color=BLUE, ms=4.5, label="本当・平日（6%）")
    ax.plot(dd[hh], pt[hh], "s", color=ORANGE, ms=4.5, label="本当・休みの日（13.5%）")
    lo = min(pt.min(), pf.min()); hi = max(pt.max(), pf.max())
    ax.set_ylim(lo - 25, hi + 15); ax.set_xlim(0, 61)
    ax.set_xlabel("日（網かけは休みの日）"); ax.set_ylabel("館内の人数の山（人）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=3)
    ax.set_title("日ごとの山：休みの日だけ下に離れる")
    save(fig, "a2275_daily_peak.png", SRC + "。縦軸は0から始めていない")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(rob))
    w = [r["weekday_fc_minus_true"] for r in rob]; h = [r["holiday_fc_minus_true"] for r in rob]
    ax.bar(x - 0.2, w, 0.4, color=BLUE, label="平日")
    ax.bar(x + 0.2, h, 0.4, color=ORANGE, label="休みの日")
    for xi, a, b in zip(x, w, h):
        ax.text(xi - 0.2, a + (1 if a >= 0 else -1), f"{round_half_up(a, 1):+.1f}", ha="center", va="bottom" if a >= 0 else "top", fontsize=8.5)
        ax.text(xi + 0.2, b + (1 if b >= 0 else -1), f"{round_half_up(b, 1):+.1f}", ha="center", va="bottom" if b >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["平日6%・休み13.5%\n（主な比べ）", "平日7%・\n休み10.75%", "平日5%・\n休み16.25%",
                                          "休み週3日\n平日6%・休み11%", "企画案の5%・12%\n（平均6.87%）"], fontsize=8.5)
    ax.set_ylabel("見込み（全日8%）−本当（人）")
    ax.set_ylim(min(w + h) - 8, max(w + h) + 8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("どの置き方でも、平日は少なく、休みの日は多く外れる")
    save(fig, "a2275_robust.png", SRC + "。見込みはどれも全日8%の共通の場")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
