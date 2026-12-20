"""2276 1日の入場の合計を同じにしたまま、枠の上限を午前に多く午後に少なくすると、館内の人数の山は何人下がるのか？（時間指定の入場）

企画123の共通の場（場の種2265、60日）を使う。
置き方：caps=[180]*8+[120]*8（9:00〜12:30 の8枠が180枚、13:00〜16:30 の8枠が120枚、合計2,400枚で共通の場と同じ）。
券の番号 j は枠の順・枠の中の順に振り直すので、j 行目の乱数を当てる人の枠は共通の場と入れかわる。
数える量：館内の人数の山（1日の511点の最大）の60日の平均と、共通の場（全枠150枚）との差。
この場面は場面の乱数を使わない（場面の種2276は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, iter_field, build_day, count_inside, field_check, FIELD_EXPECTED, GRID, NOSHOW_P,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2276）。架空の展示館、共通の場の種2265、60日"
AM = (GRID >= 5400) & (GRID <= 12600)      # 10:30〜12:30
PM = (GRID >= 19800) & (GRID <= 27000)     # 14:30〜16:30
MID = (GRID >= 5400) & (GRID <= 27000)     # 10:30〜16:30
VARIANTS = [("全枠150（共通の場）", [150] * 16), ("午前180・午後120（主な比べ）", [180] * 8 + [120] * 8),
            ("午前160・午後140", [160] * 8 + [140] * 8), ("逆：午前120・午後180", [120] * 8 + [180] * 8),
            ("最初の1枠240・ほか144", [240] + [144] * 15)]


def hm(s):
    s = int(s)
    return f"{9 + s // 3600}:{(s % 3600) // 60:02d}"


def run(caps):
    rows, curves = [], []
    for d, (u, za, zp, zr) in enumerate(iter_field(), start=1):
        p = build_day(u, za, zp, zr, caps=caps)
        ins = count_inside(p["entry"], p["exit"])
        curves.append(ins)
        i = int(np.argmax(ins))
        rows.append({"day": d, "come": int(len(p["j"])), "peak": int(ins[i]), "peak_time_s": int(GRID[i]),
                     "am": float(ins[AM].mean()), "pm": float(ins[PM].mean()), "mid": float(ins[MID].mean()),
                     "mean_wait_s": float((p["entry"] - p["ready"]).mean())})
    return rows, np.array(curves)


def summ(rows, caps):
    f = lambda k: float(np.mean([r[k] for r in rows]))
    pk = np.array([r["peak"] for r in rows], dtype=float)
    am_pt = [r["peak_time_s"] < 14400 for r in rows]
    return {"caps": [int(c) for c in caps], "total_caps": int(sum(caps)), "peak_mean": float(pk.mean()),
            "peak_q10": float(np.quantile(pk, 0.1, method="inverted_cdf")), "peak_q90": float(np.quantile(pk, 0.9, method="inverted_cdf")),
            "peak_min": float(pk.min()), "peak_max": float(pk.max()), "days_peak_before_1300": int(sum(am_pt)),
            "come_mean": f("come"), "am_1030_1230_mean": f("am"), "pm_1430_1630_mean": f("pm"), "mid_1030_1630_mean": f("mid"),
            "mean_wait_s": f("mean_wait_s")}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    res, curves, daily = [], {}, {}
    for name, caps in VARIANTS:
        rows, cv = run(caps)
        s = summ(rows, caps)
        res.append({"variant": name, **s})
        curves[name] = cv.mean(axis=0); daily[name] = rows
        print(name, round(time.time() - t0, 1))
    base = res[0]
    for r in res:
        r["peak_minus_base"] = r["peak_mean"] - base["peak_mean"]
        r["come_minus_base"] = r["come_mean"] - base["come_mean"]
    m = res[1]
    b_rows, m_rows = daily[VARIANTS[0][0]], daily[VARIANTS[1][0]]
    out["main"] = {"base": base, "morning_heavy": m,
                   "peak_diff": m["peak_mean"] - base["peak_mean"],
                   "days_peak_higher": int(sum(a["peak"] > b["peak"] for a, b in zip(m_rows, b_rows))),
                   "formula_plateau_180": 180 * (1 - NOSHOW_P) * 2.5, "formula_plateau_150": 150 * (1 - NOSHOW_P) * 2.5,
                   "formula_plateau_120": 120 * (1 - NOSHOW_P) * 2.5,
                   "formula_note": "枠の上限×来る割合（0.92）×（75分÷30分）",
                   "mean_curve_max_base": float(curves[VARIANTS[0][0]].max()),
                   "mean_curve_max_base_time_s": int(GRID[np.argmax(curves[VARIANTS[0][0]])]),
                   "mean_curve_max_heavy": float(curves[VARIANTS[1][0]].max()),
                   "mean_curve_max_heavy_time_s": int(GRID[np.argmax(curves[VARIANTS[1][0]])])}
    out["variants"] = res
    out["robust_all_raise_peak"] = bool(all(r["peak_minus_base"] > 0 for r in res[1:]))

    # ---- 書き出し ----
    with open(RES / "a2276_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    def wcsv(path, rr):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rr[0].keys()); f.write(",".join(ks) + "\n")
            for x in rr:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else ("|".join(map(str, x[k])) if isinstance(x[k], list) else str(x[k]))
                                 for k in ks) + "\n")
    wcsv(RES / "variants.csv", res)
    wcsv(DATA / "inside_mean_curve.csv", [{"time_s": int(g), "time": hm(g), **{f"v{i}": float(curves[n][t]) for i, (n, _) in enumerate(VARIANTS)}}
                                          for t, g in enumerate(GRID)])
    wcsv(DATA / "daily_peak.csv", [{"day": a["day"], "base_peak": a["peak"], "base_peak_time_s": a["peak_time_s"],
                                    "heavy_peak": b["peak"], "heavy_peak_time_s": b["peak_time_s"]} for a, b in zip(b_rows, m_rows)])

    # ---- 図1：60日の平均の館内の人数 ----
    xh = GRID / 3600 + 9
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    cb, cm = curves[VARIANTS[0][0]], curves[VARIANTS[1][0]]
    ax.plot(xh, cb, color=BLUE, lw=1.4, label="全枠150枚（共通の場）")
    ax.plot(xh, cm, color=ORANGE, lw=1.4, label="午前180枚・午後120枚")
    for v, c, x0, x1, cap, ls in [(out["main"]["formula_plateau_180"], ORANGE, 10.25, 13.0, 180, "--"),
                                  (out["main"]["formula_plateau_150"], BLUE, 10.25, 16.5, 150, "--"),
                                  (out["main"]["formula_plateau_120"], ORANGE, 14.25, 16.5, 120, ":")]:
        ax.hlines(v, x0, x1, color=c, lw=1.0, ls=ls, label=f"式 {v:g}（{cap}枚×0.92×2.5）")
    ax.set_xlim(9, 17.6); ax.set_ylim(0, max(cb.max(), cm.max()) * 1.12)
    ax.set_xticks(range(9, 18)); ax.set_xticklabels([f"{h}:00" for h in range(9, 18)])
    ax.set_xlabel("時刻（1分ごと）"); ax.set_ylabel("館内の人数（60日の平均）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    ax.set_title("午前に多く入れると、午前の館内がそのぶん高くなる")
    save(fig, "a2276_inside_curve.png", SRC + "。点線は式：枠の上限×0.92×（75分÷30分）")

    # ---- 図2：置き方ごとの山 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(res))
    v = [r["peak_mean"] for r in res]
    ax.bar(x, v, 0.6, color=[GRAY, ORANGE, LIGHT, LIGHT, LIGHT])
    for xi, r in zip(x, res):
        t = f"{round_half_up(r['peak_mean'], 3):.3f}"
        if r is not base:
            t += f"\n（{round_half_up(r['peak_minus_base'], 3):+.3f}）"
        ax.text(xi, r["peak_mean"] + 6, t, ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["全枠150\n（共通の場）", "午前180・午後120\n（主な比べ）", "午前160・\n午後140", "逆：午前120・\n午後180",
                                          "最初の1枠240・\nほか144"], fontsize=8.5)
    ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel("館内の人数の山（60日の平均）")
    ax.set_title("1日の合計2,400枚が同じでも、どの配り方でも山は下がらなかった")
    save(fig, "a2276_peak_by_variant.png", SRC + "。かっこは共通の場との差")

    # ---- 図3：日ごとの山 ----
    fig, ax = plt.subplots(figsize=(9, 4.0))
    dd = np.arange(1, 61)
    ax.plot(dd, [r["peak"] for r in b_rows], "o-", color=BLUE, ms=3.5, lw=1, label="全枠150枚")
    ax.plot(dd, [r["peak"] for r in m_rows], "s-", color=ORANGE, ms=3.5, lw=1, label="午前180枚・午後120枚")
    ax.set_xlim(0, 61); ax.set_ylim(0, max(r["peak"] for r in m_rows) * 1.15)
    ax.set_xlabel("日"); ax.set_ylabel("館内の人数の山（人）")
    ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=2)
    ax.set_title("60日のどの日も、午前に多く入れたほうが山が高い")
    save(fig, "a2276_daily_peak.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
