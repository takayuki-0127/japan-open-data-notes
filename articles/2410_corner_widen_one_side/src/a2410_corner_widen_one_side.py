"""2410 片方の通路だけを幅1mから1.5mに5割広げると、運べる板の長さは何%延びるのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。直角の角で (a, b)＝(1, 1) と (1.5, 1) を比べる。
細い板（w＝0、主）と幅0.4m の板（従）。両方を1.5m にした場合（式どおり5割）と並べる。
上限は lmax（向きを0.1°刻みで変え、いちばん狭い所の前後±0.1°を0.001°刻みで見直す）。
この場面は乱数を使わない（場面の種2410は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (lmax, stick_formula, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2410
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の建物の曲がり角（企画135の共通の場、乱数 seed 2409）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.9f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lm(a, b, w):
    v, t = lmax(a, b, w, return_theta=True)
    return float(v), float(t)


def gain(a0, b0, a1, b1, w):
    l0, t0 = lm(a0, b0, w); l1, t1 = lm(a1, b1, w)
    return {"a_from": a0, "b_from": b0, "a_to": a1, "b_to": b1, "w": w, "lmax_from": l0, "lmax_to": l1,
            "gain_m": l1 - l0, "gain_pct": 100 * (l1 / l0 - 1), "theta_from_deg": t0, "theta_to_deg": t1}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な値 ----
    thin_one = gain(1.0, 1.0, 1.5, 1.0, 0.0)
    thin_one["formula_from"] = float(stick_formula(1.0, 1.0)); thin_one["formula_to"] = float(stick_formula(1.5, 1.0))
    thin_one["formula_gain_pct"] = 100 * (thin_one["formula_to"] / thin_one["formula_from"] - 1)
    thin_both = gain(1.0, 1.0, 1.5, 1.5, 0.0)
    thin_both["formula_gain_pct"] = 100 * (float(stick_formula(1.5, 1.5)) / float(stick_formula(1.0, 1.0)) - 1)
    w4_one = gain(1.0, 1.0, 1.5, 1.0, 0.4)
    w4_both = gain(1.0, 1.0, 1.5, 1.5, 0.4)
    thin_other = gain(1.0, 1.0, 1.0, 1.5, 0.0)    # 先の通路を広げる（同じになるはず）
    w4_other = gain(1.0, 1.0, 1.0, 1.5, 0.4)
    out["main"] = {"thin_widen_one": thin_one, "thin_widen_both": thin_both,
                   "w04_widen_one": w4_one, "w04_widen_both": w4_both,
                   "thin_widen_exit_side": thin_other, "w04_widen_exit_side": w4_other,
                   "share_of_both_gain_thin": thin_one["gain_m"] / thin_both["gain_m"],
                   "share_of_both_gain_w04": w4_one["gain_m"] / w4_both["gain_m"]}

    # ---- 確かめ1：広げる幅 1.1〜2.0m（もう片方は1m） ----
    by_wide = []
    for k in range(10):
        a1 = round(1.1 + 0.1 * k, 1)
        r0 = gain(1.0, 1.0, a1, 1.0, 0.0); r4 = gain(1.0, 1.0, a1, 1.0, 0.4); rb = gain(1.0, 1.0, a1, a1, 0.0)
        by_wide.append({"a_to": a1, "widen_pct": 100 * (a1 - 1.0), "thin_lmax": r0["lmax_to"], "thin_gain_pct": r0["gain_pct"],
                        "w04_lmax": r4["lmax_to"], "w04_gain_pct": r4["gain_pct"], "thin_both_gain_pct": rb["gain_pct"],
                        "thin_formula_gain_pct": 100 * (float(stick_formula(a1, 1.0)) / float(stick_formula(1.0, 1.0)) - 1)})
    out["check_widen_to"] = by_wide
    out["check_widen_to_max_abs_thin_pct_minus_formula"] = max(abs(r["thin_gain_pct"] - r["thin_formula_gain_pct"]) for r in by_wide)

    # ---- 確かめ2：もとの幅 0.8・1.0・1.2m（片方を5割広げる） ----
    by_base = []
    for a0 in [0.8, 1.0, 1.2]:
        for w in [0.0, 0.4]:
            r = gain(a0, a0, round(1.5 * a0, 2), a0, w)
            by_base.append({"a0": a0, "w": w, "lmax_from": r["lmax_from"], "lmax_to": r["lmax_to"], "gain_m": r["gain_m"],
                            "gain_pct": r["gain_pct"]})
    out["check_base_width"] = by_base

    # ---- 確かめ3：板の幅 0〜0.6m ----
    by_w = []
    for k in range(7):
        w = round(0.1 * k, 1)
        r = gain(1.0, 1.0, 1.5, 1.0, w); rb = gain(1.0, 1.0, 1.5, 1.5, w)
        by_w.append({"w": w, "lmax_1_1": r["lmax_from"], "lmax_15_1": r["lmax_to"], "gain_m": r["gain_m"], "gain_pct": r["gain_pct"],
                     "theta_15_1_deg": r["theta_to_deg"], "lmax_15_15": rb["lmax_to"], "both_gain_pct": rb["gain_pct"]})
    out["check_board_width"] = by_w
    out["run_note"] = "乱数を使わない場面（field_check だけ場の種2409で場を作る）"

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keep = ("a_from", "b_from", "a_to", "b_to", "w", "lmax_from", "lmax_to", "gain_m", "gain_pct")
    wcsv(RES / "main_widen.csv", [{k: r[k] for k in keep} for r in (thin_one, thin_both, w4_one, w4_both, thin_other, w4_other)])
    wcsv(RES / "check_base_width.csv", by_base)
    wcsv(DATA / "gain_by_widen_to.csv", by_wide)
    wcsv(DATA / "gain_by_board_width.csv", by_w)

    # ---- 図1：3つの角での上限 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(3); wd = 0.36
    v0 = [thin_one["lmax_from"], thin_one["lmax_to"], thin_both["lmax_to"]]
    v4 = [w4_one["lmax_from"], w4_one["lmax_to"], w4_both["lmax_to"]]
    ax.bar(x - wd / 2, v0, wd, color=BLUE, label="細い板（幅0）")
    ax.bar(x + wd / 2, v4, wd, color=ORANGE, label="幅0.4m の板")
    for i in range(3):
        ax.text(x[i] - wd / 2, v0[i] + 0.06, f"{v0[i]:.3f}", ha="center", fontsize=9)
        ax.text(x[i] + wd / 2, v4[i] + 0.06, f"{v4[i]:.3f}", ha="center", fontsize=9)
    ax.text(1 - wd / 2, v0[1] + 0.32, f"+{thin_one['gain_pct']:.1f}%", ha="center", fontsize=9, color=BLUE)
    ax.text(1 + wd / 2, v4[1] + 0.32, f"+{w4_one['gain_pct']:.1f}%", ha="center", fontsize=9, color=ORANGE)
    ax.text(2 - wd / 2, v0[2] + 0.32, f"+{thin_both['gain_pct']:.1f}%", ha="center", fontsize=9, color=BLUE)
    ax.text(2 + wd / 2, v4[2] + 0.32, f"+{w4_both['gain_pct']:.1f}%", ha="center", fontsize=9, color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(["1m と1m\n（もと）", "1.5m と1m\n（片方だけ5割広げる）", "1.5m と1.5m\n（両方を5割広げる）"], fontsize=9.5)
    ax.set_ylim(0, 5.0); ax.set_ylabel("平らに回して運べる長さの上限（m）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("片方だけ5割広げても、細い板の上限は2割4分ほどしか延びない")
    save(fig, f"a{NO}_widen_bars.png", SRC + "。直角の角、％はもとの角からの延び")

    # ---- 図2：広げる幅と延び ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xw = [r["widen_pct"] for r in by_wide]
    ax.plot(xw, [r["thin_both_gain_pct"] for r in by_wide], color=GRAY, lw=1.2, ls="--", label="両方を同じだけ広げる（細い板、式どおり）")
    ax.plot(xw, [r["w04_gain_pct"] for r in by_wide], "s-", color=ORANGE, ms=5, label="片方だけ広げる・幅0.4m の板")
    ax.plot(xw, [r["thin_gain_pct"] for r in by_wide], "o-", color=BLUE, ms=5, label="片方だけ広げる・細い板")
    ax.set_xlim(0, 105); ax.set_ylim(0, 105)
    ax.set_xlabel("片方の通路を広げた割合（%、もとの幅1m）"); ax.set_ylabel("運べる長さの延び（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("片方だけ広げたときの延びは、広げた割合よりずっと小さい")
    save(fig, f"a{NO}_gain_by_widen.png", SRC + "。もう片方の通路は1m のまま")

    # ---- 図3：板の幅と延び ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xb = [r["w"] for r in by_w]
    gp = [r["gain_pct"] for r in by_w]
    ax.bar(xb, gp, width=0.07, color=[BLUE] + [LIGHT] * 3 + [ORANGE] + [LIGHT] * 2)
    for xi, v in zip(xb, gp):
        ax.text(xi, v + 1.0, f"+{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(xb); ax.set_xticklabels([f"{v:g}m" for v in xb])
    ax.set_ylim(0, max(gp) * 1.2)
    ax.set_xlabel("板の幅"); ax.set_ylabel("1m と1m → 1.5m と1m の延び（%）")
    ax.set_title("幅のある板ほど、片方を広げたときの延びの割合が大きい")
    save(fig, f"a{NO}_gain_by_board_width.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
