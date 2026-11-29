"""1359 置き場をはさんだ2台の点検を同じ時刻にそろえるのとずらすのとで、ラインの作れる数はどれだけ違うのか？（架空のデータ）

架空の工場の包装ライン：前の台（成形機）→ 置き場 → 後ろの台（包装機）。
1分ごとに動かす。前の台は1分に r1 個作って置き場へ、後ろの台は1分に r2 個まで置き場から取る。
置き場が満杯なら前の台は作れず、空なら後ろの台は取れない。ラインの作れる数＝後ろの台が取った数。
どちらの台も、1日（960分）に1回、決まった長さの点検で止まる。突然の停止は1分ごとの確率で起き、
直るのも1分ごとの確率（止まっている間も時間で進む）。点検の時刻を「そろえる」「ずらす」で比べる。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1359
SRC = "架空の工場の2台のライン（作成者が置いた速さ・停止・点検からの乱数、seed 1359）"
DAY = 960            # 1日の分（16時間）
DAYS = 6             # 1日目は慣らしとして捨て、2〜6日目を数える
M1_START = 240       # 前の台の点検の始まり（分）
BUFFERS = [0, 15, 30, 60, 120, 240]


def simulate(cfg, n, seed, keep_trace=False):
    """cfg：各列が同じ長さの dict（r1, r2, B, s1, s2, L, mtbf, mttr）。n 本のラインを同時に動かす。
    乱数は全部の置き方で共通（同じ乱数で比べる）。返り値は置き方×ラインの1日あたりの作れる数。"""
    C = len(cfg["r1"])
    g = lambda k: np.repeat(np.asarray(cfg[k], float), n)
    r1, r2, B, s1, s2, L = g("r1"), g("r2"), g("B"), g("s1"), g("s2"), g("L")
    pf, pr = 1.0 / g("mtbf"), 1.0 / g("mttr")
    rng = np.random.default_rng(seed)
    up1 = np.ones(C * n, bool); up2 = np.ones(C * n, bool)
    buf = B / 2.0
    out = np.zeros(C * n); out_count = np.zeros(C * n)
    run1 = np.zeros(C * n); run2 = np.zeros(C * n)
    trace = []
    for t in range(DAY * DAYS):
        u1 = np.tile(rng.random(n), C); u2 = np.tile(rng.random(n), C)
        up1 = np.where(up1, u1 >= pf, u1 < pr)
        up2 = np.where(up2, u2 >= pf, u2 < pr)
        m = t % DAY
        mt1 = (m >= s1) & (m < s1 + L); mt2 = (m >= s2) & (m < s2 + L)
        w1 = up1 & ~mt1; w2 = up2 & ~mt2
        avail = buf + np.where(w1, r1, 0.0)
        take = np.minimum(np.where(w2, r2, 0.0), avail)
        buf = np.minimum(avail - take, B)
        if t >= DAY:
            out += take; run1 += w1; run2 += w2
        if keep_trace:
            trace.append((t, buf.copy(), w1.copy(), w2.copy(), take.copy()))
    days = DAYS - 1
    res = {"out": (out / days).reshape(C, n), "run1": (run1 / days).reshape(C, n),
           "run2": (run2 / days).reshape(C, n)}
    if keep_trace:
        res["trace"] = trace
    return res


def paired(a, b):
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def main():
    t0 = time.time()
    # ---- 基本：r1=r2=1個/分、突然の停止は平均120分に1回・平均10分、点検60分 ----
    offsets = [0, 60, 120, 240, 480]
    cfg = {k: [] for k in ["r1", "r2", "B", "s1", "s2", "L", "mtbf", "mttr", "off"]}
    for B in BUFFERS:
        for off in offsets:
            for k, v in zip(cfg, [1.0, 1.0, B, M1_START, M1_START + off, 60, 120, 10, off]):
                cfg[k].append(v)
    N = 2000
    r = simulate(cfg, N, SEED)
    base_rows = []
    for i in range(len(cfg["B"])):
        base_rows.append({"buffer": cfg["B"][i], "offset_min": cfg["off"][i],
                          "out_per_day": round(float(r["out"][i].mean()), 3)})
    base = pd.DataFrame(base_rows)
    # そろえる（ずれ0）とずらす（ずれ480分＝半日）の差
    cmp_rows = []
    for B in BUFFERS:
        ia = [i for i in range(len(cfg["B"])) if cfg["B"][i] == B and cfg["off"][i] == 0][0]
        for off in offsets[1:]:
            ib = [i for i in range(len(cfg["B"])) if cfg["B"][i] == B and cfg["off"][i] == off][0]
            d, se = paired(r["out"][ia], r["out"][ib])
            cmp_rows.append({"buffer": B, "offset_min": off,
                             "aligned": round(float(r["out"][ia].mean()), 3),
                             "staggered": round(float(r["out"][ib].mean()), 3),
                             "aligned_minus_staggered": round(d, 3), "se": round(se, 3),
                             "diff_pct_of_staggered": round(100 * d / float(r["out"][ib].mean()), 3),
                             "share_days_staggered_more": round(float((r["out"][ib] > r["out"][ia] + 1e-9).mean()), 4)})
    cmp = pd.DataFrame(cmp_rows)
    base.to_csv(RES / "base_by_offset.csv", index=False)
    cmp.to_csv(RES / "base_aligned_vs_staggered.csv", index=False)

    # 1台ずつの点検と突然の停止だけで決まる上限：後ろの台の動いた分（r2×動いた分）と前の台の動いた分の小さい方
    ia0 = [i for i in range(len(cfg["B"])) if cfg["B"][i] == 0 and cfg["off"][i] == 0][0]
    run1 = float(r["run1"][ia0].mean()); run2 = float(r["run2"][ia0].mean())
    # 突然の停止がないときの式どおりの値（置き場0）：そろえる 960−60、ずらす 960−120
    det = {"aligned_no_failure_buffer0": DAY - 60, "staggered_no_failure_buffer0": DAY - 120,
           "no_failure_buffer_ge_60_both": DAY - 60}

    # ---- 例：置き場30個の1日（ずれ0 と ずれ480）、1本目のライン ----
    ex_cfg = {k: [] for k in ["r1", "r2", "B", "s1", "s2", "L", "mtbf", "mttr"]}
    for off in [0, 480]:
        for k, v in zip(ex_cfg, [1.0, 1.0, 30, M1_START, M1_START + off, 60, 120, 10]):
            ex_cfg[k].append(v)
    ex = simulate(ex_cfg, 1, SEED + 7, keep_trace=True)
    rows = []
    for (t, b, w1, w2, tk) in ex["trace"]:
        if DAY <= t < 2 * DAY:
            rows.append({"minute": t - DAY, "aligned_buffer": round(float(b[0]), 3),
                         "aligned_m1_running": int(w1[0]), "aligned_m2_running": int(w2[0]),
                         "aligned_out": round(float(tk[0]), 3),
                         "staggered_buffer": round(float(b[1]), 3),
                         "staggered_m1_running": int(w1[1]), "staggered_m2_running": int(w2[1]),
                         "staggered_out": round(float(tk[1]), 3)})
    exdf = pd.DataFrame(rows)
    exdf.to_csv(DATA / "example_day_buffer30.csv", index=False)
    ex_sum = {"aligned_out_day2": round(float(exdf.aligned_out.sum()), 3),
              "staggered_out_day2": round(float(exdf.staggered_out.sum()), 3)}

    # ---- 確かめ：速さの比 × 突然の停止の間隔 × 点検の長さ の27通り × 置き場6通り ----
    gcfg = {k: [] for k in ["r1", "r2", "B", "s1", "s2", "L", "mtbf", "mttr", "ratio", "sched"]}
    combos = [(ra, mt, L) for ra in [0.9, 1.0, 1.1] for mt in [60, 120, 240] for L in [30, 60, 120]]
    for ra, mt, L in combos:
        for B in BUFFERS:
            for sched, off in [("aligned", 0), ("staggered", 480)]:
                for k, v in zip(gcfg, [ra, 1.0, B, M1_START, M1_START + off, L, mt, 10, ra, sched]):
                    gcfg[k].append(v)
    NG = 300
    gr = simulate(gcfg, NG, SEED + 1)
    grow = []
    for i in range(0, len(gcfg["B"]), 2):
        d, se = paired(gr["out"][i], gr["out"][i + 1])
        grow.append({"speed_ratio_front_to_back": gcfg["ratio"][i], "mtbf_min": gcfg["mtbf"][i],
                     "check_min": gcfg["L"][i], "buffer": gcfg["B"][i],
                     "aligned": round(float(gr["out"][i].mean()), 3),
                     "staggered": round(float(gr["out"][i + 1].mean()), 3),
                     "aligned_minus_staggered": round(d, 3), "se": round(se, 3),
                     "diff_pct_of_staggered": round(100 * d / float(gr["out"][i + 1].mean()), 3)})
    grid = pd.DataFrame(grow)
    grid.to_csv(RES / "grid.csv", index=False)

    def rng_(s):
        return [round(float(s.min()), 3), round(float(s.max()), 3)]
    gsum = {"n_cases": int(len(grid)),
            "diff_pct_range": rng_(grid.diff_pct_of_staggered),
            "n_staggered_more_by_2se": int((grid.aligned_minus_staggered < -2 * grid.se).sum()),
            "n_aligned_more_by_2se": int((grid.aligned_minus_staggered > 2 * grid.se).sum()),
            "n_within_2se": int((grid.aligned_minus_staggered.abs() <= 2 * grid.se).sum()),
            "min_diff_items": round(float(grid.aligned_minus_staggered.min()), 3),
            "by_buffer_diff_pct_range": {str(B): rng_(grid[grid.buffer == B].diff_pct_of_staggered) for B in BUFFERS},
            "buffer0_diff_items_range": rng_(grid[grid.buffer == 0].aligned_minus_staggered),
            "buffer240_diff_items_range": rng_(grid[grid.buffer == 240].aligned_minus_staggered)}
    sm = grid[grid.aligned_minus_staggered < -2 * grid.se]
    gsum["staggered_more_by_2se_cases"] = sm[["speed_ratio_front_to_back", "mtbf_min", "check_min", "buffer",
                                              "aligned_minus_staggered", "diff_pct_of_staggered"]].to_dict("records")
    gsum["by_ratio_diff_pct_range_buffer240"] = {str(ra): rng_(grid[(grid.buffer == 240) & (grid.speed_ratio_front_to_back == ra)].diff_pct_of_staggered) for ra in [0.9, 1.0, 1.1]}
    # 置き場0で、差が点検の長さにどれだけ近いか（式：ずらすと点検の長さ分だけ余計に止まる）
    b0 = grid[grid.buffer == 0].copy()
    b0["diff_over_check_x_rate"] = b0.aligned_minus_staggered / (b0.check_min * np.minimum(b0.speed_ratio_front_to_back, 1.0))
    gsum["buffer0_diff_over_check_range"] = rng_(b0.diff_over_check_x_rate)

    cb = cmp[cmp.offset_min == 480].set_index("buffer")
    out = {"base": {"line_per_day_lines": N, "days_counted": DAYS - 1,
                    "run_min_per_day_front": round(run1, 3), "run_min_per_day_back": round(run2, 3),
                    "aligned_vs_staggered480": cb[["aligned", "staggered", "aligned_minus_staggered", "se",
                                                   "diff_pct_of_staggered", "share_days_staggered_more"]]
                    .reset_index().to_dict("records"),
                    "max_diff_pct_over_offsets_by_buffer": {str(B): round(float(cmp[cmp.buffer == B].diff_pct_of_staggered.max()), 3) for B in BUFFERS},
                    "min_diff_pct_over_offsets_by_buffer": {str(B): round(float(cmp[cmp.buffer == B].diff_pct_of_staggered.min()), 3) for B in BUFFERS}},
           "no_failure_formula": det, "example_day_buffer30": ex_sum, "grid_summary": gsum}
    json.dump(out, open(RES / "a1359_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- 図1：置き場30個の例の1日 ----
    fig, axs = plt.subplots(2, 1, figsize=(7.6, 5.0), sharex=True)
    for ax, key, ttl in [(axs[0], "aligned", "点検をそろえる（2台とも240〜300分）"),
                         (axs[1], "staggered", "点検をずらす（前の台240〜300分、後ろの台720〜780分）")]:
        ax.plot(exdf.minute, exdf[f"{key}_buffer"], color=BLUE, lw=1.2, label="置き場の数")
        for col, y, c, lab in [(f"{key}_m1_running", -4, ORANGE, "前の台が止まっている"),
                               (f"{key}_m2_running", -8, GRAY, "後ろの台が止まっている")]:
            stop = exdf.minute[exdf[col] == 0]
            ax.scatter(stop, np.full(len(stop), y), s=2, color=c, label=lab, marker="|")
        ax.set_ylim(-10, 42); ax.set_ylabel("置き場の数（個）")
        ax.set_title(f"{ttl}：作れた数 {ex_sum[key + '_out_day2']:,.0f}個", fontsize=10.5)
        ax.axhline(0, color=INK, lw=.6)
    axs[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    axs[1].set_xlabel("1日の中の時刻（分）")
    fig.suptitle("置き場30個の例の1日（1本のライン）", fontsize=12)
    save(fig, "a1359_example_day.png", SRC)

    # ---- 図2：置き場の大きさごとの差（基本、ずれ480分） ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(BUFFERS))
    v = cb.aligned_minus_staggered.values
    ax.bar(x, v, color=BLUE, width=.6)
    ax.errorbar(x, v, yerr=2 * cb.se.values, fmt="none", color=INK, lw=1, capsize=3)
    for i, val in enumerate(v):
        ax.text(i, val + 2.5, f"{val:.3f}個", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{b}個" for b in BUFFERS])
    ax.set_xlabel("置き場の大きさ（1分に1個作る速さで、何分ぶんか）"); ax.set_ylim(0, max(v) * 1.2)
    ax.set_ylabel("そろえる − ずらす（1日の作れる数、個）")
    ax.set_title("そろえた方が多く作れた差は、置き場が大きいほど縮んだ（基本、2,000本×5日）", fontsize=11)
    save(fig, "a1359_by_buffer.png", SRC)

    # ---- 図3：27通り×置き場6通りの差（%） ----
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for j, B in enumerate(BUFFERS):
        s = grid[grid.buffer == B].diff_pct_of_staggered.values
        ax.scatter(np.full(len(s), j) + np.linspace(-.25, .25, len(s)), s, s=12, color=BLUE, alpha=.7)
    ax.axhline(0, color=ORANGE, lw=1, ls="--")
    ax.text(len(BUFFERS) - .6, max(grid.diff_pct_of_staggered) * .95, "破線より下なら、ずらす方が多い", color=ORANGE, fontsize=8.5, ha="right")
    ax.set_xticks(range(len(BUFFERS))); ax.set_xticklabels([f"{b}個" for b in BUFFERS])
    ax.set_xlabel("置き場の大きさ"); ax.set_ylabel("そろえる方が多く作れた割合（%）")
    ax.set_title("速さの比・突然の停止・点検の長さを変えた27通り（各300本×5日）", fontsize=11)
    save(fig, "a1359_grid.png", SRC)
    out["run_sec"] = round(time.time() - t0, 1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
