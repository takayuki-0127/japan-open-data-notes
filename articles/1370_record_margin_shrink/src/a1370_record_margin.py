"""1370 記録の伸び幅（前の記録をどれだけ超えたか）は、回を追うとどれだけ小さくなり、小さな伸び幅は力が頭打ちになった印と読めるのか？（架空のデータ）

作成者が置いた架空の工場の月の生産量（240か月＝20年。季節の動きは置かない）。平均1万個、月ごとの振れ（標準偏差）400個。
「記録」＝それまでのどの月よりも多い月（1か月目は記録に数えるが伸び幅はない）。伸び幅＝その月の量−それまでの最高。
A：力が同じ（毎月同じ分布）。振れの形3通り（正規・指数の形（ある値を超えた分の平均がどこでも同じ）・対数をとると正規の右に長い形）で、
   記録の回目ごと・月の区切りごとの伸び幅の平均。式の照らし：正規では、前の記録の高さから出した「超えた分の平均」の式、指数の形では伸び幅の平均＝振れ（式どおり）。
B：力の動き3通り（同じ・伸び続ける（毎月 振れ×0.01）・121か月目から止まる）で、181〜240か月目の記録の伸び幅を比べ、
   「最後の記録の伸び幅が小さい（振れ×0.1 未満）なら頭打ち」と読んだときに、どの動きで何割がそう読まれるかを数える。
確かめ：伸びの大きさ4通り（振れ×0.002〜0.02/月）×振れの形3通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1370
SRC = "架空の工場の月の生産量（作成者が置いた力の動きと振れからの乱数、seed 1370）"
MEAN, SD = 10000.0, 400.0
T = 240
N_RUN = 100_000
N_GRID = 20_000
SHAPES = {"normal": "正規", "expo": "指数の形", "logn": "右に長い（対数で正規）"}
WIN = (180, 240)  # 181〜240か月目（0始まりの添字）
SMALL = 0.1
THRESH = [0.05, 0.1, 0.2, 0.5]


def r(x, d=2):
    return round(float(x), d)


def noise(rng, shape, size):
    if shape == "normal":
        return rng.standard_normal(size)
    if shape == "expo":
        return rng.exponential(1.0, size) - 1.0
    if shape == "logn":
        s = 0.8
        z = rng.standard_normal(size)
        return (np.exp(s * z) - np.exp(s * s / 2)) / np.sqrt((np.exp(s * s) - 1) * np.exp(s * s))
    raise ValueError(shape)


def level(kind, c, n=T):
    t = np.arange(n, dtype=float)
    if kind == "flat":
        return np.zeros(n)
    if kind == "grow":
        return c * t
    if kind == "stop":
        return c * np.minimum(t, 120)
    raise ValueError(kind)


def rec_info(x):
    """記録の目印・伸び幅（それまでの最高を超えた分）・回目"""
    pm = np.maximum.accumulate(x, axis=1)
    prev = np.empty_like(x)
    prev[:, 0] = -np.inf
    prev[:, 1:] = pm[:, :-1]
    rec = x > prev
    inc = np.where(rec, x - prev, np.nan)
    inc[:, 0] = np.nan
    order = np.cumsum(rec, axis=1)
    return rec, inc, order, prev


def last_in_window(rec, inc):
    w = rec[:, WIN[0]:WIN[1]]
    has = w.any(axis=1)
    idx = WIN[1] - 1 - np.argmax(w[:, ::-1], axis=1)
    last = np.where(has, inc[np.arange(len(inc)), idx], np.nan)
    return has, last


def main():
    t0 = time.time()
    out = {"setting": {"mean": MEAN, "sd": SD, "months": T, "runs": N_RUN, "small_rule_sd": SMALL,
                       "window_months": [WIN[0] + 1, WIN[1]]}}

    # A：力が同じ。記録の回目ごと・月の区切りごと
    rows_k, rows_w, checks = [], [], {}
    rng = np.random.default_rng([SEED, 1])
    keep = {}
    for shape in SHAPES:
        e = noise(rng, shape, (N_RUN, T))
        rec, inc, order, prev = rec_info(e)
        keep[shape] = (rec, inc, order)
        for k in range(2, 9):
            m = (order == k) & rec
            v = inc[m]
            rows_k.append({"shape": shape, "record_no": k, "n": int(m.sum()), "inc_mean_sd": r(v.mean(), 3),
                           "inc_mean_units": r(v.mean() * SD, 0), "inc_median_sd": r(np.median(v), 3),
                           "small_pct": r((v < SMALL).mean() * 100)})
        for a, b in [(1, 12), (12, 60), (60, 120), (120, 240)]:
            v = inc[:, a:b][rec[:, a:b]]
            rows_w.append({"shape": shape, "months": f"{a + 1}-{b}", "n_per_run": r(rec[:, a:b].sum() / N_RUN, 3),
                           "inc_mean_sd": r(v.mean(), 3), "inc_mean_units": r(v.mean() * SD, 0),
                           "inc_median_sd": r(np.median(v), 3), "small_pct": r((v < SMALL).mean() * 100)})
        cnt = rec.sum(axis=1)
        checks[f"{shape}_records_mean"] = r(cnt.mean(), 3)
        if shape == "normal":
            # 正規：前の記録 m を超えたときの超えた分の平均＝φ(m)/(1−Φ(m))−m を、実際の記録ごとに足し上げて照らす
            mm = rec.copy()
            mm[:, 0] = False
            pv = prev[mm]
            expect = np.exp(-pv * pv / 2) / np.sqrt(2 * np.pi) / (1 - ndtr(pv)) - pv
            checks["normal_inc_mean_sim_sd"] = r(inc[mm].mean(), 4)
            checks["normal_inc_mean_formula_sd"] = r(expect.mean(), 4)
        if shape == "expo":
            checks["expo_inc_mean_sim_sd"] = r(np.nanmean(inc), 4)
            checks["expo_inc_mean_formula_sd"] = 1.0
    out["harmonic_240"] = r(sum(1 / t for t in range(1, T + 1)), 3)
    k_df = pd.DataFrame(rows_k)
    w_df = pd.DataFrame(rows_w)
    k_df.to_csv(RES / "flat_by_record_no.csv", index=False)
    w_df.to_csv(RES / "flat_by_months.csv", index=False)
    out["checks"] = checks

    # B：力の動き3通り（正規、伸び 振れ×0.01/月）
    C_BASE = 0.01
    rng_b = np.random.default_rng([SEED, 2])
    e = rng_b.standard_normal((N_RUN, T))
    rows_b, rows_bk, rows_th = [], [], []
    kinds = {"flat": "力が同じ", "grow": "伸び続ける", "stop": "121か月目から止まる"}
    for kind in kinds:
        x = level(kind, C_BASE) + e
        rec, inc, order, prev = rec_info(x)
        has, last = last_in_window(rec, inc)
        w = inc[:, WIN[0]:WIN[1]][rec[:, WIN[0]:WIN[1]]]
        rows_b.append({"kind": kind, "records_all_mean": r(rec.sum(axis=1).mean()),
                       "records_window_mean": r(rec[:, WIN[0]:WIN[1]].sum(axis=1).mean(), 3),
                       "any_record_window_pct": r(has.mean() * 100),
                       "window_inc_mean_sd": r(w.mean(), 3), "window_inc_mean_units": r(w.mean() * SD, 0), "window_inc_median_sd": r(np.median(w), 3),
                       "last_inc_median_sd": r(np.nanmedian(last), 3),
                       "last_small_pct_of_with_record": r((last[has] < SMALL).mean() * 100),
                       "last_small_pct_of_all": r((last[has] < SMALL).sum() / N_RUN * 100),
                       "no_record_window_pct": r((~has).mean() * 100)})
        for th in THRESH:
            rows_th.append({"kind": kind, "threshold_sd": th, "threshold_units": r(th * SD, 0),
                            "last_small_pct_of_with_record": r((last[has] < th).mean() * 100)})
        for k in range(2, 13):
            m = (order == k) & rec
            v = inc[m]
            rows_bk.append({"kind": kind, "record_no": k, "n": int(m.sum()),
                            "inc_mean_sd": r(v.mean(), 3) if len(v) else None,
                            "inc_mean_units": r(v.mean() * SD, 0) if len(v) else None})
        if kind == "grow":
            gx = x
    b_df = pd.DataFrame(rows_b)
    b_df.to_csv(RES / "trend_kinds.csv", index=False)
    th_df = pd.DataFrame(rows_th)
    th_df.to_csv(RES / "threshold.csv", index=False)
    bk_df = pd.DataFrame(rows_bk)
    bk_df.to_csv(RES / "trend_by_record_no.csv", index=False)
    out["trend_kinds"] = rows_b
    piv = th_df.pivot(index="threshold_units", columns="kind", values="last_small_pct_of_with_record")
    out["stop_minus_grow_small_pct_by_threshold_units"] = {f"{int(k)}": r(v) for k, v in (piv["stop"] - piv["grow"]).items()}

    # 確かめ：伸びの大きさ×振れの形
    grid = []
    rng_g = np.random.default_rng([SEED, 3])
    for shape in SHAPES:
        eg = noise(rng_g, shape, (N_GRID, T))
        for c in [0.002, 0.005, 0.01, 0.02]:
            row = {"shape": shape, "trend_sd_per_month": c}
            for kind in kinds:
                rec, inc, order, prev = rec_info(level(kind, c) + eg)
                has, last = last_in_window(rec, inc)
                w = inc[:, WIN[0]:WIN[1]][rec[:, WIN[0]:WIN[1]]]
                row[f"{kind}_any_record_pct"] = r(has.mean() * 100)
                row[f"{kind}_inc_median_sd"] = r(np.median(w), 3) if len(w) else None
                row[f"{kind}_last_small_pct"] = r((last[has] < SMALL).mean() * 100) if has.any() else None
            grid.append(row)
    g_df = pd.DataFrame(grid)
    g_df.to_csv(RES / "grid.csv", index=False)
    gs = {}
    for kind in kinds:
        col = g_df[f"{kind}_last_small_pct"].dropna()
        gs[f"{kind}_last_small_pct"] = [r(col.min()), r(col.max())]
        gs[f"{kind}_any_record_pct"] = [r(g_df[f"{kind}_any_record_pct"].min()), r(g_df[f"{kind}_any_record_pct"].max())]
    gs["grow_minus_stop_last_small"] = [r((g_df.grow_last_small_pct - g_df.stop_last_small_pct).min()),
                                        r((g_df.grow_last_small_pct - g_df.stop_last_small_pct).max())]
    gs["grow_small_ge_stop_small_cases"] = int((g_df.grow_last_small_pct >= g_df.stop_last_small_pct).sum())
    gs["grow_any_gt_stop_any_cases"] = int((g_df.grow_any_record_pct > g_df.stop_any_record_pct).sum())
    gs["cases"] = len(g_df)
    out["grid_summary"] = gs

    # データ：1回分（伸び続ける・止まる）の記録の月
    one = []
    for kind in ["grow", "stop"]:
        x = level(kind, C_BASE) + e[0]
        rec, inc, order, prev = rec_info(x[None])
        for t in np.where(rec[0])[0]:
            one.append({"kind": kind, "month": int(t + 1), "units": r(MEAN + SD * x[t], 0),
                        "record_no": int(order[0, t]), "inc_units": None if t == 0 else r(inc[0, t] * SD, 0)})
    pd.DataFrame(one).to_csv(DATA / "one_run_records.csv", index=False)

    # 図1：力が同じとき、回目ごとの伸び幅
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    cols = {"normal": BLUE, "expo": GRAY, "logn": ORANGE}
    for i, shape in enumerate(SHAPES):
        d = k_df[k_df["shape"] == shape]
        ax.bar(d.record_no + (i - 1) * 0.27, d.inc_mean_units, width=0.27, color=cols[shape], label=SHAPES[shape])
    ax.set_xlabel("何回目の記録か")
    ax.set_ylabel("前の記録を超えた分の平均（個）")
    ax.set_xticks(range(2, 9), [f"{k}回目" for k in range(2, 9)])
    ax.legend(frameon=False, fontsize=9)
    nd = k_df[k_df["shape"] == "normal"]
    ax.set_title(f"力が同じでも、伸び幅は正規の形で{nd.inc_mean_units.iloc[0]:g}個から{nd.inc_mean_units.iloc[-1]:g}個に縮んだ\n（指数の形ではほぼ変わらず、右に長い形では広がった）", fontsize=12)
    save(fig, "a1370_flat_by_record_no.png", SRC + "。毎月同じ分布、10万回。振れは400個")

    # 図2：3つの力の動きで、181〜240か月目の最後の記録の伸び幅が小さい割合と、記録が出た割合
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0))
    lab = [kinds[k] for k in kinds]
    ax = axes[0]
    ax.bar(lab, b_df.any_record_window_pct, color=[GRAY, BLUE, ORANGE])
    for i, v in enumerate(b_df.any_record_window_pct):
        ax.text(i, v + 1.5, f"{v:g}%", ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("割合（%）")
    ax.set_title("181〜240か月目に記録が出た", fontsize=11)
    ax.tick_params(axis="x", labelsize=8.5)
    ax = axes[1]
    ax.bar(lab, b_df.last_small_pct_of_with_record, color=[GRAY, BLUE, ORANGE])
    for i, v in enumerate(b_df.last_small_pct_of_with_record):
        ax.text(i, v + 1, f"{v:g}%", ha="center", fontsize=9)
    ax.set_ylim(0, max(b_df.last_small_pct_of_with_record) * 1.4)
    ax.set_title("そのうち最後の伸び幅が40個未満", fontsize=11)
    ax.tick_params(axis="x", labelsize=8.5)
    fig.suptitle("最後の伸び幅が小さい割合より、記録が出たかどうかのほうが大きく分かれた", fontsize=13)
    fig.tight_layout()
    save(fig, "a1370_plateau_rule.png", SRC + "。正規の振れ400個、伸びは毎月4個、各10万回")

    # 図3：伸び続けるときの回目ごとの伸び幅
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for kind, c in zip(kinds, [GRAY, BLUE, ORANGE]):
        d = bk_df[(bk_df.kind == kind) & (bk_df.n >= 1000)]
        ax.plot(d.record_no, d.inc_mean_units, "o-", color=c, ms=4, label=kinds[kind])
    ax.set_xlabel("何回目の記録か（1,000回以上出た回目まで）")
    ax.set_ylabel("前の記録を超えた分の平均（個）")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("伸び続けていても、伸び幅は回を追って縮んだ")
    save(fig, "a1370_trend_by_record_no.png", SRC + "。正規の振れ400個、伸びは毎月4個、各10万回")

    json.dump(out, open(RES / "a1370_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
