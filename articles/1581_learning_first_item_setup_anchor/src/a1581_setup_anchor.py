"""1581 1個目の記録に準備の時間がまざると、1個目を起点にした見込みは100個目をどれだけ外すか（架空のデータ）

架空の工房の1つの持ち場で、同じ木の小物をくり返し作る記録。
本当の n 個目の時間＝60×n^(log2 0.8) 分（作った数が2倍になるごとに8割）。
記録＝本当の時間×exp(平均0・標準偏差0.15の正規の乱数)。1個目の記録にだけ準備の時間 S 分が足される。
最初の10個の記録から、100個目の時間と100個の合計の日数（1日6時間）を見込む。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1581
SRC = "出典：架空の工房の作業の記録（作成者が乱数で作成、seed 1581）"
REPS = 10000
T1, RATE, SIG, K, TARGET, ORDER, DAY_MIN = 60.0, 0.8, 0.15, 10, 100, 100, 360.0
S_BASE = 30.0
METHODS = ["A", "B", "C", "D"]
MNAME = {"A": "A 1個目の記録×決まった率（8割）",
         "B": "B 1個目を起点に、最初の10個で率を当てる",
         "C": "C 最初の10個に直線を当てる（起点を決めない）",
         "D": "D 1個目を除いた2〜10個目に直線を当てる"}


def true_time(n, rate):
    return T1 * n ** np.log2(rate)


def records(rng, reps, rate, sig, setup, k=K):
    n = np.arange(1, k + 1)
    rec = true_time(n, rate)[None, :] * np.exp(sig * rng.standard_normal((reps, k)))
    rec[:, 0] += setup
    return n, rec


def fit_line(x, y):
    """両方の目盛りを対数にした図で直線を当てる（各行ごと）。返り値：切片・傾き"""
    xm = x.mean()
    ym = y.mean(1, keepdims=True)
    b = ((x - xm)[None, :] * (y - ym)).sum(1) / ((x - xm) ** 2).sum()
    a = ym[:, 0] - b * xm
    return a, b


def predict(n, rec, rate_assumed):
    """4つの見込み方。返り値：{方法: (1個目の見込みの時間, 傾き)}"""
    lx, ly = np.log(n), np.log(rec)
    out = {}
    out["A"] = (rec[:, 0], np.full(rec.shape[0], np.log2(rate_assumed)))
    # B：1個目を通る直線（傾きだけ当てる）
    dx, dy = lx[1:], ly[:, 1:] - ly[:, :1]
    bB = (dx[None, :] * dy).sum(1) / (dx ** 2).sum()
    out["B"] = (rec[:, 0], bB)
    a, b = fit_line(lx, ly)
    out["C"] = (np.exp(a), b)
    a, b = fit_line(lx[1:], ly[:, 1:])
    out["D"] = (np.exp(a), b)
    return out


def evaluate(pred, rate):
    nn = np.arange(1, ORDER + 1)
    true100 = true_time(TARGET, rate)
    true_total = true_time(nn, rate).sum()
    res = {}
    for m, (c, b) in pred.items():
        p100 = c * TARGET ** b
        tot = (c[:, None] * nn[None, :] ** b[:, None]).sum(1)
        res[m] = {"ratio100": p100 / true100, "rate": 2 ** b, "days": tot / DAY_MIN,
                  "true_days": true_total / DAY_MIN, "p100": p100, "true100": true100}
    return res


def summ(r):
    q = lambda v, p: float(np.percentile(v, p))
    return {"ratio100_median": q(r["ratio100"], 50), "ratio100_p10": q(r["ratio100"], 10),
            "ratio100_p90": q(r["ratio100"], 90),
            "pred100_median_min": q(r["p100"], 50), "true100_min": float(r["true100"]),
            "rate_median": q(r["rate"], 50), "rate_p10": q(r["rate"], 10), "rate_p90": q(r["rate"], 90),
            "days_median": q(r["days"], 50), "true_days": float(r["true_days"]),
            "days_diff_median": q(r["days"] - r["true_days"], 50),
            "within10pct_100th_pct": 100 * float(np.mean(np.abs(r["ratio100"] - 1) <= 0.1))}


def rnd(x, k=4):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), k)
    return x


def main():
    rng = np.random.default_rng(SEED)
    n, rec_base = records(rng, REPS, RATE, SIG, S_BASE)
    ev = evaluate(predict(n, rec_base, RATE), RATE)
    base = {m: summ(ev[m]) for m in METHODS}

    # 準備の時間ごと（基本の率・振れ）
    rows = []
    for i, s in enumerate([0, 15, 30, 60, 120]):
        _, rec = records(np.random.default_rng(SEED * 10 + i), REPS, RATE, SIG, s)
        e = evaluate(predict(n, rec, RATE), RATE)
        for m in METHODS:
            d = summ(e[m]); d.update({"setup_min": s, "method": MNAME[m]}); rows.append(d)
    by_setup = pd.DataFrame(rows)[["setup_min", "method", "ratio100_median", "ratio100_p10", "ratio100_p90",
                                   "rate_median", "days_median", "true_days", "days_diff_median",
                                   "within10pct_100th_pct"]]
    by_setup.round(4).to_csv(RES / "by_setup.csv", index=False)

    # 確かめ：本当の率・振れ・使う記録の数
    sens = []
    j = 0
    for rate in [0.8, 0.85, 0.9]:
        for sig in [0.15, 0.3]:
            for s in [0, 30, 60]:
                for k in [5, 10, 20]:
                    j += 1
                    nk, rec = records(np.random.default_rng(SEED * 100 + j), REPS, rate, sig, s, k)
                    e = evaluate(predict(nk, rec, rate), rate)
                    for m in METHODS:
                        d = summ(e[m])
                        sens.append({"true_rate": rate, "noise_sd": sig, "setup_min": s, "records_used": k,
                                     "method": m, "ratio100_median": d["ratio100_median"],
                                     "ratio100_p10": d["ratio100_p10"], "ratio100_p90": d["ratio100_p90"],
                                     "rate_median": d["rate_median"], "days_diff_median": d["days_diff_median"]})
    sens_df = pd.DataFrame(sens)
    sens_df.round(4).to_csv(RES / "sensitivity.csv", index=False)
    # 準備の時間がある場合（30・60分）の範囲
    sv = sens_df[sens_df.setup_min > 0]
    sens_range = {m: {"ratio100_median_min": float(sv[sv.method == m].ratio100_median.min()),
                      "ratio100_median_max": float(sv[sv.method == m].ratio100_median.max()),
                      "cases": int((sv.method == m).sum())} for m in METHODS}
    s0 = sens_df[sens_df.setup_min == 0]
    sens_range0 = {m: {"ratio100_median_min": float(s0[s0.method == m].ratio100_median.min()),
                       "ratio100_median_max": float(s0[s0.method == m].ratio100_median.max())} for m in METHODS}
    # B が A より 1 に近い組の数（準備あり）
    piv = sv.pivot_table(index=["true_rate", "noise_sd", "setup_min", "records_used"], columns="method",
                         values="ratio100_median")
    b_closer = int((np.abs(piv["B"] - 1) < np.abs(piv["A"] - 1)).sum())
    b_below = int((piv["B"] < 1).sum())

    main = {"setup": {"first_item_true_min": T1, "true_rate": RATE, "noise_sd": SIG, "records_used": K,
                      "setup_min_base": S_BASE, "target_item": TARGET, "order_items": ORDER,
                      "work_min_per_day": DAY_MIN, "reps": REPS, "seed": SEED},
            "true_100th_min": float(true_time(TARGET, RATE)),
            "true_order_days": float(true_time(np.arange(1, ORDER + 1), RATE).sum() / DAY_MIN),
            "base_setup30": {MNAME[m]: base[m] for m in METHODS},
            "formula_A_ratio_if_no_noise": (T1 + S_BASE) / T1,
            "sensitivity_with_setup_range": {MNAME[m]: sens_range[m] for m in METHODS},
            "sensitivity_no_setup_range": {MNAME[m]: sens_range0[m] for m in METHODS},
            "sensitivity_B_closer_than_A_cases": b_closer, "sensitivity_B_below1_cases": b_below,
            "sensitivity_cases_with_setup": int(len(piv))}
    with open(RES / "a1581_main.json", "w", encoding="utf-8") as f:
        json.dump(rnd(main), f, ensure_ascii=False, indent=1)

    # データ：はじめの50回の記録
    recs = []
    for r in range(50):
        for i in range(K):
            recs.append({"rep": r + 1, "item": i + 1, "true_min": round(float(true_time(i + 1, RATE)), 4),
                         "recorded_min": round(float(rec_base[r, i]), 4),
                         "setup_included_min": S_BASE if i == 0 else 0})
    pd.DataFrame(recs).to_csv(DATA / "records_first50.csv", index=False)

    # 図1：1回分の記録と4つの見込みの線
    r0 = 0
    pr = predict(n, rec_base[r0:r0 + 1], RATE)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xx = np.arange(1, 101)
    ax.plot(xx, true_time(xx, RATE), color=INK, lw=2.2, label="本当の時間")
    cols = {"A": ORANGE, "B": BLUE, "C": GREEN, "D": GRAY}
    for m in METHODS:
        c, b = pr[m]
        ax.plot(xx, c[0] * xx ** b[0], color=cols[m], lw=1.4, ls="--", label=MNAME[m])
    ax.scatter(n, rec_base[r0], color=INK, s=22, zorder=5, label="記録（1個目に準備30分を含む）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.set_yticks([10, 20, 40, 60, 90]); ax.set_yticklabels(["10", "20", "40", "60", "90"])
    ax.set_xlabel("何個目か（対数の目盛り）"); ax.set_ylabel("1個の時間（分、対数の目盛り）")
    ax.set_title("1回分の記録（10個）と、100個目までの見込みの線（例）")
    ax.legend(fontsize=8, loc="lower left")
    save(fig, "a1581_example.png", SRC)

    # 図2：100個目の見込み÷本当（準備30分）
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ys = [base[m]["ratio100_median"] for m in METHODS]
    lo = [base[m]["ratio100_median"] - base[m]["ratio100_p10"] for m in METHODS]
    hi = [base[m]["ratio100_p90"] - base[m]["ratio100_median"] for m in METHODS]
    ax.barh(range(4), ys, color=[cols[m] for m in METHODS], xerr=[lo, hi], capsize=4)
    for i, v in enumerate(ys):
        ax.text(v + hi[i] + 0.03, i, f"{v:.4f}倍", va="center", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.axvline(1, color=INK, lw=1)
    ax.set_yticks(range(4)); ax.set_yticklabels([MNAME[m] for m in METHODS], fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0, max(base[m]["ratio100_p90"] for m in METHODS) * 1.25)
    ax.set_xlabel("100個目の見込みの時間÷本当の時間（中央値、ひげは10〜90%）")
    ax.set_title("1個目に準備30分がまざったとき、100個目の見込み（1万回）")
    save(fig, "a1581_ratio100.png", SRC)

    # 図3：準備の時間ごと
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for m in METHODS:
        d = by_setup[by_setup.method == MNAME[m]]
        ax.plot(d.setup_min, d.ratio100_median, marker="o", color=cols[m], label=MNAME[m])
    ax.axhline(1, color=INK, lw=1)
    ax.set_xticks([0, 15, 30, 60, 120]); ax.set_ylim(0, by_setup.ratio100_median.max() * 1.15)
    ax.set_xlabel("1個目の記録にまざった準備の時間（分）"); ax.set_ylabel("100個目の見込み÷本当（中央値）")
    ax.set_title("準備の時間の長さと、100個目の見込みのずれ（各1万回）")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "a1581_by_setup.png", SRC)


if __name__ == "__main__":
    main()
