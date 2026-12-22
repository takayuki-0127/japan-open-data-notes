"""2666 止まっている割合が同じ1%でも、直すまでの時間が平均2時間で右に長いとき、1年で全体が止まる回数と1回の長さはどう変わるのか？（台の多数決）

企画156の共通の場の作り（make_field）で、3台・1%・直すまで平均120分のまま、直すまでの時間のばらつき係数 c だけを変える。
場は make_field(seed=2666, n=3, cv=c)、c＝0（いつも120分ちょうど）・1（共通の場と同じ形）・2（もっと右に長い）。主な比べは c＝0 と c＝1。
確かめ：共通の場（seed 2661 の M1〜M3、c＝1）、直すまで平均30分（c＝1、同じ1%）、場を作り直す（seed 266601〜266605、c＝0・1・2）。
メモリを抑えるため、全体の止まりは年を2,500年ずつに切って数える（切らずに数えたときと同じ値）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, system_stats, down_frac, formula_down, down_thr,
                    field_check, FIELD_EXPECTED, q_inv, round_half_up, T_YEAR, P_DOWN, REPAIR_MEAN,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2666
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画156の共通の場の作り（3台・1%・直すまで平均120分、乱数 seed 2666）"
THR = down_thr(3)
CVS = (0.0, 1.0, 2.0)
LAB = {0.0: "c＝0（いつも120分）", 1.0: "c＝1（共通の場の形）", 2.0: "c＝2（もっと右に長い）"}
COL = {0.0: GRAY, 1.0: BLUE, 2.0: ORANGE}
R = round_half_up


def sys_chunked(G, chunk=2500):
    """年を chunk 年ずつに切って count_sweep と system_stats を流してまとめる（メモリを抑える。切らずに流したときと同じ値）"""
    years = G["start"].shape[0]
    mins, cnts, lens = [], [], []
    for y0 in range(0, years, chunk):
        sl = slice(y0, min(years, y0 + chunk))
        r = system_stats(count_sweep({**G, "start": G["start"][sl], "end": G["end"][sl]}), THR)
        mins.append(r["minutes"]); cnts.append(r["count"]); lens.append(r["ep_len"])
    minutes = np.concatenate(mins)
    return {"minutes": minutes, "count": np.concatenate(cnts), "ep_len": np.concatenate(lens),
            "frac": minutes.sum() / (years * G["T"])}


def stats(G):
    r = sys_chunked(G)
    m, ep = r["minutes"], r["ep_len"]
    ok = G["end"] > G["start"]
    stops = (ok & (G["start"] > 0)).sum()
    rep = (G["end"] - G["start"])[ok & (G["start"] > 0) & (G["end"] < G["T"])]   # 年の中で始まり終わった直し
    return r, {"min_mean": R(m.mean(), 4), "frac_pct": R(r["frac"] * 100, 6), "count_mean": R(r["count"].mean(), 4),
               "ep_len_mean": R(ep.mean(), 4), "ep_len_med": float(q_inv(ep, .5)), "ep_len_p90": float(q_inv(ep, .9)),
               "ep_len_p99": float(q_inv(ep, .99)), "ep_len_max": float(ep.max()), "ep_len_sd": R(ep.std(), 4),
               "ep_over_120_pct": R((ep > 120).mean() * 100, 2), "ep_over_240_pct": R((ep > 240).mean() * 100, 2),
               "zero_years_pct": R((m == 0).mean() * 100, 2), "min_p50": float(q_inv(m, .5)),
               "min_p90": float(q_inv(m, .9)), "min_p99": float(q_inv(m, .99)), "min_max": float(m.max()),
               "machine_down_frac_pct": [R(x * 100, 4) for x in down_frac(G)],
               "machine_stops_per_year": R(stops / (G["start"].shape[0] * G["start"].shape[1]), 4),
               "repair_len_mean": R(rep.mean(), 4), "repair_len_med": float(q_inv(rep, .5)), "repair_len_p90": float(q_inv(rep, .9))}


def formula(p=P_DOWN, mean=REPAIR_MEAN):
    """式（台が独立、動いている時間がでたらめに止まる形）：
    全体が止まっている割合＝3p²−2p³（直す時間の形によらない）。
    1年の全体の止まりの回数≒T×（ちょうど1台止まっている割合 3p(1−p)²）×（残り2台のどちらかが止まる速さ 2÷MTBF）。
    1回の長さの平均≒割合×T÷回数"""
    mtbf = mean * (1 - p) / p
    fr = formula_down(3, p)
    cnt = T_YEAR * 3 * p * (1 - p) ** 2 * 2 / mtbf
    return {"frac_pct": R(fr * 100, 6), "min_mean": R(fr * T_YEAR, 4), "count_mean": R(cnt, 4), "ep_len_mean": R(fr * T_YEAR / cnt, 4)}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F3 = take(F, range(3))
    del F
    _, common3 = stats(F3)
    del F3

    res, raw = {}, {}
    for c in CVS:
        G = make_field(seed=NO, n=3, cv=c)
        raw[c], res[c] = stats(G)
        del G
    out["main"] = {f"cv{c:g}": res[c] for c in CVS}
    out["formula"] = formula()
    out["formula_mean30"] = formula(mean=30.0)
    m0, m1, m2 = res[0.0], res[1.0], res[2.0]
    out["compare"] = {
        "count_ratio_cv1_over_cv0": R(m1["count_mean"] / m0["count_mean"], 4),
        "count_ratio_cv2_over_cv0": R(m2["count_mean"] / m0["count_mean"], 4),
        "ep_mean_ratio_cv1_over_cv0": R(m1["ep_len_mean"] / m0["ep_len_mean"], 4),
        "ep_mean_ratio_cv2_over_cv0": R(m2["ep_len_mean"] / m0["ep_len_mean"], 4),
        "min_mean_ratio_cv1_over_cv0": R(m1["min_mean"] / m0["min_mean"], 4),
        "min_p99_ratio_cv1_over_cv0": R(m1["min_p99"] / m0["min_p99"], 4),
        "min_p99_ratio_cv2_over_cv0": R(m2["min_p99"] / m0["min_p99"], 4)}
    out["common_field_cv1_seed2661"] = common3
    G = make_field(seed=NO, n=3, mean=30.0)
    _, out["mean30_cv1"] = stats(G)
    del G
    # 確かめ：場を作り直す
    reseed = []
    for sd in [NO * 100 + k for k in range(1, 6)]:
        row = {"seed": sd}
        for c in CVS:
            G = make_field(seed=sd, n=3, cv=c)
            _, s = stats(G)
            del G
            for k in ("count_mean", "ep_len_mean", "ep_len_med", "ep_len_p90", "min_mean", "min_p99"):
                row[f"cv{c:g}_{k}"] = s[k]
        reseed.append(row)
    out["reseed"] = reseed
    out["reseed_range"] = {k: [min(x[k] for x in reseed), max(x[k] for x in reseed)] for k in reseed[0] if k != "seed"}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["count_mean", "ep_len_mean", "ep_len_med", "ep_len_p90", "ep_len_p99", "ep_len_max", "min_mean", "frac_pct",
            "zero_years_pct", "min_p90", "min_p99", "machine_stops_per_year", "repair_len_mean"]
    with open(RES / "by_cv.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case"] + keys)
        for name, s in [("cv0_seed2666", m0), ("cv1_seed2666", m1), ("cv2_seed2666", m2),
                        ("cv1_common_seed2661", common3), ("mean30_cv1_seed2666", out["mean30_cv1"])]:
            w.writerow([name] + [s[k] for k in keys])
    with open(RES / "reseed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(reseed[0].keys()))
        for x in reseed:
            w.writerow(list(x.values()))
    edges = np.arange(0, 1210, 10)
    with open(DATA / "ep_len_hist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["from_min", "to_min"] + [f"cv{c:g}" for c in CVS])
        hs = [np.histogram(np.minimum(raw[c]["ep_len"], edges[-1] - 1), edges)[0] for c in CVS]
        for i in range(len(edges) - 1):
            w.writerow([int(edges[i]), int(edges[i + 1])] + [int(h[i]) for h in hs])
    with open(DATA / "yearly_minutes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year"] + [f"cv{c:g}" for c in CVS])
        for i in range(len(raw[0.0]["minutes"])):
            w.writerow([i + 1] + [int(raw[c]["minutes"][i]) for c in CVS])

    # 図1：回数と1回の長さの平均（ほぼ同じ）
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.9))
    xs = np.arange(3)
    for ax, key, ttl, fmt, fk in ((axs[0], "count_mean", "1年の全体の止まりの回数（平均）", "{:.3f}回", "count_mean"),
                                  (axs[1], "ep_len_mean", "1回の長さの平均（分）", "{:.2f}分", "ep_len_mean")):
        v = [res[c][key] for c in CVS]
        ax.bar(xs, v, color=[COL[c] for c in CVS], width=0.6)
        for i, y in enumerate(v):
            ax.text(i, y * 1.02, fmt.format(y), ha="center", fontsize=9)
        ax.axhline(out["formula"][fk], color=INK, lw=0.8, ls="--")
        ax.text(2.45, out["formula"][fk] * 0.9, "式", fontsize=8.5, ha="right", color=INK)
        ax.set_xticks(xs); ax.set_xticklabels(["c＝0", "c＝1", "c＝2"])
        ax.set_ylim(0, max(v) * 1.2); ax.set_title(ttl, fontsize=11)
    fig.suptitle("直すまでの時間の形を変えても、回数と平均の長さはほぼ同じ（3台・1%）", fontsize=12)
    fig.tight_layout()
    save(fig, f"a{NO}_count_mean_len.png", SRC)

    # 図2：1回の長さの分布（その長さ以上の割合）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for c in CVS:
        e = np.sort(raw[c]["ep_len"])
        xs_ = np.unique(e)
        ys = 1 - np.searchsorted(e, xs_, side="left") / len(e)
        ax.step(xs_, ys * 100, where="post", color=COL[c],
                label=f"{LAB[c]}：中央値{res[c]['ep_len_med']:g}分・90%点{res[c]['ep_len_p90']:g}分")
    ax.set_yscale("log"); ax.set_xlim(0, 800); ax.set_ylim(0.009, 110)
    ax.set_xlabel("全体が止まった1回の長さ（分）"); ax.set_ylabel("その長さ以上の回の割合（%、対数）")
    ax.set_title("全体が止まった1回の長さの散らばり")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, f"a{NO}_ep_len_ccdf.png", SRC)

    # 図3：年ごとの全体が止まった分（悪い年）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for c in CVS:
        m = np.sort(raw[c]["minutes"])
        xs_ = np.unique(m)
        ys = 1 - np.searchsorted(m, xs_, side="left") / len(m)
        ax.step(xs_, ys * 100, where="post", color=COL[c], label=f"{LAB[c]}：99%点{res[c]['min_p99']:g}分")
    ax.set_yscale("log"); ax.set_xlim(0, 1500); ax.set_ylim(0.009, 110)
    ax.axhline(1, color=GRAY, lw=0.6, ls=":")
    ax.set_xlabel("1年に全体が止まった分（分）"); ax.set_ylabel("その分以上止まった年の割合（%、対数）")
    ax.set_title("年ごとの全体が止まった分（1年を10,000回、平均はどれも155〜157分）")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, f"a{NO}_yearly_ccdf.png", SRC)
    print(json.dumps({k: out[k] for k in ("main", "formula", "compare", "mean30_cv1", "reseed_range")}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"])
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
