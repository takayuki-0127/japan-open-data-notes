"""2657 外れない投稿の通報の割合が投稿ごとに0.001〜0.1%と散らばると、どれも0.01%と置いた見込みより、
誤って隠す数は何倍になるのか？（通報の数）

企画155の共通の場（場の種2649）。外れない投稿の通報の割合を 10^(−5＋2×u9)（u9 は場の④）に散らばらせ、
外れる投稿は0.5% のまま、通報を np.random.default_rng(2657) で引き直す。比べは共通の場（どれも0.01%）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_reports, hide_count, tally, field_check, FIELD_EXPECTED, round_half_up, q_inv,
                    P_BAD, P_GOOD, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2657
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画155の共通の場（乱数 seed 2649、通報の引き直しは seed {NO}）"
LINES = (3, 10, 30)
BANDS = [("〜1,000回", 0, 1_000), ("1,000〜1万回", 1_000, 10_000), ("1万〜10万回", 10_000, 100_000), ("10万回超", 100_000, 10**7)]


def r4(x):
    return round_half_up(x, 4)


def tail_ge(V, p, n):
    """二項（V 回、割合 p）で n 件以上になる割合（式）。P(k+1)=P(k)×(V−k)/(k+1)×p/(1−p) で足す"""
    V = np.asarray(V, float); p = np.asarray(p, float)
    pk = np.exp(V * np.log1p(-p))
    cdf = pk.copy()
    for k in range(n - 1):
        pk = pk * (V - k) / (k + 1) * p / (1 - p)
        cdf += pk
    return np.clip(1 - cdf, 0, 1)


def spread_p(u9):
    return 10 ** (-5 + 2 * u9)


def run_field(F, rng_seed=NO, lines=LINES):
    """散らばりあり・どれも0.01%（同じ種で引き直し）・共通の場の通報 の3つで隠す数を数える"""
    V, bad = F["V"], F["bad"]
    pg = spread_p(F["u9"])
    p9 = np.where(bad, P_BAD, pg)
    R9 = make_reports(V, p9, np.random.default_rng(rng_seed))
    Rc = make_reports(V, F["p"], np.random.default_rng(rng_seed))
    out = {}
    for n in lines:
        a = tally(F, hide_count(F, n, R9)[0]); c0 = tally(F, hide_count(F, n)[0]); c1 = tally(F, hide_count(F, n, Rc)[0])
        out[n] = {"spread": a, "const_field": c0, "const_same_seed": c1}
    return out, pg, p9, R9, Rc


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    V, bad = F["V"], F["bad"]
    good = ~bad
    res, pg, p9, R9, Rc = run_field(F, lines=tuple(range(1, 31)))

    # 散らばりの形
    pgg = pg[good]
    out["spread_shape"] = {
        "good_posts": int(good.sum()),
        "p_min_pct": r4(pgg.min() * 100), "p_max_pct": r4(pgg.max() * 100),
        "p_median_pct": r4(np.median(pgg) * 100), "p_mean_pct": r4(pgg.mean() * 100),
        "p_q10_pct": r4(q_inv(pgg, 0.1) * 100), "p_q90_pct": r4(q_inv(pgg, 0.9) * 100),
        "share_above_001pct": r4((pgg > P_GOOD).mean() * 100),
        "reports_good_spread": int(R9["K"][good].sum()), "reports_good_const_field": int(F["R"]["K"][good].sum()),
        "reports_good_const_same_seed": int(Rc["K"][good].sum()),
        "reports_bad_spread": int(R9["K"][bad].sum()),
    }

    # 主な比べ（線3・10・30件）
    main_rows = []
    m = {}
    for n in LINES:
        a, c0, c1 = res[n]["spread"], res[n]["const_field"], res[n]["const_same_seed"]
        # 式の見込み（誤って隠す数の期待値）
        e_const = float(tail_ge(V[good], P_GOOD, n).sum())
        e_spread = float(tail_ge(V[good], pg[good], n).sum())
        row = {
            "line": n,
            "false_spread": a["false_hide"], "false_const_field": c0["false_hide"], "false_const_same_seed": c1["false_hide"],
            "ratio_vs_field": r4(a["false_hide"] / c0["false_hide"]),
            "ratio_vs_same_seed": r4(a["false_hide"] / c1["false_hide"]),
            "miss_spread": a["miss"], "miss_const_field": c0["miss"], "miss_const_same_seed": c1["miss"],
            "prec_spread_pct": r4(a["prec_pct"]), "prec_const_field_pct": r4(c0["prec_pct"]),
            "formula_false_const": r4(e_const), "formula_false_spread": r4(e_spread),
            "formula_ratio": r4(e_spread / e_const),
        }
        m[f"line{n}"] = row; main_rows.append(row)
    out["main"] = m

    # 見られる数の帯ごと（線3件）
    h_sp = hide_count(F, 3, R9)[0]; h_c = hide_count(F, 3)[0]
    band_rows = []
    for name, lo, hi in BANDS:
        mm = good & (V > lo) & (V <= hi) if lo else good & (V <= hi)
        band_rows.append({"band": name, "good_posts": int(mm.sum()),
                          "false_const_field": int((h_c & mm).sum()), "false_spread": int((h_sp & mm).sum()),
                          "rate_const_pct": r4((h_c & mm).sum() / mm.sum() * 100),
                          "rate_spread_pct": r4((h_sp & mm).sum() / mm.sum() * 100)})
    out["by_view_band_line3"] = band_rows

    # 平均を0.01% にそろえた散らばり（決めた所：形はそのまま、全体を mean で割って0.01% 倍）
    scale = P_GOOD / pgg.mean()
    pg_m = pg * scale
    Rm = make_reports(V, np.where(bad, P_BAD, pg_m), np.random.default_rng(NO))
    # 散らばりなしで平均だけ0.0214% にした場合（どれも平均の値）
    Rh = make_reports(V, np.where(bad, P_BAD, pgg.mean()), np.random.default_rng(NO))
    split_rows = []
    for n in LINES:
        hm = hide_count(F, n, Rm)[0] & good
        fm = tally(F, hide_count(F, n, Rm)[0])["false_hide"]
        fh = tally(F, hide_count(F, n, Rh)[0])["false_hide"]
        c1 = res[n]["const_same_seed"]["false_hide"]; a = res[n]["spread"]["false_hide"]
        split_rows.append({"line": n, "const_001": c1, "const_mean_0214": fh, "spread_mean_001": fm, "spread": a,
                           "ratio_const_mean_0214": r4(fh / c1), "ratio_spread_mean_001": r4(fm / c1), "ratio_spread": r4(a / c1),
                           "formula_const_mean_0214": r4(float(tail_ge(V[good], pgg.mean(), n).sum())),
                           "formula_spread_mean_001": r4(float(tail_ge(V[good], pg_m[good], n).sum())),
                           "spread_mean_001_hidden_p_median_pct": r4(float(np.median(pg_m[hm])) * 100) if hm.any() else None,
                           "spread_mean_001_hidden_V_median": float(np.median(V[hm])) if hm.any() else None})
    out["mean_vs_spread"] = {"scale": r4(scale), "p_mean_matched_median_pct": r4(np.median(pg_m[good]) * 100),
                             "p_mean_matched_max_pct": r4(pg_m[good].max() * 100), "rows": split_rows}

    # 場を作り直す（make_field(seed=2657×100＋k)、通報の引き直しは seed 2657）
    ref_rows = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        rk = run_field(Fk)[0]
        ref_rows.append({"seed": NO * 100 + k,
                         **{f"ratio_line{n}": r4(rk[n]["spread"]["false_hide"] / rk[n]["const_field"]["false_hide"]) for n in LINES},
                         **{f"false_spread_line{n}": rk[n]["spread"]["false_hide"] for n in LINES},
                         **{f"false_const_line{n}": rk[n]["const_field"]["false_hide"] for n in LINES}})
    out["refield"] = ref_rows
    out["refield_range"] = {f"ratio_line{n}": [min(x[f"ratio_line{n}"] for x in ref_rows), max(x[f"ratio_line{n}"] for x in ref_rows)]
                            for n in LINES}

    # 線1〜30件の表
    curve = []
    for n in range(1, 31):
        a, c0, c1 = res[n]["spread"], res[n]["const_field"], res[n]["const_same_seed"]
        curve.append({"line": n, "false_spread": a["false_hide"], "false_const_field": c0["false_hide"],
                      "false_const_same_seed": c1["false_hide"], "ratio_vs_field": r4(a["false_hide"] / c0["false_hide"]),
                      "miss_spread": a["miss"], "miss_const_field": c0["miss"]})

    # 書き出し
    def wcsv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    wcsv(RES / "by_line.csv", main_rows)
    wcsv(RES / "by_view_band.csv", band_rows)
    wcsv(RES / "mean_vs_spread.csv", split_rows)
    wcsv(RES / "refield.csv", ref_rows)
    wcsv(DATA / "curve_line1_30.csv", curve)
    # 通報の割合の分布（図3のもと）：log10 p の幅0.1ごとの外れない投稿の数
    edges = np.round(np.arange(-5.0, -2.95, 0.1), 1)
    cnt = np.histogram(np.log10(pgg), bins=edges)[0]
    wcsv(DATA / "p_hist.csv", [{"log10p_from": float(edges[i]), "log10p_to": float(edges[i + 1]), "good_posts": int(cnt[i])}
                               for i in range(len(cnt))])

    # 図1：線1〜30件の誤って隠す数（散らばり・どれも0.01%）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = [c["line"] for c in curve]
    ax.plot(xs, [c["false_const_field"] for c in curve], color=BLUE, marker="o", ms=3.5, label="どれも0.01%（共通の場）")
    ax.plot(xs, [c["false_spread"] for c in curve], color=ORANGE, marker="o", ms=3.5, label="0.001〜0.1% に散らばる")
    ax.set_yscale("log")
    for n in LINES:
        c = curve[n - 1]
        ax.annotate(f"{c['ratio_vs_field']:.3f}倍", (n, c["false_spread"]), textcoords="offset points", xytext=(4, 8),
                    fontsize=9, color=ORANGE)
    ax.set_xlabel("隠す線（通報の件数）"); ax.set_ylabel("誤って隠した数（件、対数の目盛り）")
    ax.set_title("散らばると、線を上げるほど誤って隠す数の比が大きくなる")
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"a{NO}_false_by_line.png", SRC + "。もとの数は data/curve_line1_30.csv")

    # 図2：平均の効き目と散らばりの効き目（同じ種2657 のどれも0.01% を1とした比）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.25; x = np.arange(len(LINES))
    ax.bar(x - w, [rw["ratio_const_mean_0214"] for rw in split_rows], w, color=LIGHT, label="散らばりなし・どれも平均の0.0214%")
    ax.bar(x, [rw["ratio_spread_mean_001"] for rw in split_rows], w, color=GREEN, label="散らばり・平均を0.01% にそろえる")
    ax.bar(x + w, [rw["ratio_spread"] for rw in split_rows], w, color=ORANGE, label="散らばり（0.001〜0.1%、平均0.0214%）")
    for i, rw in enumerate(split_rows):
        for dx, key in ((-w, "ratio_const_mean_0214"), (0, "ratio_spread_mean_001"), (w, "ratio_spread")):
            ax.text(i + dx, rw[key] + 0.08, f"{rw[key]:.2f}", ha="center", fontsize=8.5)
    ax.axhline(1, color=GRAY, lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([f"線{n}件" for n in LINES])
    ax.set_ylabel("誤って隠した数の比\n（同じ種で引いたどれも0.01% を1）"); ax.set_ylim(0, max(rw["ratio_spread"] for rw in split_rows) * 1.2)
    ax.set_title("平均の違いと散らばりそのものの効き目")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, f"a{NO}_mean_vs_spread.png", SRC + "。通報はどれも seed 2657 で引き直した")

    # 図3：見られる数の帯ごとの、誤って隠された割合（線3件）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(band_rows)); w = 0.36
    ax.bar(x - w / 2, [b["rate_const_pct"] for b in band_rows], w, color=BLUE, label="どれも0.01%（共通の場）")
    ax.bar(x + w / 2, [b["rate_spread_pct"] for b in band_rows], w, color=ORANGE, label="0.001〜0.1% に散らばる")
    for i, b in enumerate(band_rows):
        ax.text(i - w / 2, b["rate_const_pct"] + 1.5, f"{b['rate_const_pct']:.1f}%", ha="center", fontsize=8.5)
        ax.text(i + w / 2, b["rate_spread_pct"] + 1.5, f"{b['rate_spread_pct']:.1f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([b["band"] for b in band_rows])
    ax.set_xlabel("見られる数の帯"); ax.set_ylabel("外れない投稿のうち誤って隠された割合（%）"); ax.set_ylim(0, 112)
    ax.set_title("線3件：散らばると、1,000〜1万回の帯で誤って隠す割合が増える")
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_by_view_band.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
