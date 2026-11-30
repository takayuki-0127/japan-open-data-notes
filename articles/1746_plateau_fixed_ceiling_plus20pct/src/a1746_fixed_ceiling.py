"""1746 天井を外から決めて当てはめるとき、天井を2割多く置くと、山の月と24か月目の見込みはどれだけずれるのか？
企画79の共通の場（common.py）。場面の種 1746。"""
import json
import numpy as np
import pandas as pd
import common as c

SEED = 1746
MAIN_N = 12                         # 当てはめに使う月（1〜12か月目）
WINDOWS = [8, 10, 12, 14, 16]       # 確かめ：当てはめに使う月の数
K_MAIN = {"少なく置く（160,000）": 160000, "正しく置く（200,000）": 200000, "多く置く（240,000）": 240000}
MULTS = [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6]   # 確かめ：置いた天井÷本当の天井
SRC = "出典：架空の会員制のサービス（企画79の共通の場、作成者が乱数で作成、共通の場 seed 1737、場面 seed 1746）"
TT = np.arange(0, c.MONTHS + 1, dtype=float)


def predict(cum, n_use, K_fixed):
    """当てはめて、山の月（当てはめた線の月ごとの増え方がいちばん大きい月）と24か月目の見込みを返す"""
    r = c.fit_logistic(cum, n_use, K_fixed)
    if r is None:
        return None
    K, k, t0, pinned = r
    N = c.logistic(TT, K, k, t0)
    d = np.diff(N)                   # 1〜60か月目の、当てはめた線の月ごとの増え方（0か月目の値から引く）
    return {"K": K, "k": k, "t0": t0, "pinned": pinned, "peak_month": int(np.argmax(d) + 1),
            "cum24": float(N[24]), "curve": N}


def main():
    chk = c.field_check()
    ex = c.expected_path()
    fd = c.make_field()
    true_ex = {"peak_month": c.peak_index(ex["new"]), "cum24": float(ex["cum"][23])}
    true_fd = {"peak_month": c.peak_index(fd["new"]), "cum24": int(fd["cum"][23])}

    # ---- 式の道：使う月の数 × 置いた天井 ----
    rows = []
    for n in WINDOWS:
        for m in MULTS + [None]:
            K = None if m is None else int(round(m * c.CEIL))
            p = predict(ex["cum"], n, K)
            rows.append({"months_used": n, "K_set_ratio": m if m is not None else "当てはめる",
                         "K": p["K"], "k": p["k"], "t0": p["t0"], "pred_peak_month": p["peak_month"],
                         "peak_shift_months": p["peak_month"] - true_ex["peak_month"],
                         "pred_cum24": p["cum24"], "cum24_err_pct": 100 * (p["cum24"] / true_ex["cum24"] - 1),
                         "pred_cum24_over_K_pct": 100 * p["cum24"] / p["K"]})
    grid = pd.DataFrame(rows)
    grid.to_csv(c.RES / "fits_expected_path.csv", index=False, float_format="%.6f")

    # ---- 場の道（種1737）：12か月分 ----
    field_fits = {}
    for lab, K in list(K_MAIN.items()) + [("天井も当てはめる", None)]:
        p = predict(fd["cum"], MAIN_N, K)
        field_fits[lab] = {"K": p["K"], "k": p["k"], "t0": p["t0"], "pred_peak_month": p["peak_month"],
                           "peak_shift_months": p["peak_month"] - true_fd["peak_month"],
                           "pred_cum24": p["cum24"], "cum24_err_pct": 100 * (p["cum24"] / true_fd["cum24"] - 1)}

    # ---- 1,000回（場面の種1746）：12か月分、3つの天井＋天井も当てはめる。確かめに 8・16か月分の240,000 ----
    runs = c.make_runs(SEED)
    det = []
    plan = [(MAIN_N, lab, K) for lab, K in list(K_MAIN.items()) + [("天井も当てはめる", None)]]
    plan += [(8, "多く置く（240,000）", 240000), (16, "多く置く（240,000）", 240000)]
    for i, r in enumerate(runs):
        tp, tc = c.peak_index(r["new"]), int(r["cum"][23])
        for n, lab, K in plan:
            p = predict(r["cum"], n, K)
            if p is None:
                det.append({"run": i + 1, "months_used": n, "setting": lab, "failed": 1})
                continue
            det.append({"run": i + 1, "months_used": n, "setting": lab, "failed": 0, "pinned": int(p["pinned"]),
                        "true_peak_month": tp, "pred_peak_month": p["peak_month"],
                        "peak_shift_months": p["peak_month"] - tp, "true_cum24": tc,
                        "pred_cum24": p["cum24"], "cum24_err_pct": 100 * (p["cum24"] / tc - 1)})
    det = pd.DataFrame(det)
    det.to_csv(c.RES / "runs_detail.csv", index=False, float_format="%.6f")
    summ = []
    for (n, lab), g in det.groupby(["months_used", "setting"], sort=False):
        ok = g[(g["failed"] == 0) & (g["pinned"] == 0)]
        sh = ok["peak_shift_months"].to_numpy()
        er = ok["cum24_err_pct"].to_numpy()
        summ.append({"months_used": n, "setting": lab, "runs": len(g), "failed": int(g["failed"].sum()),
                     "pinned": int(g["pinned"].fillna(0).sum()),
                     "shift_q10": int(c.quantile_step(sh, .1)), "shift_q50": int(c.quantile_step(sh, .5)),
                     "shift_q90": int(c.quantile_step(sh, .9)),
                     "shift_share_0_pct": 100 * np.mean(sh == 0), "shift_share_plus1_pct": 100 * np.mean(sh == 1),
                     "shift_share_ge2_pct": 100 * np.mean(sh >= 2), "shift_share_le_minus1_pct": 100 * np.mean(sh <= -1),
                     "err_q10": float(c.quantile_step(er, .1)), "err_q50": float(c.quantile_step(er, .5)),
                     "err_q90": float(c.quantile_step(er, .9)), "err_mean": float(er.mean())})
    summ = pd.DataFrame(summ)
    summ.to_csv(c.RES / "runs_summary.csv", index=False, float_format="%.6f")
    true_peaks = det[(det["setting"] == "正しく置く（200,000）") & (det["months_used"] == MAIN_N)]["true_peak_month"]

    # ---- データ ----
    pd.DataFrame({"month": np.arange(1, 61), "expected_new": ex["new"], "expected_ext": ex["ext"],
                  "expected_nb": ex["nb"], "expected_cum": ex["cum"], "field_new": fd["new"],
                  "field_ext": fd["ext"], "field_nb": fd["nb"], "field_cum": fd["cum"]}).to_csv(
        c.DATA / "paths_expected_and_field.csv", index=False, float_format="%.6f")

    def g(n, m):
        return grid[(grid["months_used"] == n) & (grid["K_set_ratio"].astype(str) == str(m))].iloc[0].to_dict()
    out = {
        "field_check": chk,
        "truth_expected_path": true_ex, "truth_field_path": true_fd,
        "main_months_used": MAIN_N,
        "expected_main": {"160000": g(MAIN_N, 0.8), "200000": g(MAIN_N, 1.0), "240000": g(MAIN_N, 1.2),
                          "free_K": g(MAIN_N, "当てはめる")},
        "field_main": field_fits,
        "runs": {"n": len(runs), "seed": SEED, "summary": summ.to_dict("records"),
                 "true_peak_month_counts": {int(k): int(v) for k, v in true_peaks.value_counts().sort_index().items()}},
        "check_scene2_seed1738_8months": None,
    }
    # 確かめ：共通の場の場面2の確かめの値（種1738、8か月分、天井も当てはめる）を自分の作りで出す
    r2 = c.make_runs(1738)
    K2 = [c.fit_logistic(r["cum"], 8)[0] for r in r2]
    out["check_scene2_seed1738_8months"] = {"q10": float(c.quantile_step(K2, .1)), "q50": float(c.quantile_step(K2, .5)),
                                            "q90": float(c.quantile_step(K2, .9)),
                                            "kbrief": {"q10": 57815, "q50": 58902, "q90": 60084}}
    with open(c.RES / "a1746_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)

    # ---- 図 ----
    plt = c.plt
    cols = {"少なく置く（160,000）": c.GREEN, "正しく置く（200,000）": c.BLUE, "多く置く（240,000）": c.ORANGE}
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(np.arange(1, 37), fd["cum"][:36] / 1e4, color=c.INK, lw=2, label="本当の累積（場の道）")
    ax.scatter(np.arange(1, MAIN_N + 1), fd["cum"][:MAIN_N] / 1e4, color=c.INK, s=18, zorder=5, label="当てはめに使った1〜12か月目")
    for lab, K in K_MAIN.items():
        p = predict(fd["cum"], MAIN_N, K)
        ax.plot(TT[1:37], p["curve"][1:37] / 1e4, color=cols[lab], lw=1.6, ls="--", label=f"天井を{lab}")
    ax.axvline(MAIN_N, color=c.GRAY, lw=0.8, ls=":")
    ax.axvline(24, color=c.GRAY, lw=0.8, ls=":")
    ax.set_xlabel("か月目"); ax.set_ylabel("累積の会員（万人）"); ax.set_ylim(0, 25)
    ax.set_title("天井を決めて置くと、24か月目の見込みは置いた天井に寄る")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    c.save(fig, "a1746_fit_curves.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(np.arange(1, 37), fd["new"][:36] / 1e3, color=c.LIGHT, label="本当の新規（場の道）")
    for lab, K in K_MAIN.items():
        p = predict(fd["cum"], MAIN_N, K)
        d = np.diff(p["curve"])[:36]
        ax.plot(np.arange(1, 37), d / 1e3, color=cols[lab], lw=1.6, label=f"{lab}：山 {p['peak_month']}か月目")
    ax.set_xlabel("か月目"); ax.set_ylabel("月の新規（千人）"); ax.set_ylim(0, None)
    ax.set_title(f"当てはめた線の山の月（本当の山は{true_fd['peak_month']}か月目）")
    ax.legend(fontsize=8.5, frameon=False)
    c.save(fig, "a1746_new_peak.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for n, col in zip(WINDOWS, [c.GRAY, c.GREEN, c.BLUE, c.ORANGE, c.INK]):
        gg = grid[(grid["months_used"] == n) & (grid["K_set_ratio"].astype(str) != "当てはめる")]
        xs = [100 * (float(x) - 1) for x in gg["K_set_ratio"]]
        ax.plot(xs, gg["cum24_err_pct"], marker="o", ms=3.5, color=col, lw=1.4, label=f"{n}か月分で当てはめ")
    ax.plot([-40, 60], [-40, 60], color=c.GRAY, lw=0.8, ls=":", label="置いた天井のずれと同じ")
    ax.axhline(0, color=c.GRAY, lw=0.6)
    ax.set_xlabel("置いた天井のずれ（本当の天井200,000人からの%）")
    ax.set_ylabel("24か月目の見込みのずれ（%）")
    ax.set_title("24か月目の見込みのずれは、置いた天井のずれに沿って動く（式の道）")
    ax.legend(fontsize=8.5, frameon=False)
    c.save(fig, "a1746_err_vs_ceiling.png", SRC)


if __name__ == "__main__":
    main()
