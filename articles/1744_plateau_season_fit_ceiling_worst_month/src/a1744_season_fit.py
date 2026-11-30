"""1744 季節の山があると、何か月目までのデータで当てはめたときに天井がいちばん外れるのか？
企画79の共通の場（common.py、種1737）＋場面8の季節。場面の乱数は種1744。"""
import json
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SEED = 1744
N_REP = 1000
AMP, SHIFT = 0.15, 3                       # 季節：1＋0.15×sin(2π(t−3)/12)（6・18・30か月目が山）
CUTS = list(range(6, 37))                  # 期待値どおりの道で当てはめる月
CUTS_REP = [10, 13, 16, 18, 20, 24]  # 1,000回で当てはめる月


def scene2_check():
    """共通の場の場面2の確かめ（作成者の手元で種1738、1,000回、8か月目までの天井の10%点57,815・50%点58,902・90%点60,084）。
    自分の作り（種1738の生成器から1本ずつ60か月を続けて1,000本）で数えて残す（合わなくても止めない）"""
    rng = np.random.default_rng(1738)
    K = np.array([c.fit_s(c.sim_path(rng)["cum"][:8])["K"] for _ in range(1000)])
    return {"q10": float(c.qpt(K, 0.1)), "q50": float(c.qpt(K, 0.5)), "q90": float(c.qpt(K, 0.9)),
            "kbrief": {"q10": 57815, "q50": 58902, "q90": 60084}}


def seas(amp=AMP, shift=SHIFT):
    return lambda t: c.season_factor(t, amp, shift)


def fit_k(args):
    cum, m = args
    r = c.fit_s(cum[:m])
    return r["K"], r["status"]


def summary(cuts, k_s, k_n):
    """季節あり・なしの当てはめた天井から、外れの指標を出す"""
    k_s, k_n = np.asarray(k_s), np.asarray(k_n)
    diff = k_s - k_n
    i = int(np.argmax(np.abs(diff)))
    j = int(np.argmax(k_s))

    def stable(k, tol):
        ok = np.abs(k / c.CEIL - 1) <= tol
        for a in range(len(cuts)):
            if ok[a:].all():
                return cuts[a]
        return None
    return {"worst_diff_month": cuts[i], "worst_diff": float(diff[i]),
            "worst_diff_pct_of_ceiling": float(diff[i] / c.CEIL * 100),
            "K_season_at_worst": float(k_s[i]), "K_noseason_at_worst": float(k_n[i]),
            "max_K_season_month": cuts[j], "max_K_season": float(k_s[j]),
            "max_K_season_err_pct": float((k_s[j] / c.CEIL - 1) * 100),
            "K_noseason_at_max_month": float(k_n[j]),
            "K_noseason_err_pct_at_max_month": float((k_n[j] / c.CEIL - 1) * 100),
            "first_over_ceiling_month_season": next((m for m, k in zip(cuts, k_s) if k > c.CEIL), None),
            "stable_2pct_season": stable(k_s, 0.02), "stable_2pct_noseason": stable(k_n, 0.02),
            "stable_5pct_season": stable(k_s, 0.05), "stable_5pct_noseason": stable(k_n, 0.05)}


def main():
    res = {"field_check": c.field_check(), "check_scene2_seed1738_8months": scene2_check()}
    months = np.arange(1, c.N_MONTH + 1)

    # ---- 期待値どおりの道（季節あり・なし） ----
    es, en = c.expected_path(season=seas()), c.expected_path()
    sf = np.array([c.season_factor(t, AMP, SHIFT) for t in months])
    pd.DataFrame({"month": months, "season_factor": sf.round(6), "new_season": es["new"].round(3),
                  "cum_season": es["cum"].round(3), "new_noseason": en["new"].round(3),
                  "cum_noseason": en["cum"].round(3)}).to_csv(c.DATA / "expected_paths.csv", index=False)
    rows = []
    for m in CUTS:
        fs, fn = c.fit_s(es["cum"][:m]), c.fit_s(en["cum"][:m])
        rows.append({"cut_month": m, "K_season": round(fs["K"], 3), "K_noseason": round(fn["K"], 3),
                     "err_season_pct": round((fs["K"] / c.CEIL - 1) * 100, 4),
                     "err_noseason_pct": round((fn["K"] / c.CEIL - 1) * 100, 4),
                     "diff": round(fs["K"] - fn["K"], 3), "status_season": fs["status"], "status_noseason": fn["status"],
                     "season_factor_at_cut": round(float(sf[m - 1]), 6)})
    ex = pd.DataFrame(rows)
    ex.to_csv(c.RES / "expected_fit_by_cut.csv", index=False)
    res["expected"] = {"new_peak_month_season": int(np.argmax(es["new"])) + 1,
                       "new_peak_season": float(es["new"].max()),
                       "new_peak_month_noseason": int(np.argmax(en["new"])) + 1,
                       "cum_m60_season": float(es["cum"][59]),
                       "season_peak_months": [int(t) for t in months if abs(sf[t - 1] - (1 + AMP)) < 1e-9][:3],
                       "season_low_months": [int(t) for t in months if abs(sf[t - 1] - (1 - AMP)) < 1e-9][:3],
                       **summary(CUTS, ex["K_season"].values, ex["K_noseason"].values),
                       "fail_or_upper": int(((ex["status_season"] != "ok") | (ex["status_noseason"] != "ok")).sum())}

    # ---- 置き方を変えた確かめ（期待値どおりの道）：季節の大きさ・山の月 ----
    rob = []
    for amp in (0.05, 0.15, 0.30):
        for shift in (0, 3, 6, 9):
            e = c.expected_path(season=seas(amp, shift))
            ks = [c.fit_s(e["cum"][:m])["K"] for m in CUTS]
            s = summary(CUTS, ks, ex["K_noseason"].values)
            rob.append({"amp": amp, "season_peak_month": shift + 3, "new_peak_month": int(np.argmax(e["new"])) + 1,
                        **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}})
    robdf = pd.DataFrame(rob)
    robdf.to_csv(c.RES / "robust_amp_phase.csv", index=False)
    res["robust"] = rob

    # ---- 1,000回：季節ありの道を1,000本、続けて季節なしの道を1,000本（同じ生成器、1本ずつ1〜60か月目） ----
    rng = np.random.default_rng(SEED)
    ps = [c.sim_path(rng, season=seas())["cum"] for _ in range(N_REP)]
    pn = [c.sim_path(rng)["cum"] for _ in range(N_REP)]
    jobs = [(p, m) for m in CUTS_REP for p in ps] + [(p, m) for m in CUTS_REP for p in pn]
    with Pool(2) as pool:
        out = pool.map(fit_k, jobs, chunksize=200)
    n = N_REP * len(CUTS_REP)
    rrows, reps = [], []
    for side, part in (("season", out[:n]), ("noseason", out[n:])):
        for a, m in enumerate(CUTS_REP):
            seg = part[a * N_REP:(a + 1) * N_REP]
            K = np.array([k for k, s in seg if s == "ok"])
            for r_i, (k, s) in enumerate(seg):
                reps.append({"side": side, "cut_month": m, "rep": r_i + 1, "K": round(k, 3) if s != "fail" else None, "status": s})
            rrows.append({"side": side, "cut_month": m, "n_ok": int(K.size),
                          "n_upper": sum(s == "upper" for _, s in seg), "n_fail": sum(s == "fail" for _, s in seg),
                          "K_q10": float(c.qpt(K, 0.1)), "K_q50": float(c.qpt(K, 0.5)), "K_q90": float(c.qpt(K, 0.9)),
                          "over_ceiling_pct": float((K > c.CEIL).mean() * 100),
                          "within_5pct_pct": float((np.abs(K / c.CEIL - 1) <= 0.05).mean() * 100)})
    rdf = pd.DataFrame(rrows)
    rdf.to_csv(c.RES / "rep1000_by_cut.csv", index=False)
    pd.DataFrame(reps).to_csv(c.RES / "rep1000_fits.csv", index=False)
    piv = rdf.pivot(index="cut_month", columns="side", values="K_q50")
    res["rep1000"] = {"cuts": CUTS_REP, "table": rrows,
                      **{f"median_diff_m{m}": float(piv.loc[m, "season"] - piv.loc[m, "noseason"]) for m in CUTS_REP}}
    md = {m: abs(piv.loc[m, "season"] - piv.loc[m, "noseason"]) for m in CUTS_REP}
    res["rep1000"]["worst_median_diff_month"] = int(max(md, key=md.get))

    with open(c.RES / "a1744_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)

    src = "出典：架空の会員制のサービス（企画79の共通の場、作成者が乱数で作成、共通の場 seed 1737、場面 seed 1744）"
    # ---- 図1：新規（季節あり・なし、期待値どおり） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(months[:36], en["new"][:36], color=c.GRAY, lw=2, label="季節なし")
    ax.plot(months[:36], es["new"][:36], color=c.BLUE, lw=2, label="季節あり（6・18・30か月目が山、±15%）")
    for t in (6, 18, 30):
        ax.axvline(t, color=c.LIGHT, lw=0.8, ls=":")
    ax.set_ylim(0, max(es["new"].max(), en["new"].max()) * 1.1); ax.set_xlim(0, 37)
    ax.set_xlabel("か月目"); ax.set_ylabel("新規（人）")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("季節の山があると、新規の山はゆがむ（期待値どおりの道）")
    ax.legend(fontsize=9, frameon=False)
    c.save(fig, "a1744_new_by_month.png", src)

    # ---- 図2：何か月目までで当てはめたかと、当てはめた天井 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axhline(c.CEIL, color=c.INK, lw=0.8, ls="--")
    ax.text(6, c.CEIL * 1.015, "本当の天井 200,000人", fontsize=9)
    ax.plot(ex["cut_month"], ex["K_noseason"], color=c.GRAY, lw=2, marker="o", ms=3, label="季節なし（期待値どおり）")
    ax.plot(ex["cut_month"], ex["K_season"], color=c.BLUE, lw=2, marker="o", ms=3, label="季節あり（期待値どおり）")
    for side, col, dx in (("noseason", c.GRAY, -0.18), ("season", c.BLUE, 0.18)):
        s = rdf[rdf["side"] == side]
        ax.vlines(s["cut_month"] + dx, s["K_q10"], s["K_q90"], color=col, lw=3, alpha=0.6)
        ax.scatter(s["cut_month"] + dx, s["K_q50"], color=col, marker="_", s=120, zorder=4)
    ax.plot([], [], color=c.INK, lw=3, alpha=0.5, label="1,000回の10%点〜90%点（幅が狭く線に重なる）")
    w = res["expected"]["worst_diff_month"]
    ax.annotate(f"{w}か月目まで：季節ありは{ex.loc[ex.cut_month == w, 'K_season'].iloc[0]:,.0f}人、\n季節なしは{ex.loc[ex.cut_month == w, 'K_noseason'].iloc[0]:,.0f}人",
                (w, ex.loc[ex.cut_month == w, "K_season"].iloc[0]), xytext=(w + 3.5, 60000), fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=c.INK, lw=0.6))
    ax.set_ylim(0, 240000); ax.set_xlim(5, 37)
    ax.set_xlabel("当てはめに使ったデータ（1か月目から何か月目まで）"); ax.set_ylabel("当てはめた天井（人）")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("何か月目までのデータで当てはめたかと、当てはめた天井")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    c.save(fig, "a1744_fit_by_cut.png", src)

    # ---- 図3：季節の山の月を変えたときの、差がいちばん大きい月と差 ----
    sub = robdf[robdf["amp"] == AMP]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    lab = [f"山 {p}・{p + 12}か月目\n→ {w}か月目まで" for p, w in zip(sub["season_peak_month"], sub["worst_diff_month"])]
    vals = sub["worst_diff"].values
    cols = [c.BLUE if p == SHIFT + 3 else c.LIGHT for p in sub["season_peak_month"]]
    ax.bar(range(len(vals)), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + (2500 if v >= 0 else -2500), f"{v:+,.0f}人", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=c.INK, lw=0.8)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(lab, fontsize=8.5)
    lim = np.abs(vals).max() * 1.3
    ax.set_ylim(-lim, lim * 0.5 if vals.max() <= 0 else lim)
    ax.set_ylabel("季節ありの天井 − 季節なしの天井（人）")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("季節の山の月を変えると、差がいちばん大きい月も動く（±15%、期待値どおり）", fontsize=11)
    c.save(fig, "a1744_worst_by_phase.png", src)


if __name__ == "__main__":
    main()
