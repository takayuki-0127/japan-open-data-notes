"""1745 早い層と遅い層の2段の波があると、1段目のデータで当てはめた天井は本当の何割になるのか？
企画79の共通の場（common.py、種1737）＋場面9の2つの層。場面の乱数は種1745。"""
import json
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SEED = 1745
N_REP = 1000
EARLY = {"ceil": 120_000, "p_out": 0.01, "p_nei": 0.35}
LATE = {"ceil": 80_000, "p_out": 0.005, "p_nei": 0.20, "start": 18}
TRUE_TOTAL = EARLY["ceil"] + LATE["ceil"]
FIRST_CUT = LATE["start"] - 1              # 1段目のデータ：遅い層が始まる前の月まで（17か月目まで）
CUTS = list(range(8, 61))                  # 期待値どおりの道で当てはめる月
CUTS_REP = [17, 24, 30, 36, 42, 48]        # 1,000回で当てはめる月


def scene2_check():
    """共通の場の場面2の確かめ（作成者の手元で種1738、1,000回、8か月目までの天井の10%点57,815・50%点58,902・90%点60,084）。
    自分の作り（種1738の生成器から1本ずつ60か月を続けて1,000本）で数えて残す（合わなくても止めない）"""
    rng = np.random.default_rng(1738)
    K = np.array([c.fit_s(c.sim_path(rng)["cum"][:8])["K"] for _ in range(1000)])
    return {"q10": float(c.qpt(K, 0.1)), "q50": float(c.qpt(K, 0.5)), "q90": float(c.qpt(K, 0.9)),
            "kbrief": {"q10": 57815, "q50": 58902, "q90": 60084}}


def expected_two(early=EARLY, late=LATE):
    E = c.expected_path(early["ceil"], early["p_out"], early["p_nei"])
    L = c.expected_path(late["ceil"], late["p_out"], late["p_nei"], start=late["start"])
    return E, L


def sim_two(rng):
    """1本の道：月ごとに 早い層の外→早い層のまわり→遅い層の外→遅い層のまわり の順に引く（遅い層は18か月目から）。
    層ごとに、その層の累積と天井だけで式を使い、残りを超えたらその層の中で削る"""
    ce, cl = 0, 0
    cum_e, cum_l = np.zeros(c.N_MONTH, np.int64), np.zeros(c.N_MONTH, np.int64)
    for i in range(c.N_MONTH):
        o, b = c.draw_month(rng, ce, EARLY["ceil"], EARLY["p_out"], EARLY["p_nei"])
        ce += o + b
        if i + 1 >= LATE["start"]:
            o, b = c.draw_month(rng, cl, LATE["ceil"], LATE["p_out"], LATE["p_nei"])
            cl += o + b
        cum_e[i], cum_l[i] = ce, cl
    return cum_e, cum_l


def fit_k(args):
    cum, m = args
    r = c.fit_s(cum[:m])
    at_lower = bool(r["status"] == "ok" and r["K"] <= cum[m - 1] * (1 + 1e-6))
    return r["K"], r["status"], at_lower


def first_cut_reaching(cuts, ks, total, share):
    for m, k in zip(cuts, ks):
        if k >= share * total:
            return m
    return None


def main():
    res = {"field_check": c.field_check(), "check_scene2_seed1738_8months": scene2_check()}
    months = np.arange(1, c.N_MONTH + 1)

    # ---- 期待値どおりの道 ----
    E, L = expected_two()
    new, cum = E["new"] + L["new"], E["cum"] + L["cum"]
    pd.DataFrame({"month": months, "new_early": E["new"].round(3), "new_late": L["new"].round(3), "new_total": new.round(3),
                  "cum_early": E["cum"].round(3), "cum_late": L["cum"].round(3), "cum_total": cum.round(3)}
                 ).to_csv(c.DATA / "expected_two_layers.csv", index=False)
    rows = []
    for m in CUTS:
        r = c.fit_s(cum[:m])
        rows.append({"cut_month": m, "cum_at_cut": round(float(cum[m - 1]), 3), "K": round(r["K"], 3),
                     "K_pct_of_true_total": round(r["K"] / TRUE_TOTAL * 100, 4),
                     "K_pct_of_early_ceiling": round(r["K"] / EARLY["ceil"] * 100, 4),
                     "k": round(r["k"], 6), "t0": round(r["t0"], 4), "status": r["status"],
                     "K_at_lower_bound": bool(r["K"] <= cum[m - 1] * (1 + 1e-6))})
    ex = pd.DataFrame(rows)
    ex.to_csv(c.RES / "expected_fit_by_cut.csv", index=False)
    f17 = ex[ex.cut_month == FIRST_CUT].iloc[0]
    first_peak = int(np.argmax(new[:LATE["start"] + 2])) + 1
    j2 = LATE["start"] + 2 + int(np.argmax(new[LATE["start"] + 2:]))
    lower = ex[ex.K_at_lower_bound]
    res["expected"] = {
        "first_peak_month": first_peak, "first_peak_new": float(new[first_peak - 1]),
        "cum_m17": float(cum[16]), "cum_m17_pct_of_total": float(cum[16] / TRUE_TOTAL * 100),
        "second_peak_month": j2 + 1, "second_peak_new": float(new[j2]),
        "new_min_between_month": int(first_peak + np.argmin(new[first_peak:j2])) + 1,
        "new_min_between": float(new[first_peak:j2].min()),
        "late_cum_m24": float(L["cum"][23]), "late_cum_m30": float(L["cum"][29]), "late_cum_m36": float(L["cum"][35]),
        "cum_m24": float(cum[23]), "cum_m36": float(cum[35]), "cum_m60": float(cum[59]),
        "fit_first_wave": {"cut_month": FIRST_CUT, "K": float(f17.K), "pct_of_true_total": float(f17.K_pct_of_true_total),
                           "pct_of_early_ceiling": float(f17.K_pct_of_early_ceiling), "k": float(f17.k), "t0": float(f17.t0),
                           "missed_vs_true_total": float(TRUE_TOTAL - f17.K)},
        "K_at_cut": {int(m): float(ex.loc[ex.cut_month == m, "K"].iloc[0]) for m in (12, 14, 17, 20, 24, 30, 36, 42, 48, 60)},
        "first_cut_K_ge_90pct": first_cut_reaching(CUTS, ex["K"].values, TRUE_TOTAL, 0.9),
        "first_cut_K_ge_95pct": first_cut_reaching(CUTS, ex["K"].values, TRUE_TOTAL, 0.95),
        "lower_bound_cuts_first": int(lower["cut_month"].min()) if len(lower) else None,
        "lower_bound_cuts_n": int(len(lower)),
        "status_not_ok": int((ex["status"] != "ok").sum()),
    }

    chk9 = {"first_peak_month": res["expected"]["first_peak_month"], "first_peak_new": int(round(new[first_peak - 1])),
            "cum_m17": int(round(cum[16])), "second_peak_month": j2 + 1, "second_peak_new": int(round(new[j2]))}
    if chk9 != {"first_peak_month": 12, "first_peak_new": 11108, "cum_m17": 109545, "second_peak_month": 37, "second_peak_new": 4202}:
        raise SystemExit(f"場面9の確かめの値と合わない: {chk9}")
    res["scene9_check"] = dict(chk9, all_match=True)

    # ---- 置き方を変えた確かめ（期待値どおりの道） ----
    rob = []
    variants = [("既定", {}, {})]
    variants += [(f"遅い層が{s}か月目から", {}, {"start": s}) for s in (12, 24, 30)]
    variants += [(f"遅い層の天井{k // 1000}千人", {}, {"ceil": k}) for k in (40_000, 120_000)]
    variants += [(f"早い層のまわり{p}", {"p_nei": p}, {}) for p in (0.25, 0.50)]
    variants += [(f"遅い層のまわり{p}", {}, {"p_nei": p}) for p in (0.10, 0.35)]
    for name, de, dl in variants:
        e2, l2 = dict(EARLY, **de), dict(LATE, **dl)
        Ev, Lv = expected_two(e2, l2)
        cv = Ev["cum"] + Lv["cum"]
        tot = e2["ceil"] + l2["ceil"]
        ks = [c.fit_s(cv[:m])["K"] for m in CUTS]
        k_before = c.fit_s(cv[:l2["start"] - 1])["K"]
        k17 = c.fit_s(cv[:FIRST_CUT])["K"]
        rob.append({"variant": name, "late_start": l2["start"], "true_total": tot,
                    "cut_before_late": l2["start"] - 1, "K_before_late": round(k_before, 3),
                    "K_before_late_pct_of_total": round(k_before / tot * 100, 4),
                    "K_m17": round(k17, 3), "K_m17_pct_of_total": round(k17 / tot * 100, 4),
                    "K_m24_pct_of_total": round(ks[CUTS.index(24)] / tot * 100, 4),
                    "K_m36_pct_of_total": round(ks[CUTS.index(36)] / tot * 100, 4),
                    "first_cut_K_ge_90pct": first_cut_reaching(CUTS, ks, tot, 0.9)})
    robdf = pd.DataFrame(rob)
    robdf.to_csv(c.RES / "robust_layers.csv", index=False)
    res["robust"] = rob

    # ---- 1,000回 ----
    rng = np.random.default_rng(SEED)
    paths = [sim_two(rng) for _ in range(N_REP)]
    tots = [pe + pl for pe, pl in paths]
    jobs = [(p, m) for m in CUTS_REP for p in tots]
    with Pool(2) as pool:
        out = pool.map(fit_k, jobs, chunksize=200)
    rrows, reps = [], []
    for a, m in enumerate(CUTS_REP):
        seg = out[a * N_REP:(a + 1) * N_REP]
        K = np.array([k for k, s, _ in seg if s == "ok"])
        for r_i, (k, s, lo) in enumerate(seg):
            reps.append({"cut_month": m, "rep": r_i + 1, "K": round(k, 3) if s != "fail" else None, "status": s,
                         "K_at_lower_bound": lo})
        rrows.append({"cut_month": m, "n_ok": int(K.size), "n_upper": sum(s == "upper" for _, s, _ in seg),
                      "n_fail": sum(s == "fail" for _, s, _ in seg), "n_at_lower_bound": int(sum(bool(lo) for _, _, lo in seg)),
                      "K_q10": float(c.qpt(K, 0.1)), "K_q50": float(c.qpt(K, 0.5)), "K_q90": float(c.qpt(K, 0.9)),
                      "pct_q10": float(c.qpt(K, 0.1) / TRUE_TOTAL * 100), "pct_q50": float(c.qpt(K, 0.5) / TRUE_TOTAL * 100),
                      "pct_q90": float(c.qpt(K, 0.9) / TRUE_TOTAL * 100),
                      "width_q90_minus_q10": float(c.qpt(K, 0.9) - c.qpt(K, 0.1))})
    rdf = pd.DataFrame(rrows)
    rdf.to_csv(c.RES / "rep1000_by_cut.csv", index=False)
    pd.DataFrame(reps).to_csv(c.RES / "rep1000_fits.csv", index=False)
    cum60 = np.array([t[59] for t in tots]); e17 = np.array([pe[16] for pe, _ in paths])
    res["rep1000"] = {"table": rrows,
                      "cum_m60": {f"q{int(p * 100)}": float(c.qpt(cum60, p)) for p in (0.1, 0.5, 0.9)},
                      "early_cum_m17": {f"q{int(p * 100)}": float(c.qpt(e17, p)) for p in (0.1, 0.5, 0.9)}}

    with open(c.RES / "a1745_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)

    src = "出典：架空の会員制のサービス（企画79の共通の場、作成者が乱数で作成、共通の場 seed 1737、場面 seed 1745）"
    # ---- 図1：新規（層ごと） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.stackplot(months, E["new"], L["new"], colors=[c.BLUE, c.ORANGE], alpha=0.85,
                 labels=["早い層（天井120,000人）", "遅い層（天井80,000人、18か月目から）"])
    ax.axvline(FIRST_CUT + 0.5, color=c.INK, lw=0.8, ls="--")
    ax.text(FIRST_CUT + 1, new.max() * 0.6, "17か月目まで\n＝1段目のデータ", fontsize=9)
    ax.set_xlim(0, 61); ax.set_ylim(0, new.max() * 1.12)
    ax.set_xlabel("か月目"); ax.set_ylabel("新規（人）")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("2段の波の新規（期待値どおりの道、層ごとに積み上げ）")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    c.save(fig, "a1745_new_two_layers.png", src)

    # ---- 図2：累積と、17か月目までで当てはめたS字 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    tt = np.linspace(1, 60, 300)
    ax.axhline(TRUE_TOTAL, color=c.GRAY, lw=1, ls="--")
    ax.text(1, TRUE_TOTAL * 1.01, "本当の天井 200,000人", fontsize=9, color=c.GRAY, va="bottom")
    ax.plot(months, cum, color=c.INK, lw=2, label="累積（期待値どおり）")
    ax.plot(tt, c.logistic(tt, f17.K, f17.k, f17.t0), color=c.BLUE, lw=2, ls="--",
            label=f"17か月目までで当てはめたS字（天井 {f17.K:,.0f}人）")
    ax.axvline(FIRST_CUT, color=c.LIGHT, lw=0.8)
    ax.set_xlim(0, 61); ax.set_ylim(0, 215000)
    ax.set_xlabel("か月目"); ax.set_ylabel("人")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("1段目のデータで当てはめると、2段目の波は見えない")
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    c.save(fig, "a1745_fit_first_wave.png", src)

    # ---- 図3：何か月目までで当てはめたかと、天井の見込み（本当の天井に対する%） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.axhline(100, color=c.INK, lw=0.8, ls="--")
    ax.plot(ex["cut_month"], ex["K_pct_of_true_total"], color=c.BLUE, lw=2, label="当てはめた天井（期待値どおり。24か月目からは累積と同じ値）")
    ax.plot(ex["cut_month"], ex["cum_at_cut"] / TRUE_TOTAL * 100, color=c.GRAY, lw=1, ls=":",
            label="その月までの累積")
    ax.vlines(rdf["cut_month"], rdf["pct_q10"], rdf["pct_q90"], color=c.ORANGE, lw=4, label="1,000回の10%点〜90%点（幅が狭く線に重なる）")
    ax.axvline(LATE["start"], color=c.LIGHT, lw=0.8)
    ax.text(LATE["start"] + 0.5, 5, "遅い層が始まる", fontsize=8.5)
    ax.set_ylim(0, 110); ax.set_xlim(7, 61)
    ax.set_xlabel("当てはめに使ったデータ（1か月目から何か月目まで）"); ax.set_ylabel("本当の天井200,000人に対する%")
    ax.set_title("当てはめた天井が本当の天井に近づくのは、2段目の波がかなり進んでから")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    c.save(fig, "a1745_fit_by_cut.png", src)


if __name__ == "__main__":
    main()
