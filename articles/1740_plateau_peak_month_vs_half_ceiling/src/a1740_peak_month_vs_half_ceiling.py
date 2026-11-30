"""A1740 新規の山の月を「天井の半分に来た月」と読むと、外から来る割合とやめる人でどれだけずれるのか"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (check_field, make_field, expected_path, sim_path, active_from_new, reach_month, peak_month,
                    first_ge, save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, K, P_OUT, Q_NEAR, N_REP)

SCENE_SEED = 1740
P_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
CHURN_GRID = [0.0, 0.01, 0.02, 0.05, 0.1]
Q_ROBUST = [0.15, 0.35]
SRC = "出典：架空の会員制のサービス（作成者が置いた値。天井200,000人。共通の場 seed 1737、くり返しは seed 1740）"


def reading(new, cum):
    """新規の山の月 m を「天井の半分に来た月」と読む：天井の見込み＝2×(m か月目の累積)"""
    m = peak_month(new)
    return m, 2.0 * float(cum[m - 1])


def row_expected(p, q):
    e = expected_path(p, q)
    m, est = reading(e["new"], e["cum"])
    h = reach_month(e["cum"], 0.5)
    return {"p_out": p, "q_near": q, "peak_month": m, "peak_new": float(e["new"][m - 1]), "half_month": h,
            "gap_half_minus_peak": h - m, "cum_at_peak_pct": float(e["cum"][m - 1] / K * 100),
            "cum_before_peak_pct": float(e["cum"][m - 2] / K * 100) if m > 1 else 0.0,
            "formula_cum_at_peak_pct": float((1 - p / q) / 2 * 100),
            "formula_between_months": bool(m > 1 and e["cum"][m - 2] / K * 100 <= (1 - p / q) / 2 * 100 <= e["cum"][m - 1] / K * 100),
            "ceiling_estimate": est, "estimate_error_pct": float(est / K * 100 - 100),
            "estimate_before_error_pct": float((2 * e["cum"][m - 2] if m > 1 else 0.0) / K * 100 - 100)}


def summarize(vals, key):
    v = np.asarray(vals)
    return {f"{key}_q10": first_ge(v, 0.1), f"{key}_q50": first_ge(v, 0.5), f"{key}_q90": first_ge(v, 0.9),
            f"{key}_mean": float(v.mean())}


def rep_outside(rng, p, q):
    pk, hm, err = [], [], []
    for _ in range(N_REP):
        f = sim_path(rng, p, q)
        m, est = reading(f["new"], f["cum"])
        pk.append(m); hm.append(reach_month(f["cum"], 0.5)); err.append(est / K * 100 - 100)
    gap = np.array(hm) - np.array(pk)
    r = {"p_out": p, "q_near": q, "n": N_REP, "share_gap0_pct": float((gap == 0).mean() * 100),
         "share_peak_before_half_pct": float((gap > 0).mean() * 100),
         "share_peak_after_half_pct": float((gap < 0).mean() * 100)}
    for k, v in (("peak_month", pk), ("half_month", hm), ("gap", gap), ("estimate_error_pct", err)):
        r.update(summarize(v, k))
    return r


def main():
    out = {"field_check": check_field()}
    # 場の道（種1737）
    f = make_field()
    m, est = reading(f["new"], f["cum"])
    out["field_path"] = {"peak_month": m, "peak_new": int(f["new"][m - 1]), "cum_at_peak": int(f["cum"][m - 1]),
                         "cum_at_peak_pct": float(f["cum"][m - 1] / K * 100), "half_month": reach_month(f["cum"], 0.5),
                         "ceiling_estimate": est, "estimate_error_pct": float(est / K * 100 - 100)}
    e0 = expected_path()
    pd.DataFrame({"month": np.arange(1, 61), "ext": f["ext"], "near": f["near"], "new": f["new"], "cum": f["cum"],
                  "exp_new": np.round(e0["new"], 3), "exp_cum": np.round(e0["cum"], 3)}).to_csv(DATA / "field_path.csv", index=False)

    # A 外から来る割合（式の道）
    exp_rows = [row_expected(p, Q_NEAR) for p in P_GRID]
    out["outside_expected"] = exp_rows
    pd.DataFrame(exp_rows).to_csv(RES / "outside_expected.csv", index=False)

    rng = np.random.default_rng(SCENE_SEED)   # 場を作った生成器とは別
    rep_rows = [rep_outside(rng, p, Q_NEAR) for p in P_GRID]
    out["outside_rep"] = rep_rows
    pd.DataFrame(rep_rows).to_csv(RES / "outside_rep.csv", index=False)

    # B やめる人（使っている人で読む）
    ch_rows = []
    for c in CHURN_GRID:
        a = active_from_new(e0["new"], c)
        m0 = peak_month(e0["new"])
        est_a = 2.0 * float(a[m0 - 1])
        r = {"churn": c, "new_peak_month": m0, "active_at_peak": float(a[m0 - 1]), "estimate": est_a,
             "true_active_peak": float(a.max()), "active_peak_month": int(np.argmax(a) + 1),
             "active60": float(a[59]),
             "error_vs_active_peak_pct": float(est_a / a.max() * 100 - 100),
             "error_vs_ceiling_pct": float(est_a / K * 100 - 100),
             "active_half_ceiling_month": reach_month(a, 0.5),
             "active_half_own_peak_month": int(np.nonzero(a >= a.max() / 2)[0][0] + 1)}
        errs, apm, pkm = [], [], []
        for _ in range(N_REP):
            p_ = sim_path(rng)
            aa = active_from_new(p_["new"], c, rng)
            mm = peak_month(p_["new"])
            errs.append(2.0 * aa[mm - 1] / aa.max() * 100 - 100); apm.append(int(np.argmax(aa) + 1)); pkm.append(mm)
        r.update({f"rep_{k}": v for k, v in summarize(errs, "error_vs_active_peak_pct").items()})
        r.update({f"rep_{k}": v for k, v in summarize(apm, "active_peak_month").items()})
        r.update({f"rep_{k}": v for k, v in summarize(pkm, "new_peak_month").items()})
        ch_rows.append(r)
    out["churn"] = ch_rows
    pd.DataFrame(ch_rows).to_csv(RES / "churn.csv", index=False)

    # C 確かめ：まわりから来る割合を 0.15・0.35 に
    rob = []
    for q in Q_ROBUST:
        for p in P_GRID:
            r = row_expected(p, q)
            rr = rep_outside(rng, p, q)
            r.update({"rep_" + k: v for k, v in rr.items() if k not in ("p_out", "q_near", "n")})
            rob.append(r)
    out["robust_q"] = rob
    pd.DataFrame(rob).to_csv(RES / "robust_q.csv", index=False)
    (RES / "a1740_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 図1：山の月の累積は天井の何%か（外から来る割合ごと、式の道）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = np.arange(len(P_GRID))
    ax.bar(xs - 0.2, [r["cum_before_peak_pct"] for r in exp_rows], 0.4, color=LIGHT, label="山の月の前の月の終わり")
    ax.bar(xs + 0.2, [r["cum_at_peak_pct"] for r in exp_rows], 0.4, color=BLUE, label="山の月の終わり")
    ax.axhline(50, color=ORANGE, lw=1.2, ls="--"); ax.text(len(P_GRID) - 0.5, 51.5, "天井の半分", color=ORANGE, ha="right", fontsize=9)
    for i, r in enumerate(exp_rows):
        ax.text(i + 0.2, r["cum_at_peak_pct"] + 1, f'{r["peak_month"]}か月目', ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{p:g}" for p in P_GRID])
    ax.set_xlabel("外から来る割合（まわりから来る割合は0.25のまま）"); ax.set_ylabel("累積÷天井（%）"); ax.set_ylim(0, 70)
    ax.set_title("新規の山の月に、累積は天井の何%まで来ているか（式の道）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1, 0.93))
    save(fig, "a1740_cum_share_at_peak.png", SRC)

    # 図2：やめる人の割合ごとの見込みと本当の山（式の道）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = np.arange(len(CHURN_GRID))
    ax.bar(xs - 0.2, [r["true_active_peak"] for r in ch_rows], 0.4, color=GRAY, label="使っている人の本当の山")
    ax.bar(xs + 0.2, [r["estimate"] for r in ch_rows], 0.4, color=ORANGE, label="新規の山の月の使っている人×2")
    for i, r in enumerate(ch_rows):
        ax.text(i + 0.2, r["estimate"] + 3000, f'{r["error_vs_active_peak_pct"]:+.2f}%', ha="center", fontsize=8)
    ax.axhline(K, color=INK, lw=0.8, ls=":"); ax.text(len(CHURN_GRID) - 0.5, K - 9000, "登録の天井 200,000人", fontsize=8, ha="right")
    ax.set_xticks(xs); ax.set_xticklabels([f"{c*100:g}%" for c in CHURN_GRID])
    ax.set_xlabel("毎月やめる人の割合"); ax.set_ylabel("人"); ax.set_ylim(0, 240000)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("「山の月＝半分」と読んだ見込みと、使っている人の本当の山（式の道）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    save(fig, "a1740_churn_estimate.png", SRC)

    # 図3：2% やめるときの道（式の道）
    a2 = active_from_new(e0["new"], 0.02)
    t = np.arange(1, 61)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(t, e0["cum"], color=BLUE, lw=1.8, label="登録の累積")
    ax.plot(t, a2, color=ORANGE, lw=1.8, label="使っている人（毎月2%がやめる）")
    ax2 = ax.twinx(); ax2.bar(t, e0["new"], color=LIGHT, alpha=0.6, width=0.8, label="新規（右の軸）")
    ax2.set_ylim(0, 45000); ax2.set_ylabel("新規（人）"); ax2.spines["top"].set_visible(False)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    r2 = ch_rows[CHURN_GRID.index(0.02)]
    ax.axvline(r2["new_peak_month"], color=GRAY, lw=0.8, ls="--")
    ax.axhline(r2["estimate"], color=ORANGE, lw=0.8, ls=":")
    ax.text(40, r2["estimate"] - 12000, f'山の月×2の見込み {r2["estimate"]:,.0f}人', color=ORANGE, fontsize=8.5)
    ax.annotate(f'本当の山 {r2["true_active_peak"]:,.0f}人（{r2["active_peak_month"]}か月目）',
                (r2["active_peak_month"], r2["true_active_peak"]), (27, 170000), fontsize=8.5, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6))
    ax.text(r2["new_peak_month"] + 0.5, 75000, f'新規の山 {r2["new_peak_month"]}か月目', fontsize=8.5, color=GRAY)
    ax.set_xlabel("か月目"); ax.set_ylabel("人"); ax.set_ylim(0, 230000); ax.set_xlim(0, 61)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("毎月2%がやめると、使っている人は山になる（式の道）")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1, 0.12))
    save(fig, "a1740_churn_path.png", SRC)


if __name__ == "__main__":
    main()
