"""A1741 累積の前月比が毎月下がるのを「勢いが落ちた」と読むと、まだ新規が増えている月をどれだけ見誤るのか"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (check_field, make_field, expected_path, sim_path, peak_month, first_ge, save, FIG, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, K, P_OUT, Q_NEAR, N_REP, MONTHS)

SCENE_SEED = 1741
P_ROBUST = [0.002, 0.01, 0.05]
Q_ROBUST = [0.15, 0.25, 0.35]
SRC = "出典：架空の会員制のサービス（作成者が置いた値。天井200,000人。共通の場 seed 1737、くり返しは seed 1741）"


def first_run_end(flags, start_month, run=3):
    """flags[i] は (start_month+i) か月目。run か月続けて True になった最後の月（なければ None）"""
    c = 0
    for i, f in enumerate(flags):
        c = c + 1 if f else 0
        if c >= run:
            return start_month + i
    return None


def readings(new, cum):
    """1本の道の読み方をまとめる。g[t] は t か月目の累積の前月比（t=2〜60）"""
    new = np.asarray(new, float); cum = np.asarray(cum, float)
    months = np.arange(1, len(new) + 1)
    g = np.full(len(new), np.nan); g[1:] = cum[1:] / cum[:-1] - 1
    dn = np.full(len(new), np.nan); dn[1:] = new[1:] - new[:-1]
    g_down = np.zeros(len(new), bool); g_down[2:] = g[2:] < g[1:-1]          # 3か月目から比べられる
    new_up = np.zeros(len(new), bool); new_up[1:] = dn[1:] > 0
    pk = peak_month(new)
    first_new_down = next((int(m) for m in months[1:] if new[m - 1] < new[m - 2]), None)
    # 見誤る月：累積の前月比が前の月より下がったのに、新規は前の月より増えた月
    mis = (g_down & new_up)
    comparable_up = new_up.copy(); comparable_up[:2] = False                 # 3か月目から
    r = {"peak_month": pk, "first_new_down_month": first_new_down,
         "n_new_up_months_3on": int(comparable_up.sum()),
         "n_misread_months": int(mis.sum()),
         "n_misread_before_peak": int(mis[:pk].sum()),
         "n_months_3_to_peak": int(max(pk - 2, 0)),
         "n_g_up_months": int((g[2:] > g[1:-1]).sum()),
         "first_g_up_month": next((int(m) for m in months[2:] if g[m - 1] > g[m - 2]), None),
         "n_g_up_before_peak": int((g[2:pk] > g[1:pk - 1]).sum()) if pk > 2 else 0,
         "signal_g_down3": first_run_end(g_down[2:], 3),
         "signal_g_half": next((int(m) for m in months[2:] if g[m - 1] <= g[1] / 2), None),
         "signal_g_lt20": next((int(m) for m in months[1:] if g[m - 1] < 0.20), None),
         "signal_new_down2": first_run_end((dn[1:] < 0), 2),
         "g2_pct": float(g[1] * 100), "g_at_peak_pct": float(g[pk - 1] * 100) if pk > 1 else None}
    m = r["first_g_up_month"]
    r["first_g_up_cum_pct"] = float(cum[m - 1] / K * 100) if m else None
    for key in ("signal_g_down3", "signal_g_half", "signal_g_lt20"):
        m = r[key]
        r[key + "_cum_pct"] = float(cum[m - 1] / K * 100) if m else None
        r[key + "_lead"] = (first_new_down - m) if (m and first_new_down) else None
    return r, g


def main():
    out = {"field_check": check_field()}
    e = expected_path()
    re_, g = readings(e["new"], e["cum"])
    out["expected"] = re_
    t = np.arange(1, MONTHS + 1)
    dfe = pd.DataFrame({"month": t, "new": e["new"], "cum": e["cum"], "cum_mom_pct": g * 100,
                        "new_mom_pct": np.r_[np.nan, (e["new"][1:] / e["new"][:-1] - 1) * 100]})
    dfe.round(4).to_csv(RES / "expected_monthly.csv", index=False)
    f = make_field()
    rf, gf = readings(f["new"], f["cum"])
    out["field_path"] = rf
    pd.DataFrame({"month": t, "ext": f["ext"], "near": f["near"], "new": f["new"], "cum": f["cum"],
                  "cum_mom_pct": np.round(gf * 100, 4)}).to_csv(DATA / "field_path.csv", index=False)

    # くり返し（場面の種1741、場を作った生成器とは別）
    rng = np.random.default_rng(SCENE_SEED)
    rows = []
    for i in range(N_REP):
        p_ = sim_path(rng)
        r, _ = readings(p_["new"], p_["cum"])
        r["rep"] = i + 1; rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "rep1000.csv", index=False)
    rep = {"n": N_REP}
    for k in ("peak_month", "first_new_down_month", "n_misread_before_peak", "n_months_3_to_peak", "n_g_up_months", "n_g_up_before_peak", "first_g_up_month", "first_g_up_cum_pct",
              "signal_g_down3", "signal_g_down3_lead", "signal_g_half", "signal_g_lt20", "signal_new_down2"):
        v = df[k].dropna().to_numpy()
        rep[k] = {"q10": first_ge(v, 0.1), "q50": first_ge(v, 0.5), "q90": first_ge(v, 0.9), "mean": float(v.mean()),
                  "min": float(v.min()), "max": float(v.max()), "n_valid": int(len(v))}
    rep["share_no_g_up_pct"] = float((df["n_g_up_months"] == 0).mean() * 100)
    rep["share_no_g_up_before_peak_pct"] = float((df["n_g_up_before_peak"] == 0).mean() * 100)
    rep["share_misread_eq_3_to_peak_pct"] = float((df["n_misread_before_peak"] == df["n_months_3_to_peak"]).mean() * 100)
    rep["share_first_new_down_before_peak13_pct"] = float((df["first_new_down_month"] <= 13).mean() * 100)
    out["rep"] = rep

    # 確かめ：外・まわりの割合を変える（式の道）
    rob = []
    for q in Q_ROBUST:
        for p in P_ROBUST:
            ee = expected_path(p, q)
            r, gg = readings(ee["new"], ee["cum"])
            r.update({"p_out": p, "q_near": q, "g_always_down": bool(np.all(gg[2:] < gg[1:-1]))})
            rob.append(r)
    out["robust"] = rob
    pd.DataFrame(rob).to_csv(RES / "robust_pq.csv", index=False)
    (RES / "a1741_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 図1：式の道の累積の前月比と新規
    tt = t[:30]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 6.0), sharex=True)
    a1.plot(tt[1:], g[1:30] * 100, color=ORANGE, marker="o", ms=3, lw=1.6)
    pk = re_["peak_month"]
    a1.axvspan(1.5, pk + 0.5, color=LIGHT, alpha=0.35, lw=0)
    a1.set_ylabel("累積の前月比（%）"); a1.set_ylim(0, 135)
    a1.text(pk + 0.8, 60, f"{pk}か月目まで新規は増えている\n（累積の前月比は2か月目の{re_['g2_pct']:.2f}%から\n{pk}か月目の{re_['g_at_peak_pct']:.2f}%まで毎月下がる）", fontsize=8.5)
    a1.set_title("累積の前月比は2か月目から下がり続ける（式の道）")
    cols = [BLUE if m <= pk else GRAY for m in tt]
    a2.bar(tt, e["new"][:30], color=cols, width=0.8)
    a2.set_ylabel("新規（人）"); a2.set_xlabel("か月目"); a2.set_ylim(0, 16000)
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a2.set_title("新規は14か月目まで増える", fontsize=11)
    save(fig, "a1741_mom_vs_new.png", SRC)

    # 図2：くり返し1,000回の、読み方ごとの「勢いが落ちた」月と新規が減りはじめた月
    labels = ["累積の前月比が\n3か月続けて下がる", "累積の前月比が\n2か月目の半分以下", "累積の前月比が\n20%を切る",
              "新規が初めて\n前の月より減る", "新規が2か月続けて\n前の月より減る"]
    keys = ["signal_g_down3", "signal_g_half", "signal_g_lt20", "first_new_down_month", "signal_new_down2"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, k in enumerate(keys):
        s = rep[k]
        c = ORANGE if i < 3 else BLUE
        ax.plot([s["q10"], s["q90"]], [i, i], color=c, lw=3, alpha=0.5)
        ax.plot(s["q50"], i, "o", color=c, ms=7)
        ax.text(s["q90"] + 0.5, i, f'{s["q50"]:.0f}か月目（10%点{s["q10"]:.0f}〜90%点{s["q90"]:.0f}）', va="center", fontsize=8.5)
    ax.axvline(rep["peak_month"]["q50"], color=GRAY, ls="--", lw=0.8)
    ax.text(rep["peak_month"]["q50"] + 0.2, -0.75, f'新規の山（50%点）{rep["peak_month"]["q50"]:.0f}か月目', fontsize=8.5, color=GRAY)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(labels, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(0, 30); ax.set_xlabel("か月目"); ax.set_ylim(len(keys) - 0.4, -1.1)
    ax.set_title("「勢いが落ちた」と読む月（くり返し1,000回の50%点と10〜90%点）")
    save(fig, "a1741_signal_months.png", SRC)

    # 図3：外・まわりの割合を変えたときの、見誤る月の数（式の道）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    w = 0.26
    for j, p in enumerate(P_ROBUST):
        vals = [r["n_misread_months"] for r in rob if r["p_out"] == p]
        xs = np.arange(len(Q_ROBUST)) + (j - 1) * w
        ax.bar(xs, vals, w, color=[LIGHT, BLUE, INK][j], label=f"外から来る割合 {p:g}")
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.4, f"{v}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(Q_ROBUST))); ax.set_xticklabels([f"まわりから来る割合 {q:g}" for q in Q_ROBUST])
    ax.set_ylabel("か月"); ax.set_ylim(0, 40)
    ax.set_title("累積の前月比は下がったのに新規は増えた月の数（式の道）")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "a1741_misread_months_robust.png", SRC)


if __name__ == "__main__":
    main()
