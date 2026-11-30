"""1743 毎月2%がやめると、登録の累積の天井と、いま使っている人の山はどれだけ違い、山は何か月目に来るのか？
企画79の共通の場（common.py、種1737）＋場面7の「やめる人」。場面の乱数は種1743。"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SEED = 1743
CHURN = 0.02
N_REP = 1000


def active_expected(new, churn=CHURN):
    """期待値どおりの道。その月の使っている人＝前の月の使っている人×(1−やめる割合)＋その月の新規
    （月の終わりにやめる前の人数。月の終わりにやめた後の人数も返す）"""
    a_in, a_end = np.zeros(new.size), np.zeros(new.size)
    a = 0.0
    for i, n in enumerate(new):
        a = a + n
        a_in[i] = a
        a = a * (1 - churn)
        a_end[i] = a
    return a_in, a_end


def active_random(rng, new, churn=CHURN):
    """乱数の道：新規を足したあと、月の終わりに1人ずつ別々に churn でやめる（二項分布）"""
    a_in, a_end = np.zeros(new.size, np.int64), np.zeros(new.size, np.int64)
    a = 0
    for i, n in enumerate(new):
        a += int(n)
        a_in[i] = a
        a -= int(rng.binomial(a, churn))
        a_end[i] = a
    return a_in, a_end


def sim_with_churn(rng, churn=CHURN):
    """1本の道：月ごとに 外→まわり→やめる の順に引く（登録の道は既定と同じ作り方）"""
    out, nei, cum = np.zeros(c.N_MONTH, np.int64), np.zeros(c.N_MONTH, np.int64), np.zeros(c.N_MONTH, np.int64)
    a_in, a_end = np.zeros(c.N_MONTH, np.int64), np.zeros(c.N_MONTH, np.int64)
    s, a = 0, 0
    for i in range(c.N_MONTH):
        o, b = c.draw_month(rng, s)
        s += o + b
        out[i], nei[i], cum[i] = o, b, s
        a += o + b
        a_in[i] = a
        a -= int(rng.binomial(a, churn))
        a_end[i] = a
    return cum, a_in, a_end


def peak(x):
    i = int(np.argmax(x))
    return i + 1, x[i]


def main():
    res = {"field_check": c.field_check()}
    months = np.arange(1, c.N_MONTH + 1)

    # ---- 期待値どおりの道 ----
    e = c.expected_path()
    a_in, a_end = active_expected(e["new"])
    pm, pv = peak(a_in)
    pm2, pv2 = peak(a_end)
    # 新規とその月の終わりにやめる人数の釣り合い
    churn_n = a_in * CHURN
    res["expected"] = {
        "signup_cum_m24": float(e["cum"][23]), "signup_cum_m36": float(e["cum"][35]), "signup_cum_m60": float(e["cum"][59]),
        "active_peak_month": pm, "active_peak": float(pv), "active_peak_pct_of_ceiling": float(pv / c.CEIL * 100),
        "gap_ceiling_minus_active_peak": float(c.CEIL - pv),
        "gap_ceiling_minus_active_peak_pct": float((c.CEIL - pv) / c.CEIL * 100),
        "signup_cum_at_active_peak": float(e["cum"][pm - 1]),
        "gap_signup_cum_minus_active_at_peak": float(e["cum"][pm - 1] - pv),
        "active_m12": float(a_in[11]), "active_m36": float(a_in[35]), "active_m48": float(a_in[47]), "active_m60": float(a_in[59]),
        "active_m60_pct_of_ceiling": float(a_in[59] / c.CEIL * 100),
        "active_m36_pct_of_signup": float(a_in[35] / e["cum"][35] * 100),
        "active_m60_pct_of_signup": float(a_in[59] / e["cum"][59] * 100),
        "new_m23": float(e["new"][22]), "churn_m23": float(churn_n[22]),
        "new_m24": float(e["new"][23]), "churn_m24": float(churn_n[23]),
        "new_m25": float(e["new"][24]), "churn_m25": float(churn_n[24]),
        "new_peak_month": int(np.argmax(e["new"])) + 1,
        "after_monthend_churn_reading": {"peak_month": pm2, "peak": float(pv2), "m60": float(a_end[59])},
    }
    # 共通の場の確かめの値（場面7）：24か月目の154,687人が山、60か月目79,927人。合わなければ止まる
    chk7 = {"peak_month": pm, "peak": int(round(pv)), "m60": int(round(a_in[59]))}
    if chk7 != {"peak_month": 24, "peak": 154687, "m60": 79927}:
        raise SystemExit(f"場面7の確かめの値と合わない: {chk7}")
    res["scene7_check"] = dict(chk7, all_match=True)
    # 「使っている人の天井＝登録の天井」と読んだときの読み違い
    res["expected"]["overread_m36_pct"] = float((c.CEIL / a_in[35] - 1) * 100)
    res["expected"]["overread_m60_pct"] = float((c.CEIL / a_in[59] - 1) * 100)
    pd.DataFrame({"month": months, "new": e["new"].round(3), "signup_cum": e["cum"].round(3),
                  "active_in_month": a_in.round(3), "active_after_monthend": a_end.round(3)}
                 ).to_csv(c.DATA / "expected_path.csv", index=False)

    rng = np.random.default_rng(SEED)
    # ---- 例の1本：場（種1737）の登録の道に、場面の乱数でやめる人を引く ----
    f = c.make_field()
    fa_in, fa_end = active_random(rng, f["new"])
    fpm, fpv = peak(fa_in)
    res["field_example"] = {"signup_cum_m24": int(f["cum"][23]), "signup_cum_m60": int(f["cum"][59]),
                            "active_peak_month": fpm, "active_peak": int(fpv),
                            "active_peak_pct_of_ceiling": float(fpv / c.CEIL * 100),
                            "active_m60": int(fa_in[59]), "new_peak_month": int(np.argmax(f["new"])) + 1}
    pd.DataFrame({"month": months, "new": f["new"], "signup_cum": f["cum"], "active_in_month": fa_in,
                  "active_after_monthend": fa_end}).to_csv(c.DATA / "field_example_path.csv", index=False)

    # ---- 1,000回（同じ生成器で続けて、1本ずつ 1〜60か月目、月ごとに 外→まわり→やめる） ----
    rows = []
    for r in range(N_REP):
        cum, ai, ae = sim_with_churn(rng)
        m, v = peak(ai)
        rows.append({"rep": r + 1, "active_peak_month": m, "active_peak": int(v), "active_m36": int(ai[35]),
                     "active_m60": int(ai[59]), "signup_cum_m24": int(cum[23]), "signup_cum_m60": int(cum[59]),
                     "signup_m_95pct": int(np.argmax(cum >= 0.95 * c.CEIL)) + 1})
    rep = pd.DataFrame(rows)
    rep.to_csv(c.RES / "rep1000.csv", index=False)
    q = lambda col: {f"q{int(p * 100)}": float(c.qpt(rep[col].values, p)) for p in (0.1, 0.5, 0.9)}
    vc = rep["active_peak_month"].value_counts().sort_index()
    res["rep1000"] = {
        "n": N_REP,
        "active_peak_month": q("active_peak_month"),
        "active_peak_month_share_pct": {int(k): float(v / N_REP * 100) for k, v in vc.items()},
        "active_peak": q("active_peak"), "active_peak_mean": float(rep["active_peak"].mean()),
        "active_peak_min": int(rep["active_peak"].min()), "active_peak_max": int(rep["active_peak"].max()),
        "active_peak_pct_of_ceiling_q50": float(c.qpt(rep["active_peak"].values, 0.5) / c.CEIL * 100),
        "active_m60": q("active_m60"), "signup_cum_m60": q("signup_cum_m60"),
        "signup_cum_m60_reached_ceiling_pct": float((rep["signup_cum_m60"] == c.CEIL).mean() * 100),
        "signup_cum_m60_min": int(rep["signup_cum_m60"].min()),
        "signup_m_95pct": q("signup_m_95pct"),
    }

    # ---- 置き方を変えた確かめ（期待値どおりの道）：やめる割合・まわりから来る割合 ----
    rob = []
    for pn in (0.15, 0.25, 0.40):
        ee = c.expected_path(p_nei=pn)
        for ch in (0.005, 0.01, 0.02, 0.03, 0.05):
            ai, _ = active_expected(ee["new"], ch)
            m, v = peak(ai)
            rob.append({"p_nei": pn, "churn": ch, "active_peak_month": m, "active_peak": round(float(v), 3),
                        "active_peak_pct_of_ceiling": round(float(v / c.CEIL * 100), 4),
                        "active_m60": round(float(ai[59]), 3),
                        "signup_cum_at_peak": round(float(ee["cum"][m - 1]), 3),
                        "new_peak_month": int(np.argmax(ee["new"])) + 1})
    robdf = pd.DataFrame(rob)
    robdf.to_csv(c.RES / "robust_churn_spread.csv", index=False)
    res["robust"] = rob

    with open(c.RES / "a1743_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)

    # ---- 図1：登録の累積と使っている人（期待値どおり・例の1本） ----
    src = "出典：架空の会員制のサービス（企画79の共通の場、作成者が乱数で作成、共通の場 seed 1737、場面 seed 1743）"
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axhline(c.CEIL, color=c.GRAY, lw=1, ls="--")
    ax.text(1, c.CEIL * 1.01, "天井 200,000人", color=c.GRAY, fontsize=9, va="bottom")
    ax.plot(months, e["cum"], color=c.BLUE, lw=2, label="登録の累積（期待値どおり）")
    ax.plot(months, a_in, color=c.ORANGE, lw=2, label="使っている人（期待値どおり、毎月2%がやめる）")
    ax.plot(months, fa_in, color=c.ORANGE, lw=1, ls=":", label="使っている人（例の1本）")
    ax.scatter([pm], [pv], color=c.ORANGE, zorder=5)
    ax.annotate(f"山：{pm}か月目 {pv:,.0f}人", (pm, pv), xytext=(pm + 6, pv + 12000), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=c.INK, lw=0.6))
    ax.annotate(f"60か月目 {a_in[59]:,.0f}人", (60, a_in[59]), xytext=(44, a_in[59] - 30000), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=c.INK, lw=0.6))
    ax.set_ylim(0, 215000); ax.set_xlim(0, 61)
    ax.set_xlabel("か月目"); ax.set_ylabel("人")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("登録の累積は天井に近づき、使っている人は24か月目に山になって減る")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.92), frameon=False)
    c.save(fig, "a1743_signup_vs_active.png", src)

    # ---- 図2：1,000回の使っている人の山の月 ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ks = list(range(int(vc.index.min()), int(vc.index.max()) + 1))
    vals = [vc.get(k, 0) / N_REP * 100 for k in ks]
    ax.bar(ks, vals, color=c.BLUE, width=0.7)
    for k, v in zip(ks, vals):
        if v > 0:
            ax.text(k, v + 0.8, f"{v:.2f}%", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_xticks(ks)
    ax.set_xlabel("使っている人が山になった月（か月目）"); ax.set_ylabel("1,000回のうちの割合（%）")
    ax.set_title("1,000回の道で、使っている人の山が来た月")
    c.save(fig, "a1743_peak_month_rep1000.png", src)

    # ---- 図3：やめる割合ごとの山の高さ（天井に対する%）と月 ----
    sub = robdf[robdf["p_nei"] == 0.25]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    lab = [f"{ch * 100:g}%" for ch in sub["churn"]]
    cols = [c.ORANGE if ch == CHURN else c.LIGHT for ch in sub["churn"]]
    axs[0].bar(lab, sub["active_peak_pct_of_ceiling"], color=cols)
    for i, v in enumerate(sub["active_peak_pct_of_ceiling"]):
        axs[0].text(i, v + 1.5, f"{v:.2f}%", ha="center", fontsize=8.5)
    axs[0].set_ylim(0, 105); axs[0].set_xlabel("毎月やめる割合"); axs[0].set_ylabel("山の高さ（天井に対する%）")
    axs[0].set_title("使っている人の山の高さ", fontsize=11)
    axs[1].bar(lab, sub["active_peak_month"], color=cols)
    for i, v in enumerate(sub["active_peak_month"]):
        axs[1].text(i, v + 0.6, f"{v}か月目", ha="center", fontsize=8.5)
    axs[1].set_ylim(0, max(sub["active_peak_month"]) * 1.2); axs[1].set_xlabel("毎月やめる割合"); axs[1].set_ylabel("山の月（か月目）")
    axs[1].set_title("山が来る月", fontsize=11)
    fig.suptitle("やめる割合を変えたとき（期待値どおりの道、まわりから来る割合0.25）", fontsize=12)
    fig.tight_layout()
    c.save(fig, "a1743_by_churn.png", src)


if __name__ == "__main__":
    main()
