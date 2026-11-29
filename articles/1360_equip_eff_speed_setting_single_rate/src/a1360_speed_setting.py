"""1360 速さを上げると不良と短い停止が増える設備で、1つの率をいちばん高くする設定は、
3つを掛けた効率がいちばん高くなる設定からどれだけ離れているのか？（架空のデータ）

架空の工場の包装機1台。速さの設定 x（仕様の速さ100個/分に対する割合、0.60〜1.00 を0.025きざみの17通り）。
計画した時間は1日900分。
- 長い停止（5分以上）：動いている1分あたり a(x)=1/240×exp(ka×(x−0.8)) の割合で起き、長さは5分＋平均25分の指数の乱数
- 短い停止（5分未満）：作っている1分あたり s(x)=1/30×exp(ks×(x−0.8)) の割合で起き、長さは0.5〜4.5分の一様乱数
- 不良の割合：q(x)=0.01＋0.02×exp(kq×(x−0.8))
稼働の率＝動いていた時間÷計画した時間、速さの率＝作った数÷（仕様の速さ×動いていた時間）、
良品の率＝良品÷作った数、効率＝3つの掛け算＝良品÷（仕様の速さ×計画した時間）。
短い停止は記録しないので、速さの率の損失に入る。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1360
SRC = "架空の工場の包装機（作成者が置いた速さと停止・不良の関係からの乱数、seed 1360）"
PLAN = 900.0
SPEC = 100.0
XS = np.round(np.arange(0.60, 1.0001, 0.025), 3)
DOWN_MEAN = 30.0       # 長い停止の平均の長さ（5＋25）
SHORT_MEAN = 2.5       # 短い停止の平均の長さ
BASE_K = {"ka": 2.0, "ks": 6.0, "kq": 8.0}


def rates_formula(x, ka, ks, kq):
    a = np.exp(ka * (x - 0.8)) / 240.0
    s = np.exp(ks * (x - 0.8)) / 30.0
    q = 0.01 + 0.02 * np.exp(kq * (x - 0.8))
    A = 1.0 / (1.0 + a * DOWN_MEAN)
    P = x / (1.0 + s * SHORT_MEAN)
    Q = 1.0 - q
    return A, P, Q, A * P * Q


def simulate_days(x, n, rng, ka, ks, kq):
    """x：設定の配列（日ごと）。1日ずつ動かした3つの率と良品の数を返す。"""
    a = np.exp(ka * (x - 0.8)) / 240.0
    s = np.exp(ks * (x - 0.8)) / 30.0
    q = 0.01 + 0.02 * np.exp(kq * (x - 0.8))
    t = np.zeros(n); R = np.zeros(n)
    while (t < PLAN).any():
        up = rng.exponential(1.0 / a)
        live = t < PLAN
        run = np.where(live, np.minimum(up, PLAN - t), 0.0)
        R += run; t += run
        down = 5.0 + rng.exponential(DOWN_MEAN - 5.0, n)
        t = np.where(t < PLAN, t + down, t)
    # 短い停止：作っている時間 1分あたり s 回 → 動いていた時間 R の中の回数の見込みは s×R/(1+s×2.5)
    K = rng.poisson(s * R / (1.0 + s * SHORT_MEAN))
    kmax = int(K.max()) + 1
    U = rng.uniform(0.5, 4.5, (n, kmax))
    short = (U * (np.arange(kmax)[None, :] < K[:, None])).sum(1)
    Np = np.maximum(R - short, 0.0)
    made = np.round(SPEC * x * Np).astype(np.int64)
    bad = rng.binomial(made, q)
    good = made - bad
    A = R / PLAN
    P = np.where(R > 0, made / (SPEC * np.maximum(R, 1e-9)), 0.0)
    Q = np.where(made > 0, good / np.maximum(made, 1), 0.0)
    return pd.DataFrame({"setting": x, "run_min": R, "short_stop_min": short, "made": made, "good": good,
                         "A": A, "P": P, "Q": Q, "eff": good / (SPEC * PLAN)})


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    k = BASE_K
    # ---- 式の値 ----
    A, P, Q, E = rates_formula(XS, **k)
    form = pd.DataFrame({"setting": XS, "A": A, "P": P, "Q": Q, "eff": E, "good_per_day": E * SPEC * PLAN}).round(5)
    form.to_csv(RES / "formula_by_setting.csv", index=False)

    # ---- 乱数で1日ずつ（各設定4,000日） ----
    ND = 4000
    sim = simulate_days(np.repeat(XS, ND), len(XS) * ND, rng, **k)
    sim["day"] = np.tile(np.arange(ND), len(XS))
    sim[sim.day < 30].round(5).to_csv(DATA / "days_first30_by_setting.csv", index=False)
    ss = sim.groupby("setting")[["A", "P", "Q", "eff", "good"]].mean().reset_index().round(5)
    ss.to_csv(RES / "sim_by_setting.csv", index=False)

    def best(df, col):
        return float(df.loc[df[col].idxmax(), "setting"])
    best_tab = {}
    eff_best = best(ss, "eff")
    eff_max = float(ss["eff"].max())
    for col, name in [("A", "稼働"), ("P", "速さ"), ("Q", "良品"), ("eff", "効率")]:
        bx = best(ss, col)
        row = ss[ss.setting == bx].iloc[0]
        best_tab[col] = {"best_setting": bx, "setting_gap_from_eff_best": round(bx - eff_best, 3),
                         "A": round(float(row.A), 4), "P": round(float(row.P), 4), "Q": round(float(row.Q), 4),
                         "eff": round(float(row.eff), 4),
                         "eff_points_below_best": round(100 * (eff_max - float(row.eff)), 3),
                         "good_per_day": round(float(row.good), 1),
                         "good_pct_below_best": round(100 * (1 - float(row.eff) / eff_max), 3)}
    fbest = {col: float(XS[np.argmax(v)]) for col, v in zip(["A", "P", "Q", "eff"], [A, P, Q, E])}
    top2 = ss.sort_values("eff", ascending=False).head(2)
    eff_top2 = {"settings": [float(v) for v in top2.setting], "eff": [round(float(v), 5) for v in top2.eff],
                "gap_points": round(float(100 * (top2.eff.iloc[0] - top2.eff.iloc[1])), 4)}
    # 式と乱数の違い（各設定で）
    diff = {c: round(float((ss[c] - form[c]).abs().max()), 5) for c in ["A", "P", "Q", "eff"]}

    # ---- 10日ずつ測って選ぶ（400回） ----
    sel = []
    for r in range(ND // 10):
        g = sim[(sim.day >= r * 10) & (sim.day < r * 10 + 10)].groupby("setting")[["A", "P", "Q", "eff"]].mean()
        sel.append({c: float(g[c].idxmax()) for c in ["A", "P", "Q", "eff"]})
    sel = pd.DataFrame(sel)
    sel_sum = {}
    for c in ["A", "P", "Q", "eff"]:
        vc = sel[c].value_counts(normalize=True).sort_index()
        true_eff = ss.set_index("setting").loc[sel[c].values, "eff"].values
        sel_sum[c] = {"share_pick_true_best": round(float((sel[c] == best(ss, c)).mean()), 3),
                      "picked_range": [float(sel[c].min()), float(sel[c].max())],
                      "share_by_setting": {f"{s:.3f}": round(float(v), 3) for s, v in vc.items()},
                      "mean_eff_points_below_best": round(float(100 * (eff_max - true_eff).mean()), 3)}
    sel.to_csv(RES / "pick_by_10days.csv", index=False)

    # ---- 確かめ：ka・ks・kq を変えた27通り（式で） ----
    grows = []
    for ka in [1.0, 2.0, 4.0]:
        for ks in [3.0, 6.0, 9.0]:
            for kq in [4.0, 8.0, 12.0]:
                A_, P_, Q_, E_ = rates_formula(XS, ka, ks, kq)
                be = XS[np.argmax(E_)]; bp = XS[np.argmax(P_)]
                grows.append({"ka": ka, "ks": ks, "kq": kq, "best_eff": be, "best_P": bp,
                              "best_A": XS[np.argmax(A_)], "best_Q": XS[np.argmax(Q_)],
                              "gap_P_minus_eff": round(float(bp - be), 3),
                              "eff_at_best": round(float(E_.max()), 5),
                              "eff_points_below_at_bestP": round(float(100 * (E_.max() - E_[np.argmax(P_)])), 3),
                              "eff_points_below_at_slowest": round(float(100 * (E_.max() - E_[0])), 3),
                              "good_pct_below_at_bestP": round(float(100 * (1 - E_[np.argmax(P_)] / E_.max())), 3)})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)
    rr = lambda s: [round(float(s.min()), 3), round(float(s.max()), 3)]
    gsum = {"n": len(grid), "best_eff_range": rr(grid.best_eff), "best_P_range": rr(grid.best_P),
            "gap_P_minus_eff_range": rr(grid.gap_P_minus_eff),
            "n_gap_zero": int((grid.gap_P_minus_eff == 0).sum()),
            "n_gap_positive": int((grid.gap_P_minus_eff > 0).sum()),
            "eff_points_below_at_bestP_range": rr(grid.eff_points_below_at_bestP),
            "good_pct_below_at_bestP_range": rr(grid.good_pct_below_at_bestP),
            "eff_points_below_at_slowest_range": rr(grid.eff_points_below_at_slowest),
            "gap_counts": {f"{g_:.3f}": int((np.round(grid.gap_P_minus_eff, 3) == g_).sum()) for g_ in np.round(np.arange(0, 0.1501, 0.025), 3)},
            "n_bestP_at_top_setting": int((grid.best_P == XS[-1]).sum()),
            "gap_zero_cases_both_at_top": bool(((grid.gap_P_minus_eff == 0) <= (grid.best_eff == XS[-1])).all()),
            "best_A_all_slowest": bool((grid.best_A == XS[0]).all()),
            "best_Q_all_slowest": bool((grid.best_Q == XS[0]).all())}

    out = {"settings": [float(v) for v in XS], "base_k": k, "sim_days_per_setting": ND,
           "best_by_rate_sim": best_tab, "eff_top2_sim": eff_top2, "best_by_rate_formula": fbest,
           "max_abs_diff_sim_vs_formula": diff, "pick_by_10days_400times": sel_sum, "grid_summary": gsum}
    json.dump(out, open(RES / "a1360_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- 図1：設定ごとの3つの率と効率 ----
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for c, col, lab in [("A", GREEN, "稼働の率"), ("P", ORANGE, "速さの率"), ("Q", GRAY, "良品の率"), ("eff", BLUE, "効率（3つの掛け算）")]:
        ax.plot(ss.setting, ss[c] * 100, color=col, lw=2 if c == "eff" else 1.4, marker="o", ms=3, label=lab)
        bx = best(ss, c); by = float(ss.loc[ss.setting == bx, c].iloc[0]) * 100
        ax.scatter([bx], [by], s=70, facecolor="none", edgecolor=col, lw=1.6, zorder=5)
    ax.axvline(eff_best, color=BLUE, lw=.8, ls=":")
    ax.set_ylim(0, 105); ax.set_xlabel("速さの設定（仕様の速さに対する割合）"); ax.set_ylabel("%（4,000日の平均）")
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncol=2)
    ax.set_title("○がそれぞれの率のいちばん高い設定。効率の山は速さの率の山より左", fontsize=11)
    save(fig, "a1360_rates_by_setting.png", SRC)

    # ---- 図2：それぞれの率でいちばん良い設定にしたときの1日の良品の数 ----
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    labs = ["稼働の率がいちばん高い設定", "速さの率がいちばん高い設定", "良品の率がいちばん高い設定", "効率がいちばん高い設定"]
    vals = [best_tab[c]["good_per_day"] for c in ["A", "P", "Q", "eff"]]
    sets = [best_tab[c]["best_setting"] for c in ["A", "P", "Q", "eff"]]
    cols = [GREEN, ORANGE, GRAY, BLUE]
    ax.barh(labs[::-1], vals[::-1], color=cols[::-1])
    for i, (v, s_) in enumerate(zip(vals[::-1], sets[::-1])):
        ax.text(v + 400, i, f"{v:,.1f}個（設定{s_:.3f}）", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.35); ax.set_xlabel("1日の良品の数（4,000日の平均、個）")
    ax.set_title("1つの率を最大にする設定は、良品の数が最大の設定と一致しなかった", fontsize=11)
    save(fig, "a1360_good_by_choice.png", SRC)

    # ---- 図3：27通りでの「速さの率の山 − 効率の山」の離れ ----
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    gaps = np.round(np.arange(0, 0.1501, 0.025), 3)
    cnt = [int((np.round(grid.gap_P_minus_eff, 3) == g_).sum()) for g_ in gaps]
    ax.bar(np.arange(len(gaps)), cnt, color=BLUE, width=.6)
    for i_, c_ in enumerate(cnt):
        ax.text(i_, c_ + .15, f"{c_}通り", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(gaps))); ax.set_xticklabels([f"{g_:.3f}" for g_ in gaps])
    ax.set_xlabel("速さの率がいちばん高い設定 − 効率がいちばん高い設定"); ax.set_ylabel("置き方の数")
    ax.set_ylim(0, max(cnt) + 1.5)
    ax.set_title("置き方を変えた27通り（式で計算）：速さの率の山は効率の山と同じか速い側", fontsize=11)
    save(fig, "a1360_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
