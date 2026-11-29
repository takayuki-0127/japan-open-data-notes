"""1449 2回目・3回目の訪問の不在率が1回目より高いのは、配り方が悪いからか、家にいないことの多い届け先が残るからか？（架空のデータ）

作成者が置いた架空の配送の記録。届け先は2万。届け先 i の「訪問したときに家にいない確率」q_i を、
平均 m（基本0.2）・ばらつきの度合い kappa（基本4。小さいほど届け先どうしの差が大きい）の 0〜1 の分布から引く
（形は a＝m×kappa、b＝(1−m)×kappa の山の形の分布）。
荷物は1届け先1個。1回目の訪問で不在なら次の日に2回目、また不在なら次の日に3回目を回る。
日が違えば、不在かどうかは届け先の q_i だけで決まり、互いに関係しないと置く。
配り方の差 delta（基本0）を、2回目・3回目の不在の確率に足す（−0.05・0・+0.05 の3通り）。
過去の記録：届け先ごとに、これまでの荷物の1回目の訪問の結果を K 回（3・10・30回）持っていると置き、
過去に不在だった回数でそろえた見込みと、2回目の不在率を比べる。
基本は2万届け先×20回。確かめ：m（0.1・0.2・0.3）×kappa（1・4・16・差なし）の12通り（式と、各10回の乱数）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1449
SRC = "架空の配送の記録（作成者が置いた届け先ごとの不在の確率からの乱数、seed 1449）"
N, REPS = 20000, 20
M_BASE, KAPPA_BASE = 0.2, 4.0
DELTAS = [-0.05, 0.0, 0.05]
PAST_KS = [3, 10, 30]


def r(x, d=4):
    return round(float(x), d) + 0.0


def draw_q(rng, n, m, kappa):
    if kappa is None:
        return np.full(n, m)
    return rng.beta(m * kappa, (1 - m) * kappa, n)


def formula(m, kappa):
    """差のない配り方（delta=0）での1〜3回目の不在率（式どおり）"""
    if kappa is None:
        return m, m, m
    a, b = m * kappa, (1 - m) * kappa
    return a / (a + b), (a + 1) / (a + b + 1), (a + 2) / (a + b + 2)


def run(rng, m, kappa, delta, past_max=30):
    q = draw_q(rng, N, m, kappa)
    past = rng.random((N, past_max)) < q[:, None]
    q2 = np.clip(q + delta, 0, 1)
    v1 = rng.random(N) < q
    v2 = v1 & (rng.random(N) < q2)
    v3 = v2 & (rng.random(N) < q2)
    return q, past, v1, v2, v3


def rates(v1, v2, v3):
    return v1.mean(), v2.sum() / v1.sum(), v3.sum() / v2.sum()


def adjusted_expect(past, v1, K):
    """過去 K 回のうち不在だった回数で届け先をそろえ、その組の1回目の不在率で2回目の顔ぶれの見込みを出す"""
    k = past[:, :K].sum(1)
    r1 = np.zeros(K + 1)
    for j in range(K + 1):
        sel = k == j
        r1[j] = v1[sel].mean() if sel.any() else 0.0
    return r1[k[v1]].mean()


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n_destinations": N, "reps": REPS, "m_base": M_BASE, "kappa_base": KAPPA_BASE}
    f1, f2, f3 = formula(M_BASE, KAPPA_BASE)
    res["formula_base"] = {"visit1": r(f1), "visit2": r(f2), "visit3": r(f3)}

    # 基本：delta 3通り × 20回
    rows = []
    one = None
    for delta in DELTAS:
        for rep in range(REPS):
            q, past, v1, v2, v3 = run(rng, M_BASE, KAPPA_BASE, delta)
            a1, a2, a3 = rates(v1, v2, v3)
            q20 = np.quantile(q, 0.8)
            row = {"delta": delta, "rep": rep, "visit1": a1, "visit2": a2, "visit3": a3,
                   "mix_only_visit2": q[v1].mean(), "mix_only_visit3": q[v2].mean(),
                   "share_top20_all": (q >= q20).mean(), "share_top20_visit2": (q[v1] >= q20).mean(),
                   "share_top20_visit3": (q[v2] >= q20).mean()}
            for K in PAST_KS:
                row[f"adj_past{K}"] = adjusted_expect(past, v1, K)
            rows.append(row)
            if delta == 0.0 and rep == 0:
                one = (q, past, v1, v2, v3)
    df = pd.DataFrame(rows)
    g = df.groupby("delta").mean(numeric_only=True)
    lo = df.groupby("delta").min(numeric_only=True)
    hi = df.groupby("delta").max(numeric_only=True)
    summ = []
    for delta in DELTAS:
        x = g.loc[delta]
        d = {"delta": delta, "visit1": r(x.visit1), "visit2": r(x.visit2), "visit3": r(x.visit3),
             "visit2_min": r(lo.loc[delta].visit2), "visit2_max": r(hi.loc[delta].visit2),
             "mix_only_visit2": r(x.mix_only_visit2), "mix_only_visit3": r(x.mix_only_visit3),
             "rise2_total": r(x.visit2 - x.visit1), "rise2_mix": r(x.mix_only_visit2 - x.visit1),
             "rise2_delivery": r(x.visit2 - x.mix_only_visit2),
             "share_top20_all": r(x.share_top20_all), "share_top20_visit2": r(x.share_top20_visit2),
             "share_top20_visit3": r(x.share_top20_visit3)}
        for K in PAST_KS:
            d[f"adj_past{K}"] = r(x[f"adj_past{K}"])
            d[f"left_after_adj_past{K}"] = r(x.visit2 - x[f"adj_past{K}"])
        summ.append(d)
    pd.DataFrame(summ).to_csv(RES / "by_delivery_diff.csv", index=False)
    res["by_delivery_diff"] = summ

    # 確かめ：m × kappa の12通り
    grid = []
    for m in [0.1, 0.2, 0.3]:
        for kappa in [1.0, 4.0, 16.0, None]:
            e1, e2, e3 = formula(m, kappa)
            s = []
            for rep in range(10):
                q, past, v1, v2, v3 = run(rng, m, kappa, 0.0, past_max=10)
                s.append(list(rates(v1, v2, v3)) + [v2.sum() / v1.sum() - adjusted_expect(past, v1, 10)])
            s = np.array(s).mean(0)
            grid.append({"m": m, "kappa": "差なし" if kappa is None else kappa,
                         "formula_visit1": r(e1), "formula_visit2": r(e2), "formula_visit3": r(e3),
                         "sim_visit1": r(s[0]), "sim_visit2": r(s[1]), "sim_visit3": r(s[2]),
                         "ratio_visit2_to_visit1": r(e2 / e1, 3), "ratio_visit3_to_visit1": r(e3 / e1, 3),
                         "left_after_adj_past10": r(s[3])})
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid12.csv", index=False)
    het = gd[gd.kappa != "差なし"]
    res["grid12"] = {"ratio2_min": float(het.ratio_visit2_to_visit1.min()),
                     "ratio2_max": float(het.ratio_visit2_to_visit1.max()),
                     "ratio3_min": float(het.ratio_visit3_to_visit1.min()),
                     "ratio3_max": float(het.ratio_visit3_to_visit1.max()),
                     "no_diff_ratio2": [float(v) for v in gd[gd.kappa == "差なし"].ratio_visit2_to_visit1],
                     "max_abs_formula_vs_sim_visit2": r((gd.formula_visit2 - gd.sim_visit2).abs().max()),
                     "left_after_adj_past10_min": r(het.left_after_adj_past10.min()),
                     "left_after_adj_past10_max": r(het.left_after_adj_past10.max())}

    # data：1回目の届け先
    q, past, v1, v2, v3 = one
    pd.DataFrame({"dest_id": np.arange(1, N + 1), "absent_prob": np.round(q, 4),
                  "past10_absent": past[:, :10].sum(1), "visit1_absent": v1.astype(int),
                  "visit2_absent": np.where(v1, v2.astype(int), -1), "visit3_absent": np.where(v2, v3.astype(int), -1)}
                 ).to_csv(DATA / "destinations_one_run.csv", index=False)
    res["one_run"] = {"visit1_n": int(N), "visit2_n": int(v1.sum()), "visit3_n": int(v2.sum()),
                      "visit1": r(v1.mean()), "visit2": r(v2.sum() / v1.sum()), "visit3": r(v3.sum() / v2.sum())}

    # 図1：訪問の回ごとの不在率（delta 3通り）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    w = 0.26
    cols = [GREEN, BLUE, ORANGE]
    labs = {-0.05: "2回目からは不在が0.05減る配り方", 0.0: "配り方の差なし", 0.05: "2回目からは不在が0.05増える配り方"}
    for i, delta in enumerate(DELTAS):
        x = g.loc[delta]
        vals = [x.visit1, x.visit2, x.visit3]
        b = ax.bar(np.arange(3) + (i - 1) * w, vals, w, color=cols[i], label=labs[delta])
        for xx, v in zip(np.arange(3) + (i - 1) * w, vals):
            ax.text(xx, v + 0.008, f"{v*100:.2f}%", ha="center", fontsize=7.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1回目の訪問", "2回目の訪問", "3回目の訪問"])
    ax.set_ylim(0, 0.62)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_ylabel("その回の訪問の不在率")
    ax.set_title("配り方の差がなくても、2回目・3回目の不在率は上がった")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1449_visit_rates.png", "出典：" + SRC + "。2万届け先×20回の平均")

    # 図2：過去の記録でそろえた見込みを引いたあとに残る差
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labsK = [f"過去{K}回で\nそろえる" for K in PAST_KS]
    for i, delta in enumerate([0.0, 0.05]):
        x = g.loc[delta]
        vals = [round(x.visit2 - x.visit1, 4)] + [round(x.visit2 - x[f"adj_past{K}"], 4) for K in PAST_KS]
        xs = np.arange(4) + (i - 0.5) * 0.36
        ax.bar(xs, vals, 0.36, color=[BLUE, ORANGE][i], label=labs[delta])
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.004, f"{v*100:+.2f}", ha="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axhline(0.05, color=ORANGE, lw=1, ls="--", label="置いた配り方の差（+5ポイント）")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["そろえない\n（1回目との差）"] + labsK)
    ax.set_ylim(0, 0.245)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}"))
    ax.set_ylabel("2回目の不在率 − 見込み（ポイント）")
    ax.set_title("過去の不在の回数でそろえても、顔ぶれの分が残った")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1449_after_adjust.png", "出典：" + SRC + "。2万届け先×20回の平均")

    # 図3：届け先どうしの差の大きさと、2回目÷1回目
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labk = ["1（差が大きい）", "4（基本）", "16", "差なし"]
    for i, m in enumerate([0.1, 0.2, 0.3]):
        sub = gd[gd.m == m]
        xs = np.arange(4) + (i - 1) * 0.26
        ax.bar(xs, sub.ratio_visit2_to_visit1, 0.26, color=[LIGHT, BLUE, INK][i], label=f"1回目の不在率 {m*100:.0f}%")
        for xx, v in zip(xs, sub.ratio_visit2_to_visit1):
            ax.text(xx, v + 0.05, f"{v:g}", ha="center", fontsize=7.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labk)
    ax.set_xlabel("届け先どうしの差の置き方（ばらつきの度合い）")
    ax.set_ylabel("2回目の不在率 ÷ 1回目（倍）")
    ax.set_ylim(0, 6.2)
    ax.set_title("届け先どうしの差が大きいほど、2回目の率は上がった（式どおり）")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "a1449_grid.png", "出典：" + SRC + "。配り方の差なし、式の値")

    res["run_sec"] = round(time.time() - t0, 1)
    (RES / "a1449_main.json").write_text(json.dumps({k: v for k, v in res.items() if k != "run_sec"},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
