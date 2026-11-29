"""1538 1人で来る客の割合の多い公演ほど埋まり率が高く出るのは、その公演の人気が高いからなのか、1人の客がすき間を埋めるからなのか？（架空のデータ）

企画62 の共通の場（架空のホール20列×30席、左8・中14・右8の3区画、来る人の合計は平均で席の数の1.1倍＝660人、
組の数はでたらめに来るときの振れ方、来る順はでたらめ。組は座れる並びのうち点の平均がいちばん高い並びを選ぶ）。
組の人数の割合のうち1人の組の割合だけを10〜50%に変え、残りの2人・3人・4人は共通の場の 45:10:20 の比のまま分ける。
「人気」は来る人の合計（席の数の何倍か）と置き、1人の組の割合とは別に決める。1公演を1万回。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import make_groups, simulate, SEATS

SEED = 1538
SRC = "出典：架空のホールの指定席（作成者が置いた組の人数・来る人の数・席の選び方からの乱数、seed 1538）"
R = 10000
ROWS = 20; CAP = ROWS * SEATS
P1_LIST = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
BASE_RATIO = 1.1
CURVE_RATIOS = [1.15, 1.2, 1.25, 1.3, 1.4]
ROB_RATIOS = [0.9, 1.0, 1.3]; ROB_P1 = [0.10, 0.25, 0.50]
REST = np.array([0.45, 0.10, 0.20])
SIZES = np.arange(1, 5)


def r2(x, n=2):
    return round(float(x), n)


def probs(p1):
    return np.r_[p1, REST / REST.sum() * (1 - p1)]


def summarize(res, p1, ratio):
    sold = res["sold"]; balk = res["balk"]; came = res["came"]
    persons = (came * SIZES).sum(1); bp = (balk * SIZES).sum(1)
    return {"p1_pct": int(round(p1 * 100)), "demand_ratio": ratio, "mean_group_size": r2((probs(p1) * SIZES).sum(), 4),
            "groups_mean": r2(came.sum(1).mean(), 1), "persons_mean": r2(persons.mean(), 1),
            "fill_pct": r2(sold.mean() / CAP * 100, 3), "unsold_seats": r2((CAP - sold).mean(), 2),
            "iso_seats": r2(res["iso"].mean(), 2), "all_sold_share_pct": r2((sold == CAP).mean() * 100, 2),
            "balked_groups_pct": r2(balk.sum() / came.sum() * 100, 2),
            "balked_persons_pct": r2(bp.sum() / persons.sum() * 100, 2),
            "balked_4p_pct": r2(balk[:, 3].sum() / came[:, 3].sum() * 100, 2)}


def one(p1, ratio, seed):
    rng = np.random.default_rng(seed)
    g, offs = make_groups(rng, R, ratio * CAP, probs=probs(p1))
    return summarize(simulate(ROWS, g, offs), p1, ratio)


def mixed(seed):
    """1万公演：1人の組の割合を10〜50%、来る人を席の0.9〜1.3倍から、公演ごとに別々に一様に引く"""
    rng = np.random.default_rng(seed)
    p1 = rng.uniform(0.10, 0.50, R); ratio = rng.uniform(0.9, 1.3, R)
    pr = np.stack([probs(p) for p in p1])
    lam = ratio * CAP / (pr * SIZES).sum(1)
    n = rng.poisson(lam)
    offs = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    rep = np.repeat(np.arange(R), n)
    cum = np.cumsum(pr, 1)[rep]
    u = rng.uniform(size=len(rep))
    g = (1 + (u[:, None] > cum[:, :3]).sum(1)).astype(np.int64)
    res = simulate(ROWS, g, offs)
    fill = res["sold"] / CAP * 100
    df = pd.DataFrame({"perf": np.arange(1, R + 1), "p1_pct": np.round(p1 * 100, 3), "demand_ratio": np.round(ratio, 4),
                       "groups": n, "sold_seats": res["sold"], "fill_pct": np.round(fill, 3)})
    return df


def main():
    a = pd.DataFrame([one(p1, BASE_RATIO, SEED * 100 + i) for i, p1 in enumerate(P1_LIST)])
    a.to_csv(RES / "by_p1.csv", index=False)

    # 1人の組10%の公演で、来る人を増やしたときの埋まり率（読み替えの物差し）
    curve = [a[a.p1_pct == 10].iloc[0].to_dict()] + [one(0.10, r, SEED * 100 + 20 + i) for i, r in enumerate(CURVE_RATIOS)]
    curve = pd.DataFrame(curve)
    curve.to_csv(RES / "curve_p1_10.csv", index=False)
    cx, cy = curve.demand_ratio.values, curve.fill_pct.values
    equiv = []
    for _, row in a.iterrows():
        f = row.fill_pct
        if f <= cy[0]:
            e = BASE_RATIO
        elif f > cy.max():
            e = None
        else:
            k = int(np.argmax(cy >= f))
            e = cx[k - 1] + (f - cy[k - 1]) / (cy[k] - cy[k - 1]) * (cx[k] - cx[k - 1])
        equiv.append({"p1_pct": int(row.p1_pct), "fill_pct": row.fill_pct,
                      "same_fill_ratio_if_p1_10": None if e is None else r2(e, 3)})
    equiv = pd.DataFrame(equiv)
    equiv.to_csv(RES / "same_fill_ratio.csv", index=False)

    rob = []
    for i, ratio in enumerate(ROB_RATIOS):
        for j, p1 in enumerate(ROB_P1):
            rob.append(one(p1, ratio, SEED * 100 + 40 + i * 10 + j))
    rob = pd.DataFrame(rob + [r for r in a.to_dict("records") if r["p1_pct"] in (10, 25, 50)])
    rob = rob.sort_values(["demand_ratio", "p1_pct"]); rob.to_csv(RES / "robust.csv", index=False)

    mx = mixed(SEED * 100 + 90)
    mx.to_csv(DATA / "performances_mixed.csv", index=False)
    lo = mx[mx.p1_pct <= 20]; hi = mx[mx.p1_pct >= 40]
    mxs = {"n_low_p1": len(lo), "n_high_p1": len(hi),
           "fill_low_p1": r2(lo.fill_pct.mean(), 3), "fill_high_p1": r2(hi.fill_pct.mean(), 3),
           "fill_diff_points": r2(hi.fill_pct.mean() - lo.fill_pct.mean(), 3),
           "demand_low_p1": r2(lo.demand_ratio.mean(), 4), "demand_high_p1": r2(hi.demand_ratio.mean(), 4),
           "corr_fill_p1": r2(np.corrcoef(mx.fill_pct, mx.p1_pct)[0, 1], 3),
           "corr_fill_demand": r2(np.corrcoef(mx.fill_pct, mx.demand_ratio)[0, 1], 3),
           "corr_p1_demand": r2(np.corrcoef(mx.p1_pct, mx.demand_ratio)[0, 1], 3)}
    # 来る人が席より多い公演（1.1倍以上）だけ
    m2 = mx[mx.demand_ratio >= 1.1]; lo2 = m2[m2.p1_pct <= 20]; hi2 = m2[m2.p1_pct >= 40]
    mxs.update({"over_n_low": len(lo2), "over_n_high": len(hi2), "over_fill_low": r2(lo2.fill_pct.mean(), 3),
                "over_fill_high": r2(hi2.fill_pct.mean(), 3),
                "over_unsold_low": r2(CAP - lo2.sold_seats.mean(), 2), "over_unsold_high": r2(CAP - hi2.sold_seats.mean(), 2),
                "over_demand_low": r2(lo2.demand_ratio.mean(), 4), "over_demand_high": r2(hi2.demand_ratio.mean(), 4)})
    main_json = {"by_p1_at_1_1": a.to_dict("records"), "same_fill_ratio": equiv.to_dict("records"),
                 "mixed_10000_performances": mxs, "reps": R, "seed": SEED}
    (RES / "a1538_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1))

    # 図1：1人の組の割合と売れ残った席（来る人は同じ1.1倍）
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    lab = [f"{p}%" for p in a.p1_pct]
    ax.bar(lab, a.unsold_seats, color=[ORANGE if p == 25 else BLUE for p in a.p1_pct])
    for x, v in enumerate(a.unsold_seats):
        ax.text(x, v, f"{v:.2f}席", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, a.unsold_seats.max() * 1.2)
    ax.set_xlabel("1人の組の割合（橙は共通の場の25%）"); ax.set_ylabel("売れ残った席（600席のうち）")
    ax.set_title("来る人を同じ660人に置いたときの売れ残った席（1万回の平均）")
    save(fig, "a1538_unsold_by_p1.png", SRC)

    # 図2：1人の組10%の公演で来る人を増やしたときの埋まり率と、ほかの割合の埋まり率
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(cx, cy, "-o", color=GRAY, label="1人の組10%で来る人を増やす")
    for _, row in a.iterrows():
        if row.p1_pct in (25, 40, 50):
            ax.axhline(row.fill_pct, color={25: ORANGE, 40: BLUE, 50: GREEN}[int(row.p1_pct)], lw=0.9, ls="--",
                       label=f"1人の組{int(row.p1_pct)}%・1.1倍：{row.fill_pct:.3f}%")
    for xv, yv in zip(cx, cy):
        ax.text(xv + 0.004, yv - 0.04, f"{yv:.3f}", ha="left", va="top", fontsize=7.5)
    ax.set_xlim(1.08, 1.43); ax.set_ylim(98.8, 99.9)
    ax.set_xlabel("来る人（席の数の何倍か）"); ax.set_ylabel("埋まり率（%）")
    ax.set_title("同じ埋まり率に、1人の組10%の公演は来る人が何倍要るか")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "a1538_same_fill.png", SRC)

    # 図3：確かめ（来る人の倍率ごとの売れ残った席）
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    rats = sorted(rob.demand_ratio.unique()); w = 0.26
    for j, (p1, c) in enumerate(zip(ROB_P1, [BLUE, ORANGE, GREEN])):
        v = [rob[(rob.demand_ratio == r) & (rob.p1_pct == int(p1 * 100))].unsold_seats.iloc[0] for r in rats]
        xs = np.arange(len(rats)) + (j - 1) * w
        ax.bar(xs, v, w, color=c, label=f"1人の組{int(p1 * 100)}%")
        for xi, vi in zip(xs, v):
            ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(rats)), [f"{r}倍" for r in rats]); ax.set_ylim(0, 75)
    ax.set_xlabel("来る人（席の数の何倍か）"); ax.set_ylabel("売れ残った席（600席のうち）")
    ax.set_title("来る人の倍率を変えた確かめ（1万回の平均）")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "a1538_robust.png", SRC)
    print(a.to_string()); print(curve.to_string()); print(equiv.to_string()); print(rob.to_string()); print(mxs)


if __name__ == "__main__":
    main()
