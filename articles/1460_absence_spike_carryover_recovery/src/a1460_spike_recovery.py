"""1460 不在率が1日だけ高かった日のあと、持ち越した荷物で次の日からの荷物が増え、元の量に戻るまで何日かかるのか？（架空のデータ）

作成者が置いた架空の1つの配送の拠点（1つの置き方ごとに2,000通りの日々、1通りは80日）。
置いたもの（基本）：
  - 新しく来る荷物：1日平均100個（日ごとに平均のまわりに散らばる数の乱数。散らばりの大きさは約10個）
  - 1日に回れる訪問の数：130回（拠点の全部の車の合計）。回りきれない荷物は次の日に残す。どの荷物も不在の確率は同じなので、回る順は数に効かない
  - 不在の確率：ふだんは15%。不在の荷物は次の日にもう一度回る（再配達の依頼は全部その日のうちに来ると置いた）。送り主に戻る荷物は入れていない
  - 21日目の1日だけ、不在の確率が40%になる
  - ふだんの1日に要る訪問の数の見込みは 100÷(1−0.15)＝117.65回で、回れる数130回の90.5%
比べ方：同じ乱数（来る荷物の数・不在のくじ）で、21日目が高い日々と高くない日々を並べて流し、
  1日の終わりに残っている荷物（次の日に回す荷物）の数が同じに戻るまでの日数を数える（同じに戻れば、その後はずっと同じ）。
目安の式：21日目に増えた残りの荷物 ÷ (1−0.15) ÷ （130 − 117.65）。
確かめ：回れる数（125・130・140回）× 21日目の不在（25・40・60%）× 来る荷物の散らばり（なし・約10個・約20個）の27通り（各2,000通り）。seed 1460
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1460
SRC = "出典：架空の配送の拠点（作成者が置いた来る荷物の数・回れる数・不在の確率からの乱数、seed 1460）"
R, DAYS, SPIKE = 2000, 80, 21
LAM, P0 = 100, 0.15
MAXV = 150  # 1日に回れる数（最大140回）より多ければよい


def r(x, d=2):
    return round(float(x), d) + 0.0


def arrivals(rng, spread):
    if spread == "なし":
        return np.full((DAYS, R), LAM)
    if spread == "約10個":
        return rng.poisson(LAM, (DAYS, R))
    return np.maximum(0, np.round(rng.normal(LAM, 20, (DAYS, R)))).astype(int)


def run(arr, U, cap, p_spike, spike=True):
    """1日の終わりに残っている荷物（次の日に回す荷物）と、その日の訪問の数・不在の数"""
    left = np.zeros(R, dtype=int)
    L, V, A = np.zeros((DAYS, R), int), np.zeros((DAYS, R), int), np.zeros((DAYS, R), int)
    idx = np.arange(MAXV)
    for d in range(DAYS):
        pend = left + arr[d]
        v = np.minimum(pend, cap)
        p = p_spike if (spike and d + 1 == SPIKE) else P0
        # 訪問した順に、同じくじ U[d] を当てる（訪問の数が違っても、同じ順番の訪問は同じくじ）
        ab = ((U[d] < p) & (idx[None, :] < v[:, None])).sum(1)
        left = pend - v + ab
        L[d], V[d], A[d] = left, v, ab
    return L, V, A


def recover_days(Ls, Lb):
    """21日目のあと、残りの荷物が高くない日々と同じに戻るまでの日数（21日目の次の日を1日目と数える）。80日目までに戻らなければ nan"""
    diff = Ls[SPIKE - 1:] - Lb[SPIKE - 1:]  # 0行目＝21日目の終わり
    out = np.full(R, np.nan)
    for j in range(R):
        z = np.nonzero(diff[:, j] == 0)[0]
        if len(z):
            out[j] = z[0]
    return out, diff


def one(rng, cap=130, p_spike=0.40, spread="約10個"):
    arr = arrivals(rng, spread)
    U = rng.random((DAYS, R, MAXV)).astype(np.float32)
    Ls, Vs, As = run(arr, U, cap, p_spike, True)
    Lb, Vb, Ab = run(arr, U, cap, p_spike, False)
    days, diff = recover_days(Ls, Lb)
    need = LAM / (1 - P0)
    extra0 = diff[0].mean()
    est = extra0 / (1 - P0) / (cap - need)
    pre = Lb[SPIKE - 2]  # 20日目の終わりの残り（高くない日々）
    over_cap = Lb[SPIKE - 1:SPIKE + 29] + arr[SPIKE:SPIKE + 30] >= cap  # 高くない日々でも回りきれない日
    return dict(days=days, diff=diff, Vs=Vs, Vb=Vb, Ls=Ls, Lb=Lb, arr=arr,
                summary=dict(capacity=cap, spike_absent_pct=r(100 * p_spike, 0), arrival_spread=spread,
                             utilization_pct=r(100 * need / cap, 1),
                             extra_left_spike_day_mean=r(extra0, 2),
                             simple_estimate_days=r(est, 2),
                             recover_days_mean=r(np.nanmean(days), 2), recover_days_median=r(np.median(np.where(np.isnan(days), np.inf, days)), 1),
                             recover_days_p90=r(np.percentile(np.where(np.isnan(days), np.inf, days), 90), 1),
                             recover_days_max=r(np.nanmax(days), 0),
                             not_recovered_in_59_days_pct=r(100 * np.mean(np.isnan(days)), 2),
                             recovered_next_day_pct=r(100 * np.mean(days == 1), 2),
                             extra_visits_total_mean=r((Vs - Vb)[SPIKE:].sum(0).mean(), 2),
                             base_days_full_pct=r(100 * over_cap.mean(), 2),
                             need_visits_per_day=r(need, 2), slack_visits_per_day=r(cap - need, 2),
                             mean_over_estimate=r(np.nanmean(days) / est, 2),
                             pre_spike_left_all_equal=bool((Ls[:SPIKE - 1] == Lb[:SPIKE - 1]).all()),
                             base_left_over_absent_day20_mean=r(pre.mean(), 2)))


def main():
    rng = np.random.default_rng(SEED)
    base = one(rng)
    s = base["summary"]
    days = base["days"]
    # 日数の分布
    vc = pd.Series(days).value_counts(dropna=False).sort_index()
    dist = pd.DataFrame(dict(recover_days=[("not_recovered" if np.isnan(k) else int(k)) for k in vc.index],
                             runs=vc.values, share_pct=[r(100 * v / R) for v in vc.values]))
    dist.to_csv(RES / "recover_days_dist.csv", index=False)
    # 21日目からの日ごとの平均（高い日々 − 高くない日々）
    rows = []
    for k in range(0, 15):
        d = SPIKE - 1 + k
        rows.append(dict(day=d + 1, days_after_spike=k, visits_spike=r(base["Vs"][d].mean()), visits_base=r(base["Vb"][d].mean()),
                         extra_visits_mean=r((base["Vs"][d] - base["Vb"][d]).mean()),
                         left_spike=r(base["Ls"][d].mean()), left_base=r(base["Lb"][d].mean()),
                         extra_left_mean=r((base["Ls"][d] - base["Lb"][d]).mean()),
                         still_different_pct=r(100 * np.mean(base["Ls"][d] != base["Lb"][d]))))
    byday = pd.DataFrame(rows)
    byday.to_csv(RES / "by_day_after_spike.csv", index=False)
    # データ：1通り目の日々
    j = 0
    pd.DataFrame(dict(day=np.arange(1, DAYS + 1), new_parcels=base["arr"][:, j],
                      visits_with_spike=base["Vs"][:, j], left_with_spike=base["Ls"][:, j],
                      visits_without_spike=base["Vb"][:, j], left_without_spike=base["Lb"][:, j])).to_csv(
        DATA / "run1_days.csv", index=False)

    # 確かめ 27通り
    rg = np.random.default_rng(SEED + 1)
    grid = []
    for cap in [125, 130, 140]:
        for ps in [0.25, 0.40, 0.60]:
            for sp in ["なし", "約10個", "約20個"]:
                grid.append(one(rg, cap=cap, p_spike=ps, spread=sp)["summary"])
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid27.csv", index=False)
    main_ = dict(runs=R, days=DAYS, spike_day=SPIKE, base=s,
                 grid=dict(median_min=r(g.recover_days_median.min(), 1), median_max=r(g.recover_days_median.max(), 1),
                           p90_min=r(g.recover_days_p90.min(), 1), p90_max=r(g.recover_days_p90.max(), 1),
                           mean_over_estimate_min=r((g.recover_days_mean / g.simple_estimate_days).min(), 2),
                           mean_over_estimate_max=r((g.recover_days_mean / g.simple_estimate_days).max(), 2),
                           by_capacity={str(c): dict(median_min=r(v.recover_days_median.min(), 1), median_max=r(v.recover_days_median.max(), 1),
                                                     p90_min=r(v.recover_days_p90.min(), 1), p90_max=r(v.recover_days_p90.max(), 1))
                                        for c, v in g.groupby("capacity")},
                           not_recovered_max_pct=r(g.not_recovered_in_59_days_pct.max(), 2)))
    with open(RES / "a1460_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1)

    # 図1：21日目からの訪問の数の増え
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    ax.bar(byday.days_after_spike, byday.extra_left_mean, color=BLUE)
    for x_, v in zip(byday.days_after_spike, byday.extra_left_mean):
        if v >= 0.05:
            ax.text(x_, v + 0.3, f"{v:g}", ha="center", fontsize=7)
    ax.set_xlabel("21日目からの日数（0＝21日目）"); ax.set_ylabel("増えた残りの荷物（個、平均）")
    ax.set_ylim(0, byday.extra_left_mean.max() * 1.15)
    ax.set_title("1日の終わりに残る荷物の増え", fontsize=11)
    ax = axs[1]
    ax.plot(byday.days_after_spike, byday.still_different_pct, "-o", color=ORANGE, ms=4)
    for x_, v in zip(byday.days_after_spike[:9], byday.still_different_pct[:9]):
        ax.text(x_ + 0.15, v + 2, f"{v:g}", fontsize=7)
    ax.set_ylim(0, 105); ax.set_xlabel("21日目からの日数（0＝21日目）")
    ax.set_ylabel("まだ元の量に戻っていない割合（%）")
    ax.set_title("元の量に戻っていない日々の割合", fontsize=11)
    fig.tight_layout()
    save(fig, "a1460_after_spike.png", SRC + "　基本の置き方、2,000通りの平均")
    # 図2：戻るまでの日数の分布
    dd = dist[dist.recover_days != "not_recovered"].copy()
    dd["recover_days"] = dd.recover_days.astype(int)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(dd.recover_days, dd.share_pct, color=BLUE)
    for x_, v in zip(dd.recover_days, dd.share_pct):
        if v >= 0.5:
            ax.text(x_, v + 0.4, f"{v:g}", ha="center", fontsize=7,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=5)
    ax.axvline(s["simple_estimate_days"], color=ORANGE, ls="--", lw=1.2, zorder=1)
    ax.text(s["simple_estimate_days"] + 0.2, dd.share_pct.max() * 1.1, f"目安の式 {s['simple_estimate_days']:g}日", color=ORANGE, fontsize=8)
    ax.set_xlabel("元の量に戻るまでの日数（21日目の次の日を1日目）"); ax.set_ylabel("2,000通りのうちの割合（%）")
    ax.set_ylim(0, dd.share_pct.max() * 1.2)
    ax.set_title("戻るまでの日数は、目安の式より長いほうへ広がる")
    save(fig, "a1460_recover_dist.png", SRC + "　基本の置き方、2,000通り")
    # 図3：27通り
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xx = np.arange(len(g))
    ax.bar(xx - 0.27, g.simple_estimate_days, 0.27, color=GRAY, label="目安の式")
    ax.bar(xx, g.recover_days_median, 0.27, color=BLUE, label="中央値")
    ax.bar(xx + 0.27, g.recover_days_p90, 0.27, color=ORANGE, label="長いほうから1割の日数")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{c}回/{p:g}%/{sp}" for c, p, sp in zip(g.capacity, g.spike_absent_pct, g.arrival_spread)], rotation=90, fontsize=7)
    ax.set_ylabel("元の量に戻るまでの日数")
    ax.set_xlabel("1日に回れる数 / 21日目の不在 / 来る荷物の散らばり")
    ax.set_title("27通りの置き方での、元の量に戻るまでの日数")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_ylim(0, g.recover_days_p90.max() * 1.1)
    save(fig, "a1460_grid.png", SRC + "　27通り、各2,000通り", y=-0.22)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(dist.head(30).to_string()); print(byday.to_string()); print(g.to_string())


if __name__ == "__main__":
    main()
