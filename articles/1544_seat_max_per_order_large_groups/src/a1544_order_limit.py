"""1544 1回に取れる席の上限を4席から6席に上げると、売れる人数と2人・4人の組の座れずに帰る数はどう動くか（架空のデータ）

共通の場（企画62）のホール・席の選び方・来る人の数（平均660人）はそのまま。
共通の場から変えた所（この場面だけ、共通の場で決めたとおり）：5人・6人の組を足した。
  組の人数の割合：1人22.5%・2人40.5%・3人9%・4人18%・5人5%・6人5%（共通の場の4つを0.9倍して、5人・6人を5%ずつ）。平均2.575人。
上限4席：5人の組は3人＋2人、6人の組は3人＋3人の2つの申し込みに分け、続けて申し込む。
  2つの申し込みは別々に席を選ぶ（1つ目が取れなくても2つ目は申し込み、2つ目が取れなくても1つ目は買う＝基本）。
上限6席：5人・6人の組も1つの申し込みで、6席・5席の並びが要る。
"""
import json, time
import numpy as np
import pandas as pd
from numba import njit
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import ROWS, COLS, BLOCKS, DPRE, CENTER_W, PEOPLE, best_run, place

SEED = 1544
N_REP = 10000
N_REP_ROB = 2000       # 確かめは計算の時間のため2,000回
SIZES6 = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
SRC = "出典：架空のホールの指定席（作成者が置いた組・席の点・申し込みの上限からの乱数、seed 1544）"


def probs_with(big):
    """5人・6人を big ずつ足し、残りを共通の場の割合で分ける"""
    base = np.array([0.25, 0.45, 0.10, 0.20]) * (1 - 2 * big)
    return np.r_[base, big, big]


def make_parties(rng, n_rep, probs):
    lam = PEOPLE / float((SIZES6 * probs).sum())
    n = rng.poisson(lam, n_rep)
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    g = rng.choice(SIZES6, size=int(off[-1]), p=probs).astype(np.int64)
    u = rng.random((g.shape[0], 2))
    return g, u, off


@njit(cache=False)
def where_block(c):
    if c < 8:
        return 0
    if c < 22:
        return 1
    return 2


@njit(cache=False)
def simulate(g, u, off, limit, split_a5, split_a6, all_or_nothing, blocks, dpre, cw):
    n_rep = off.shape[0] - 1
    sold = np.zeros(n_rep)
    away_by = np.zeros((n_rep, 7))            # 組の人数ごとの、1席も取れずに帰った組
    big_stat = np.zeros((n_rep, 6))           # 5・6人：全員・一部だけ・取れず・隣り合って・同じ列の離れた所・別の列
    singles_left = np.zeros(n_rep)            # 売り終わりの、両どなり（区画の端を含む）が埋まった1席の空き
    occ = np.zeros((ROWS, COLS), dtype=np.int64)
    for i in range(n_rep):
        occ[:, :] = 0
        for j in range(off[i], off[i + 1]):
            k = g[j]
            if k <= limit:
                pos = best_run(occ, k, u[j, 0], blocks, dpre, cw)
                if pos < 0:
                    away_by[i, k] += 1
                    if k >= 5:
                        big_stat[i, 2] += 1
                else:
                    place(occ, pos, k, 1)
                    sold[i] += k
                    if k >= 5:
                        big_stat[i, 0] += 1
                        big_stat[i, 3] += 1
                continue
            a = split_a5 if k == 5 else split_a6
            b = k - a
            p1 = best_run(occ, a, u[j, 0], blocks, dpre, cw)
            if p1 >= 0:
                place(occ, p1, a, 1)
            p2 = best_run(occ, b, u[j, 1], blocks, dpre, cw)
            if p2 >= 0:
                place(occ, p2, b, 1)
            if all_or_nothing and (p1 < 0 or p2 < 0):
                if p1 >= 0:
                    place(occ, p1, a, 0)
                if p2 >= 0:
                    place(occ, p2, b, 0)
                p1 = -1
                p2 = -1
            got = 0
            if p1 >= 0:
                got += a
            if p2 >= 0:
                got += b
            sold[i] += got
            if p1 >= 0 and p2 >= 0:
                big_stat[i, 0] += 1
                r1, c1 = p1 // COLS, p1 % COLS
                r2, c2 = p2 // COLS, p2 % COLS
                if r1 == r2 and where_block(c1) == where_block(c2) and (c2 == c1 + a or c1 == c2 + b):
                    big_stat[i, 3] += 1
                elif r1 == r2:
                    big_stat[i, 4] += 1
                else:
                    big_stat[i, 5] += 1
            elif got > 0:
                big_stat[i, 1] += 1
            else:
                big_stat[i, 2] += 1
                away_by[i, k] += 1
        # 1席だけ取り残された空き
        for r in range(ROWS):
            for bb in range(blocks.shape[0]):
                lo, hi = blocks[bb, 0], blocks[bb, 1]
                for c in range(lo, hi):
                    if occ[r, c] == 0:
                        lft = (c == lo) or (occ[r, c - 1] == 1)
                        rgt = (c == hi - 1) or (occ[r, c + 1] == 1)
                        if lft and rgt:
                            singles_left[i] += 1
    return sold, away_by, big_stat, singles_left


def summarize(res, g, off, label):
    sold, away_by, big, single = res
    n_rep = off.shape[0] - 1
    cnt = np.zeros((n_rep, 7))
    for k in range(1, 7):
        cnt[:, k] = np.add.reduceat((g == k).astype(float), off[:-1]) if g.shape[0] else 0
    nbig = cnt[:, 5].sum() + cnt[:, 6].sum()
    return {"case": label,
            "sold_people": round(sold.mean(), 2),
            "fill_pct": round(100 * sold.mean() / 600, 2),
            "away_1": round(away_by[:, 1].mean(), 3), "away_2": round(away_by[:, 2].mean(), 3),
            "away_3": round(away_by[:, 3].mean(), 3), "away_4": round(away_by[:, 4].mean(), 3),
            "away_2and4": round((away_by[:, 2] + away_by[:, 4]).mean(), 3),
            "away_5": round(away_by[:, 5].mean(), 3), "away_6": round(away_by[:, 6].mean(), 3),
            "away_5and6": round((away_by[:, 5] + away_by[:, 6]).mean(), 3),
            "big_parties": round(nbig / n_rep, 3),
            "big_all_seated_pct": round(100 * big[:, 0].sum() / nbig, 2),
            "big_part_only_pct": round(100 * big[:, 1].sum() / nbig, 2),
            "big_none_pct": round(100 * big[:, 2].sum() / nbig, 2),
            "big_together_pct": round(100 * big[:, 3].sum() / nbig, 2),
            "big_same_row_apart_pct": round(100 * big[:, 4].sum() / nbig, 2),
            "big_other_row_pct": round(100 * big[:, 5].sum() / nbig, 2),
            "single_seats_left": round(single.mean(), 2),
            "sold_people_p10": float(np.quantile(sold, 0.1)), "sold_people_p90": float(np.quantile(sold, 0.9))}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pr = probs_with(0.05)
    g, u, off = make_parties(rng, N_REP, pr)
    r6 = simulate(g, u, off, 6, 3, 3, False, BLOCKS, DPRE, CENTER_W)
    r4 = simulate(g, u, off, 4, 3, 3, False, BLOCKS, DPRE, CENTER_W)
    s6 = summarize(r6, g, off, "上限6席")
    s4 = summarize(r4, g, off, "上限4席（3＋2・3＋3に分ける）")
    d_sold = r6[0] - r4[0]
    d_24 = (r6[1][:, 2] + r6[1][:, 4]) - (r4[1][:, 2] + r4[1][:, 4])
    diff = {"case": "上限6席−上限4席"}
    for kk in ("sold_people", "away_1", "away_2", "away_3", "away_4", "away_2and4", "away_5", "away_6", "away_5and6"):
        diff[kk] = round(s6[kk] - s4[kk], 3)
    main_tab = pd.DataFrame([s4, s6, diff])
    main_tab.to_csv(RES / "limit_compare.csv", index=False)

    # 確かめ：5人・6人の割合 × 分け方 × 2つ目が取れないとき
    rob = []
    for big in (0.025, 0.05, 0.10):
        rr = np.random.default_rng(SEED + int(big * 1000))
        gg, uu, oo = make_parties(rr, N_REP_ROB, probs_with(big))
        q6 = summarize(simulate(gg, uu, oo, 6, 3, 3, False, BLOCKS, DPRE, CENTER_W), gg, oo, "6")
        for (a5, a6, sp) in ((3, 3, "3＋2・3＋3"), (4, 4, "4＋1・4＋2")):
            for aon in (False, True):
                q4 = summarize(simulate(gg, uu, oo, 4, a5, a6, aon, BLOCKS, DPRE, CENTER_W), gg, oo, "4")
                rob.append({"big_share_each_pct": big * 100, "split": sp,
                            "if_one_fails": "両方やめる" if aon else "取れた方は買う",
                            "sold_limit4": q4["sold_people"], "sold_limit6": q6["sold_people"],
                            "sold_diff_6_minus_4": round(q6["sold_people"] - q4["sold_people"], 2),
                            "away2and4_limit4": q4["away_2and4"], "away2and4_limit6": q6["away_2and4"],
                            "away2and4_diff_6_minus_4": round(q6["away_2and4"] - q4["away_2and4"], 3),
                            "big_all_seated_limit4_pct": q4["big_all_seated_pct"], "big_all_seated_limit6_pct": q6["big_all_seated_pct"],
                            "big_together_limit4_pct": q4["big_together_pct"],
                            "big_part_only_limit4_pct": q4["big_part_only_pct"]})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    main_json = {"seed": SEED, "n_rep": N_REP, "n_rep_robust": N_REP_ROB, "people_mean": PEOPLE,
                 "probs": dict(zip([f"{k}人" for k in range(1, 7)], [round(float(p), 4) for p in pr])),
                 "mean_size": round(float((SIZES6 * pr).sum()), 3),
                 "groups_mean_expected": round(PEOPLE / float((SIZES6 * pr).sum()), 2),
                 "groups_mean": round(float(np.diff(off).mean()), 2),
                 "limit4": s4, "limit6": s6,
                 "diff_sold_6_minus_4": round(float(d_sold.mean()), 2),
                 "diff_sold_share_6_lower_pct": round(100 * float((d_sold < 0).mean()), 2),
                 "diff_away2and4_6_minus_4": round(float(d_24.mean()), 3),
                 "diff_away2and4_6_lower_pct": round(100 * float((d_24 < 0).mean()), 2),
                 "diff_away2and4_6_higher_pct": round(100 * float((d_24 > 0).mean()), 2),
                 "diff_sold_share_6_higher_pct": round(100 * float((d_sold > 0).mean()), 2),
                 "robust_sold_diff_min": float(rob.sold_diff_6_minus_4.min()), "robust_sold_diff_max": float(rob.sold_diff_6_minus_4.max()),
                 "robust_away24_diff_min": float(rob.away2and4_diff_6_minus_4.min()), "robust_away24_diff_max": float(rob.away2and4_diff_6_minus_4.max())}
    with open(RES / "a1544_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    pd.DataFrame({"order": np.arange(1, off[1] + 1), "party_size": g[:off[1]]}).to_csv(DATA / "parties_perf1.csv", index=False)
    figures(s4, s6, rob)
    print("done", round(time.time() - t0, 1), "sec")


def figures(s4, s6, rob):
    # 図1：組の人数ごとの、座れずに帰った組（1公演あたり）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(1, 7)
    w = 0.38
    v4 = [s4[f"away_{k}"] for k in x]; v6 = [s6[f"away_{k}"] for k in x]
    ax.bar(x - w / 2, v4, w, color=BLUE, label="上限4席（5・6人は2つに分ける）")
    ax.bar(x + w / 2, v6, w, color=ORANGE, label="上限6席（1つで申し込む）")
    for xx, a, b in zip(x, v4, v6):
        ax.text(xx - w / 2, a + 0.3, f"{a:.2f}", ha="center", fontsize=7.5)
        ax.text(xx + w / 2, b + 0.3, f"{b:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}人" for k in x])
    ax.set_xlabel("組の人数（5・6人で上限4席のときは、1席も取れなかった組）")
    ax.set_ylabel("座れずに帰った組（1公演あたり）")
    ax.set_ylim(0, max(v4 + v6) * 1.25)
    ax.set_title("組の人数ごとの、座れずに帰った組")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1544_away_by_size.png", SRC)

    # 図2：5人・6人の組の行き先
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    cats = [("big_together_pct", "全員・隣り合って", BLUE), ("big_same_row_apart_pct", "全員・同じ列の離れた所", LIGHT),
            ("big_other_row_pct", "全員・別の列", GREEN), ("big_part_only_pct", "一部だけ座れた", GRAY), ("big_none_pct", "1席も取れず", ORANGE)]
    for yi, (s, nm) in enumerate(((s4, "上限4席"), (s6, "上限6席"))):
        left = 0
        for key, lab, c in cats:
            v = s[key]
            ax.barh(yi, v, left=left, color=c, label=lab if yi == 0 else None)
            if v >= 4:
                ax.text(left + v / 2, yi, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if c in (BLUE, ORANGE, GREEN, GRAY) else INK)
            left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels(["上限4席", "上限6席"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("5人・6人の組のうちの割合（%）")
    ax.invert_yaxis()
    ax.set_title("5人・6人の組はどう座ったか")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=5)
    save(fig, "a1544_big_parties.png", SRC, y=-0.2)

    # 図3：確かめ（上限6席−上限4席）
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.2))
    lab = [f"5・6人 各{r.big_share_each_pct:g}%・{r.split}\n{r.if_one_fails}" for r in rob.itertuples()]
    y = np.arange(len(rob))
    axs[0].barh(y, rob.sold_diff_6_minus_4, color=BLUE)
    axs[1].barh(y, rob.away2and4_diff_6_minus_4, color=ORANGE)
    for ax, t in ((axs[0], "売れる人数の差（人）"), (axs[1], "2人・4人の座れずに帰る組の差（組）")):
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel(t + "\n上限6席−上限4席")
        ax.invert_yaxis()
    axs[0].set_yticks(y); axs[0].set_yticklabels(lab, fontsize=7)
    axs[1].set_yticks(y); axs[1].set_yticklabels([])
    fig.suptitle("5・6人の割合・分け方・取れないときの決まりを変えた確かめ（12通り）", fontsize=12)
    save(fig, "a1544_robust.png", SRC, y=-0.06)


if __name__ == "__main__":
    main()
