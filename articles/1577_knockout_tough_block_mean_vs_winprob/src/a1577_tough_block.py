"""A1577 あるチームから見て厳しい山かどうかを、同じ山の相手3チームの強さの平均で決めるのと、
そのチームが山を勝ち抜く割合で決めるのとで、判定はどれだけ入れかわるのか

共通の場（企画65）：架空の大人の大会の16チーム。本当の強さは平均0・標準偏差0.6の正規分布から大会ごとに引く。
1試合は強さの差 d から、強い方が 1/(1+exp(-d)) の確率で勝つ。1回負けたら終わりの方式、16の枠にくじ。
山＝準決勝の前までに当たる4チームの区画。あるチームから見て、山の相手3チームのうち1回戦の相手が a、
残りの2チーム b・c の勝者と準々決勝で当たる。山を勝ち抜く割合（式）：
  p(X,a) × { p(b,c) p(X,b) + p(c,b) p(X,c) }
大会ごとに、あるチームの山として起こりうる組み合わせ（ほかの15チームから3チームを選び、そのうち1チームが1回戦の相手：
455組×3＝1,365通り、くじではどれも同じ確率）をすべて並べ、「厳しい山」を
 ①相手3チームの強さの平均が高い方から25%、②勝ち抜く割合が低い方から25% で決めて比べる。
"""
import time
import json
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1577
N_TEAM = 16
SD = 0.6
N_TOURN = 20000
CHUNK = 500
TARGET_RANKS = [1, 4, 8, 12]
SRC = "出典：架空の大人の大会16チーム（作成者が置いた強さ・勝つ確率からの乱数、seed 1577）"

SETS = list(combinations(range(15), 3))
ARR = np.array([(s[i], s[(i + 1) % 3], s[(i + 2) % 3]) for s in SETS for i in range(3)])  # (1回戦の相手, b, c)
SET_ID = np.repeat(np.arange(len(SETS)), 3)


def pw(x, y):
    return 1.0 / (1.0 + np.exp(-(x - y)))


def arrangements(S, rank):
    """各大会で本当の順位 rank のチームについて、1,365通りの山の相手と指標を返す"""
    B = S.shape[0]
    order = np.argsort(-S, axis=1)
    X = order[:, rank - 1]
    x = S[np.arange(B), X][:, None]
    mask = np.ones_like(S, dtype=bool)
    mask[np.arange(B), X] = False
    oth = S[mask].reshape(B, 15)
    a = oth[:, ARR[:, 0]]; b = oth[:, ARR[:, 1]]; c = oth[:, ARR[:, 2]]
    mean3 = (a + b + c) / 3
    pq = pw(x, a) * (pw(b, c) * pw(x, b) + pw(c, b) * pw(x, c))
    mx = np.maximum(np.maximum(a, b), c)
    return x[:, 0], a, mean3, mx, pq


def ranks(metric, rng):
    """各行の小さい方からの順位（0始まり）。同じ値はくじで並べる"""
    key = metric + 1e-9 * rng.random(metric.shape)
    return np.argsort(np.argsort(key, axis=1), axis=1)


def hard_sets(metric, share, high_is_hard, rng):
    """各行で厳しい側 share の組み合わせ（ちょうど round(share×1,365) 通り）を印にする。同じ値はくじで分ける"""
    n = metric.shape[1]
    k = int(round(share * n))
    r = ranks(metric if not high_is_hard else -metric, rng)
    return r < k


def rank_corr(m1, m2, rng):
    r1 = ranks(m1, rng).astype(float); r2 = ranks(m2, rng).astype(float)
    r1 -= r1.mean(axis=1, keepdims=True); r2 -= r2.mean(axis=1, keepdims=True)
    return (r1 * r2).sum(axis=1) / np.sqrt((r1 ** 2).sum(axis=1) * (r2 ** 2).sum(axis=1))


def corr_rows(r1, r2):
    r1 = r1.astype(float); r2 = r2.astype(float)
    r1 -= r1.mean(axis=1, keepdims=True); r2 -= r2.mean(axis=1, keepdims=True)
    return (r1 * r2).sum(axis=1) / np.sqrt((r1 ** 2).sum(axis=1) * (r2 ** 2).sum(axis=1))


def compare(S, rank, share, rng):
    x, a, mean3, mx, pq = arrangements(S, rank)
    n = pq.shape[1]
    k = int(round(share * n))
    rp = ranks(pq, rng)                                    # 勝ち抜く割合の低い方（厳しい方）からの順位
    Hp = rp < k
    out = {}
    for name, m in [("mean3", mean3), ("first_opp", a), ("max_opp", mx)]:
        rm_ = ranks(-m, rng)                               # 物差しで厳しい方からの順位
        H = rm_ < k
        inter = (H & Hp).sum(axis=1)
        out[f"{name}_swap"] = 1 - inter / H.sum(axis=1)     # 物差しで厳しいのに、勝ち抜く割合では厳しい側に入らない
        out[f"{name}_pq_in_hard"] = (pq * H).sum(axis=1) / H.sum(axis=1)
        sw = H & ~Hp
        # 入れかわった山が、勝ち抜く割合の順で厳しい方から何%の位置にあったか（平均）
        out[f"{name}_swapped_pq_position"] = np.where(sw, (rp + 0.5) / n, 0).sum(axis=1) / np.maximum(sw.sum(axis=1), 1)
        out[f"{name}_rank_corr"] = corr_rows(rm_, rp)       # 物差しの厳しい順と勝ち抜く割合の厳しい順の順位相関
        if name == "mean3":
            rmean = rm_
            po = Hp & ~H
            # 入れかわった山の、1回戦の相手の強さ−相手3チームの平均（平均だけで厳しい山／勝ち抜く割合だけで厳しい山）
            out["mean_only_first_minus_mean3"] = np.where(sw, a - mean3, 0).sum(axis=1) / np.maximum(sw.sum(axis=1), 1)
            out["pq_only_first_minus_mean3"] = np.where(po, a - mean3, 0).sum(axis=1) / np.maximum(po.sum(axis=1), 1)
    out["pq_in_pqhard"] = (pq * Hp).sum(axis=1) / Hp.sum(axis=1)
    out["pq_mean"] = pq.mean(axis=1)
    # 相手3チームの組（455組）が同じでも、1回戦の相手の違いで勝ち抜く割合がどれだけ動くか（ポイント）
    pq3 = pq.reshape(pq.shape[0], -1, 3)
    out["within_set_range"] = (pq3.max(axis=2) - pq3.min(axis=2)).mean(axis=1)
    # 平均が真ん中あたり（45〜55%の位置）の山での、勝ち抜く割合のいちばん低い値と高い値
    mid = (rmean >= int(0.45 * n)) & (rmean < int(0.55 * n))
    out["mid_pq_min"] = np.where(mid, pq, np.inf).min(axis=1)
    out["mid_pq_max"] = np.where(mid, pq, -np.inf).max(axis=1)
    return out


def run_compare(S, rank, share, rng):
    acc = {}
    for i in range(0, S.shape[0], CHUNK):
        o = compare(S[i:i + CHUNK], rank, share, rng)
        for k, v in o.items():
            acc.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in acc.items()}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S = rng.normal(0, SD, (N_TOURN, N_TEAM))
    out = {"setting": {"teams": N_TEAM, "sd": SD, "tournaments": N_TOURN, "arrangements_per_team": int(len(ARR)),
                       "hard_share": 0.25, "target_true_ranks": TARGET_RANKS}}

    rows = []
    for r in TARGET_RANKS:
        o = run_compare(S, r, 0.25, rng)
        row = {"true_rank": r}
        for k, v in o.items():
            raw = k.endswith("rank_corr") or k.endswith("minus_mean3")
            row[k] = round(float(v.mean()) * (1 if raw else 100), 4 if raw else 2)
        rows.append(row)
    by_rank = pd.DataFrame(rows)
    by_rank.to_csv(RES / "by_true_rank.csv", index=False)
    out["by_true_rank"] = by_rank.to_dict(orient="records")

    # 実際のくじの山で、勝ち抜く割合の式と流した結果が合うか（全チーム、2万大会）
    slots = np.argsort(rng.random((N_TOURN, N_TEAM)), axis=1)
    st = np.take_along_axis(S, slots, 1)                    # 枠の順の強さ
    # 1回戦
    p1 = pw(st[:, 0::2], st[:, 1::2])
    w1 = rng.random(p1.shape) < p1                          # True なら左が勝つ
    win1 = np.where(w1, slots[:, 0::2], slots[:, 1::2])
    s1 = np.where(w1, st[:, 0::2], st[:, 1::2])
    p2 = pw(s1[:, 0::2], s1[:, 1::2])
    w2 = rng.random(p2.shape) < p2
    win2 = np.where(w2, win1[:, 0::2], win1[:, 1::2])        # 山の勝者（4つ）
    won = np.zeros((N_TOURN, N_TEAM), dtype=bool)
    np.put_along_axis(won, win2, True, 1)
    # 式の値（枠ごと）
    pq_slot = np.zeros((N_TOURN, N_TEAM))
    for q in range(4):
        base = 4 * q
        for i in range(4):
            j = base + (i ^ 1)                               # 1回戦の相手
            o = [base + k for k in range(4) if k not in (i, i ^ 1)]
            xs = st[:, base + i]; a = st[:, j]; b = st[:, o[0]]; c = st[:, o[1]]
            pq_slot[:, base + i] = pw(xs, a) * (pw(b, c) * pw(xs, b) + pw(c, b) * pw(xs, c))
    won_slot = np.take_along_axis(won, slots, 1)
    bins = [0, 0.1, 0.25, 0.4, 0.6, 1.01]
    cal = []
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        m = (pq_slot >= lo_) & (pq_slot < hi_)
        cal.append({"pq_from": lo_, "pq_to": min(hi_, 1.0), "n": int(m.sum()),
                    "formula_mean": round(100 * float(pq_slot[m].mean()), 2),
                    "simulated": round(100 * float(won_slot[m].mean()), 2)})
    cal = pd.DataFrame(cal)
    cal.to_csv(RES / "check_formula_vs_sim.csv", index=False)
    out["check_formula_vs_sim"] = {"formula_mean_all": round(100 * float(pq_slot.mean()), 2),
                                   "simulated_all": round(100 * float(won_slot.mean()), 2)}

    # データ：最初の大会の本当の1位について、1,365通りの山
    x, a, mean3, mx, pq = arrangements(S[:1], 1)
    order = np.argsort(-S[0])
    oth_ids = [t for t in range(N_TEAM) if t != order[0]]
    Hm = hard_sets(mean3, 0.25, True, rng)[0]; Hp = hard_sets(pq, 0.25, False, rng)[0]
    df0 = pd.DataFrame({"first_opp": [oth_ids[i] for i in ARR[:, 0]], "other1": [oth_ids[i] for i in ARR[:, 1]],
                        "other2": [oth_ids[i] for i in ARR[:, 2]],
                        "first_opp_strength": np.round(a[0], 4), "mean3": np.round(mean3[0], 4),
                        "max_opp": np.round(mx[0], 4), "win_block": np.round(pq[0], 4),
                        "hard_by_mean3": Hm.astype(int), "hard_by_win_block": Hp.astype(int)})
    df0.to_csv(DATA / "first_tournament_top_team_blocks.csv", index=False)
    pd.DataFrame({"team": range(N_TEAM), "strength": np.round(S[0], 4),
                  "true_rank": np.argsort(np.argsort(-S[0])) + 1}).to_csv(DATA / "first_tournament_teams.csv", index=False)
    out["first_tournament_top"] = {"strength": round(float(x[0]), 4),
                                   "swap": round(100 * float(1 - (Hm & Hp).sum() / Hm.sum()), 2),
                                   "pq_mean": round(100 * float(pq[0].mean()), 2)}

    # 確かめ：強さの散らばり3通り × 厳しいとする割合3通り × 本当の順位2通り（各2,000大会）
    grid = []
    for sd in [0.3, 0.6, 0.9]:
        Sg = rng.normal(0, sd, (1000, N_TEAM))
        for share in [0.1, 0.25, 0.5]:
            for r in [1, 8]:
                o = run_compare(Sg, r, share, rng)
                grid.append({"sd_strength": sd, "hard_share": share, "true_rank": r,
                             "mean3_swap": round(100 * float(o["mean3_swap"].mean()), 2),
                             "first_opp_swap": round(100 * float(o["first_opp_swap"].mean()), 2),
                             "max_opp_swap": round(100 * float(o["max_opp_swap"].mean()), 2),
                             "mean3_rank_corr": round(float(o["mean3_rank_corr"].mean()), 4)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    out["grid"] = {"mean3_swap_min": float(grid.mean3_swap.min()), "mean3_swap_max": float(grid.mean3_swap.max()),
                   "first_opp_swap_min": float(grid.first_opp_swap.min()),
                   "first_opp_swap_max": float(grid.first_opp_swap.max()),
                   "max_opp_swap_min": float(grid.max_opp_swap.min()), "max_opp_swap_max": float(grid.max_opp_swap.max()),
                   "mean3_lowest_swap_among_metrics_cases": int(((grid.mean3_swap <= grid.first_opp_swap) &
                                                                 (grid.mean3_swap <= grid.max_opp_swap)).sum()),
                   "cases": int(len(grid))}

    # ---- 図 ----
    # 図1：最初の大会の本当の1位の、1,365通りの山
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    both = Hm & Hp; only_m = Hm & ~Hp; only_p = Hp & ~Hm; none = ~Hm & ~Hp
    ax.scatter(mean3[0][none], 100 * pq[0][none], s=6, color=LIGHT, label="どちらでも厳しくない")
    ax.scatter(mean3[0][both], 100 * pq[0][both], s=8, color=INK, label="どちらでも厳しい")
    ax.scatter(mean3[0][only_m], 100 * pq[0][only_m], s=10, color=ORANGE, label="平均だけで厳しい")
    ax.scatter(mean3[0][only_p], 100 * pq[0][only_p], s=10, color=BLUE, label="勝ち抜く割合だけで厳しい")
    ax.set_xlabel("山の相手3チームの本当の強さの平均")
    ax.set_ylabel("山を勝ち抜く割合（式、%）")
    ax.set_ylim(0, 100)
    ax.set_title("1つの大会の本当の1位から見た、1,365通りの山")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    save(fig, "a1577_first_top_scatter.png", SRC + "。厳しい＝各物差しで厳しい側の25%")

    # 図2：本当の順位ごとの入れかわり（物差し3つ）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x_ = np.arange(len(by_rank))
    for i, (k, c, nm) in enumerate([("mean3_swap", ORANGE, "相手3チームの強さの平均"),
                                     ("first_opp_swap", GRAY, "1回戦の相手の強さ"),
                                     ("max_opp_swap", BLUE, "いちばん強い相手の強さ")]):
        ax.bar(x_ + (i - 1) * 0.26, by_rank[k], 0.26, color=c, label=nm)
        for xi, v in zip(x_, by_rank[k]):
            ax.text(xi + (i - 1) * 0.26, v + 0.8, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x_, [f"本当の{r}位" for r in by_rank.true_rank])
    ax.set_ylim(0, 100)
    ax.set_ylabel("判定が入れかわった割合（%）")
    ax.set_title("物差しで厳しい25%とした山のうち、勝ち抜く割合では厳しい25%に入らなかった割合", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1577_swap_by_rank.png", SRC + "。2万大会の平均")

    # 図3：確かめ（平均の物差し）
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    g1 = grid[grid.true_rank == 1].reset_index(drop=True)
    g8 = grid[grid.true_rank == 8].reset_index(drop=True)
    x_ = np.arange(len(g1))
    ax.bar(x_ - 0.19, g1.mean3_swap, 0.38, color=ORANGE, label="本当の1位")
    ax.bar(x_ + 0.19, g8.mean3_swap, 0.38, color=GRAY, label="本当の8位")
    for xi, a_, b_ in zip(x_, g1.mean3_swap, g8.mean3_swap):
        ax.text(xi - 0.19, a_ + 0.8, f"{a_:.2f}", ha="center", fontsize=7, rotation=90, va="bottom")
        ax.text(xi + 0.19, b_ + 0.8, f"{b_:.2f}", ha="center", fontsize=7, rotation=90, va="bottom")
    ax.set_xticks(x_, [f"散らばり{r.sd_strength}\n厳しい{int(r.hard_share*100)}%" for r in g1.itertuples()], fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("平均で厳しいとした山の入れかわり（%）")
    ax.set_title("置き方ごとの、平均で決めた判定の入れかわり")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1577_grid.png", SRC + "。各1,000大会", y=-0.05)

    json.dump(out, open(RES / "a1577_main.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(cal.to_string()); print(grid.to_string())
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
