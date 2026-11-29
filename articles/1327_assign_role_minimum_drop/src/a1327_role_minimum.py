"""1327 催しのどの持ち場にも最低の人数を置く決まりを足すと、希望の順位が下がる人は何人出て、その人たちは何番目の希望まで下がるのか？（架空のデータ）

作成者が置いた架空の社内の催しの運営。運営に入る人120人、持ち場は8つ（持ち場A〜H）。どの持ち場も上限24人（合計192人分）。
希望：1人ずつ、8つの持ち場を行きたい順に全部並べる。並べ方は、人気の重み（k番目の持ち場に exp(-0.5k)）に比例した確率で、1位から順に引く。
最低の人数の決まり：どの持ち場にも最低8人（合計64人）を置く。これを足す前（上限だけ）と足したあとで、1人ずつの希望の順位を比べる。
割り当ての決まり（2つ）：
  ③順位の合計を最小：全員の希望の順位の合計がいちばん小さくなるように決める（最低の人数があるときは、それを満たす中で最小）。
     同じ合計の割り当てが複数あるときは、作成者が置いた小さな乱数（1人・1持ち場ごとに0〜0.001、足す前と足したあとで同じ値）の差で決める
  ①受け付けた順：受け付けた順（でたらめに置く）に、空いている中でいちばん上の希望の持ち場へ入れる。
     最低の人数があるときは、その人を入れると残りの人数で最低の人数を満たせなくなる持ち場は選べない（後ろの人が足りない持ち場へ回る）
（番号は同じ企画の 1326 の決まりの番号に合わせた）
(1) 基本：200回（希望と受け付けた順を作り直す）
(2) 確かめ：最低の人数（4・8・12人）× 人気の偏り（0.25・0.5・1.0）× 持ち場の数（6・8・10）の27通り、各40回
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1327
SRC = "架空の社内の催しの運営の持ち場（作成者が置いた人気の重み・希望の順位からの乱数、seed 1327）"
N, T, CAP, MIN, SKEW = 120, 8, 24, 8, 0.5
REPS, GRID_REPS = 200, 40
RULES = {"sum": "③順位の合計を最小", "order": "①受け付けた順"}
ROLES = "ABCDEFGHIJ"


def r(x, d=4):
    return round(float(x), d)


def make_ranks(rng, n, t, skew):
    w = np.exp(-skew * np.arange(t)); w /= w.sum()
    # 重みに比例した確率で1位から順に引くのと同じ並びを、重みの対数に乱数の差を足した値の大きい順で作る
    orders = np.argsort(-(np.log(w)[None, :] + rng.gumbel(size=(n, t))), axis=1)
    R = np.zeros((n, t), int); R[np.arange(n)[:, None], orders] = np.arange(1, t + 1)
    return R


def assign_sum(R, cap, mn, eps):
    n, t = R.shape
    cols, cost = [], []
    for j in range(t):
        for k in range(cap):
            cols.append(j); cost.append(R[:, j] + eps[:, j] - (1e4 if k < mn else 0))  # 最低の人数の席は必ず埋まるようにする
    rows, c = linear_sum_assignment(np.array(cost).T)
    out = np.empty(n, int); out[rows] = np.array(cols)[c]
    return out


def assign_order(R, cap, mn):
    n, t = R.shape
    left = np.full(t, cap); need = np.full(t, mn); out = np.empty(n, int)
    for i in range(n):
        rest = n - i - 1
        for j in np.argsort(R[i]):
            if left[j] <= 0:
                continue
            nd = need.copy(); nd[j] = max(nd[j] - 1, 0)
            if nd.sum() <= rest:
                break
        out[i] = j; left[j] -= 1; need[j] = max(need[j] - 1, 0)
    return out


def one(seed_key, n, t, cap, mn, skew, keep=False):
    rng = np.random.default_rng(seed_key)
    R = make_ranks(rng, n, t, skew); eps = rng.random((n, t)) * 1e-3
    I = np.arange(n); out = {}; kept = {}
    for k in RULES:
        a0 = assign_sum(R, cap, 0, eps) if k == "sum" else assign_order(R, cap, 0)
        a1 = assign_sum(R, cap, mn, eps) if k == "sum" else assign_order(R, cap, mn)
        c1 = np.bincount(a1, minlength=t)
        assert c1.min() >= mn and c1.max() <= cap
        r0, r1 = R[I, a0], R[I, a1]
        drop = r1 > r0
        out[k] = {"short": int(np.maximum(mn - np.bincount(a0, minlength=t), 0).sum()), "n_drop": int(drop.sum()),
                  "n_rise": int((r1 < r0).sum()), "n_moved": int((a1 != a0).sum()),
                  "drop_ranks": r1[drop], "drop_levels": (r1 - r0)[drop], "first0": np.mean(r0 == 1), "first1": np.mean(r1 == 1),
                  "rank_sum0": r0.sum(), "rank_sum1": r1.sum(), "drop_pos": I[drop]}
        kept[k] = (a0, a1, r0, r1)
    if keep:
        return out, (R, kept)
    return out


def summarize(lst, t):
    dr = np.concatenate([x["drop_ranks"] for x in lst]); lv = np.concatenate([x["drop_levels"] for x in lst])
    n_drop = np.array([x["n_drop"] for x in lst])
    return {"short_mean": r(np.mean([x["short"] for x in lst]), 2), "n_drop_mean": r(n_drop.mean(), 2),
            "n_drop_p5": r(np.quantile(n_drop, .05), 1), "n_drop_p95": r(np.quantile(n_drop, .95), 1),
            "n_rise_mean": r(np.mean([x["n_rise"] for x in lst]), 2), "n_moved_mean": r(np.mean([x["n_moved"] for x in lst]), 2),
            "drop_rank_mean": r(dr.mean(), 2) if len(dr) else None, "drop_levels_mean": r(lv.mean(), 2) if len(lv) else None,
            "drop_rank_max_mean": r(np.mean([x["drop_ranks"].max() if len(x["drop_ranks"]) else 0 for x in lst]), 2),
            "drop_rank_4plus_share_pct": r((dr >= 4).mean() * 100, 2) if len(dr) else None,
            "drop_rank_last_share_pct": r((dr == t).mean() * 100, 2) if len(dr) else None,
            "first_choice_before_pct": r(np.mean([x["first0"] for x in lst]) * 100, 2), "first_choice_after_pct": r(np.mean([x["first1"] for x in lst]) * 100, 2),
            "rank_sum_increase_mean": r(np.mean([x["rank_sum1"] - x["rank_sum0"] for x in lst]), 2)}, dr


def main():
    t0 = time.time()
    lst = {k: [] for k in RULES}; rep1 = None
    for rep in range(REPS):
        if rep == 0:
            o, rep1 = one([SEED, 0, rep], N, T, CAP, MIN, SKEW, keep=True)
        else:
            o = one([SEED, 0, rep], N, T, CAP, MIN, SKEW)
        for k in RULES:
            lst[k].append(o[k])
    base, drs = {}, {}
    for k in RULES:
        base[k], drs[k] = summarize(lst[k], T)
    # 下がった人が何番目の希望に入ったか（200回を合わせた人数）
    dist = pd.DataFrame({"rank": np.arange(1, T + 1)})
    for k in RULES:
        dist[f"{k}_dropped_people"] = [int((drs[k] == q).sum()) for q in range(1, T + 1)]
        dist[f"{k}_dropped_share_pct"] = [r((drs[k] == q).mean() * 100, 2) for q in range(1, T + 1)]
    dist.to_csv(RES / "base_drop_rank_dist.csv", index=False)
    # 下がった人の受け付けの順（①で後ろに集まるか）
    pos = {k: np.concatenate([x["drop_pos"] for x in lst[k]]) for k in RULES}
    pos_tbl = pd.DataFrame({"order_block": ["1〜30番目", "31〜60番目", "61〜90番目", "91〜120番目"]})
    for k in RULES:
        pos_tbl[f"{k}_dropped_share_pct"] = [r(((pos[k] >= b * 30) & (pos[k] < (b + 1) * 30)).mean() * 100, 2) for b in range(4)]
    pos_tbl.to_csv(RES / "base_drop_by_order.csv", index=False)
    pd.DataFrame([{"rule": k, "label": RULES[k], **base[k]} for k in RULES]).to_csv(RES / "base_rules.csv", index=False)

    R, kept = rep1
    d1 = pd.DataFrame({"person": np.arange(N) + 1, "order": ["".join(ROLES[j] for j in np.argsort(R[i])) for i in range(N)]})
    for k in RULES:
        a0, a1, r0, r1 = kept[k]
        d1[f"{k}_before"] = [ROLES[j] for j in a0]; d1[f"{k}_before_rank"] = r0
        d1[f"{k}_after"] = [ROLES[j] for j in a1]; d1[f"{k}_after_rank"] = r1
    d1.to_csv(DATA / "rep1_people.csv", index=False)
    rep1_sum = {"count_before_sum": {ROLES[j]: int((kept["sum"][0] == j).sum()) for j in range(T)},
                "count_after_sum": {ROLES[j]: int((kept["sum"][1] == j).sum()) for j in range(T)},
                "first_choice_count": {ROLES[j]: int((R[:, j] == 1).sum()) for j in range(T)}}
    for k in RULES:
        a0, a1, r0, r1 = kept[k]
        rep1_sum[f"{k}_n_drop"] = int((r1 > r0).sum()); rep1_sum[f"{k}_n_rise"] = int((r1 < r0).sum())
        rep1_sum[f"{k}_drop_max_rank"] = int(r1[r1 > r0].max()) if (r1 > r0).any() else 0
    print("base sec", time.time() - t0)

    grid = []
    for mn in (4, 8, 12):
        for skew in (0.25, 0.5, 1.0):
            for t in (6, 8, 10):
                acc = {k: [] for k in RULES}
                for rep in range(GRID_REPS):
                    o = one([SEED, 1, mn, int(skew * 100), t, rep], N, t, CAP, mn, skew)
                    for k in RULES:
                        acc[k].append(o[k])
                row = {"min_people": mn, "pop_skew": skew, "n_roles": t}
                for k in RULES:
                    s, _ = summarize(acc[k], t)
                    for m in ("short_mean", "n_drop_mean", "n_rise_mean", "drop_rank_mean", "drop_rank_max_mean"):
                        row[f"{k}_{m}"] = s[m]
                grid.append(row)
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)
    g = grid[grid.sum_n_drop_mean > 0]
    summ = {"base": {"n_people": N, "n_roles": T, "cap": CAP, "min_people": MIN, "reps": REPS, **{k: base[k] for k in RULES}},
            "example_rep1": rep1_sum,
            "grid_summary": {"sum_n_drop_range": [r(grid.sum_n_drop_mean.min(), 2), r(grid.sum_n_drop_mean.max(), 2)],
                             "order_n_drop_range": [r(grid.order_n_drop_mean.min(), 2), r(grid.order_n_drop_mean.max(), 2)],
                             "sum_drop_rank_range": [r(g.sum_drop_rank_mean.min(), 2), r(g.sum_drop_rank_mean.max(), 2)],
                             "order_drop_rank_range": [r(g.order_drop_rank_mean.min(), 2), r(g.order_drop_rank_mean.max(), 2)],
                             "order_rank_deeper_n": int((g.order_drop_rank_mean > g.sum_drop_rank_mean).sum()), "n_with_drop": int(len(g)),
                             "sum_drop_minus_short_range": [r((grid.sum_n_drop_mean - grid.sum_short_mean).min(), 2), r((grid.sum_n_drop_mean - grid.sum_short_mean).max(), 2)]}}

    # 図1：下がった人が入った希望の順位
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(2, T + 1); wdt = 0.38
    for j, (k, colr) in enumerate([("sum", BLUE), ("order", ORANGE)]):
        v = dist.set_index("rank").loc[x, f"{k}_dropped_share_pct"].values
        ax.bar(x + (j - 0.5) * wdt, v, wdt, color=colr, label=f"{RULES[k]}（下がった人 平均{base[k]['n_drop_mean']}人）")
    ax.set_xticks(x); ax.set_xticklabels([f"第{q}希望" for q in x])
    ax.set_ylim(0, None); ax.set_ylabel("下がった人のうちの割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("最低8人の決まりで順位が下がった人は、何番目の希望に入ったか")
    save(fig, "a1327_drop_rank.png", SRC + "。200回を合わせた人数で数えた")

    # 図2：①で下がった人の受け付けの順
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(4)
    for j, (k, colr) in enumerate([("sum", BLUE), ("order", ORANGE)]):
        v = pos_tbl[f"{k}_dropped_share_pct"].values
        ax.bar(x + (j - 0.5) * wdt, v, wdt, color=colr, label=RULES[k])
        for xi, vv in zip(x, v):
            ax.text(xi + (j - 0.5) * wdt, vv + 1, f"{vv:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(pos_tbl.order_block.values); ax.set_xlabel("受け付けの順（120人）")
    ax.set_ylim(0, 105); ax.set_ylabel("下がった人のうちの割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("順位が下がった人は、受け付けのどのあたりの人か")
    save(fig, "a1327_drop_order.png", SRC + "。200回を合わせた人数で数えた")

    # 図3：確かめ（下がった人の数と、入った希望の順位の平均）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    for ax, t in zip(axes, (6, 8, 10)):
        for mn, colr in zip((4, 8, 12), (LIGHT, BLUE, INK)):
            d = grid[(grid.n_roles == t) & (grid.min_people == mn)]
            ax.plot(d.pop_skew, d.sum_drop_rank_mean, "o-", color=colr, label=f"③ 最低{mn}人")
            ax.plot(d.pop_skew, d.order_drop_rank_mean, "s--", color=colr, label=f"① 最低{mn}人")
        ax.set_title(f"持ち場{t}つ", fontsize=11); ax.set_xticks((0.25, 0.5, 1.0)); ax.set_xlabel("人気の偏り")
        ax.set_ylim(0, 10.5)
    axes[0].set_ylabel("下がった人が入った希望の順位（平均）")
    axes[2].legend(frameon=False, fontsize=7.5, ncol=2, loc="lower right")
    fig.suptitle("下がった人は何番目の希望に入ったか（27通り・各40回。実線③、点線①）", fontsize=12, y=1.04)
    save(fig, "a1327_grid.png", SRC + "。下がった人がいない組は点を描いていない")

    rs = r(time.time() - t0, 1)
    with open(RES / "a1327_main.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1)); print(dist.to_string()); print(pos_tbl.to_string()); print("sec", rs)


if __name__ == "__main__":
    main()
