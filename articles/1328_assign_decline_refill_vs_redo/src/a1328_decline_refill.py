"""1328 割り当てたあとに1割の人が辞退したとき、空いた枠を待っている人で埋めるのと、全員を割り当て直すのとで、決まった講座から動かされる人と希望の順位が上がる人はそれぞれ何人か？（架空のデータ）

作成者が置いた架空の社内研修。受講する人400人、講座は8つ（講座A〜H）、どの講座も枠55人（合計440人分＝1.1倍）。
希望：1人ずつ、8つの講座を行きたい順に全部並べる。並べ方は、人気の重み（k番目の講座に exp(-0.3k)）に比例した確率で、1位から順に引く。
はじめの割り当て（2つの決まり）：
  ①受け付けた順：受け付けた順（でたらめに置く）に、空いている中でいちばん上の希望の講座へ入れる
  ③順位の合計を最小：全員の希望の順位の合計がいちばん小さくなるように決める（同じ合計のときは、作成者が置いた小さな乱数（1人・1講座ごとに0〜0.001）の差で決める）
（番号は同じ企画の 1326 の決まりの番号に合わせた）
辞退：割り当てのあとに、1割（40人）がでたらめに辞退する。残る360人について、2つのやり方で空いた枠を扱う。
  (a) 待っている人で埋める：いまの講座より上の希望の講座に空きがある人のうち、受け付けた順のいちばん早い人を、空きのある中でいちばん上の希望の講座へ移す。
      移った人の元の講座の枠も空くので、移れる人がいなくなるまでくり返す（移るのは本人の希望の順位が上がるときだけ）
  (b) 全員を割り当て直す：残る360人で、はじめと同じ決まりをもう一度使う（受け付けた順・小さな乱数は同じ）
数えるもの：はじめの講座から講座が変わった人（動かされる人）、そのうち希望の順位が上がった人・下がった人。
(1) 基本：200回（希望・受け付けた順・辞退する人を作り直す）
(2) 確かめ：辞退する割合（5・10・20%）× 枠の余裕（1.0・1.1・1.3倍）× 人気の偏り（0.15・0.3・0.6）の27通り、各30回
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1328
SRC = "架空の社内研修の講座（作成者が置いた人気の重み・希望の順位・辞退からの乱数、seed 1328）"
N, T, SLACK, SKEW, DECLINE = 400, 8, 1.1, 0.3, 0.1
REPS, GRID_REPS = 200, 30
RULES = {"order": "①受け付けた順", "sum": "③順位の合計を最小"}
WAYS = {"wait": "(a)待っている人で埋める", "redo": "(b)全員を割り当て直す"}
COURSES = "ABCDEFGH"


def r(x, d=4):
    return round(float(x), d)


def make_ranks(rng, n, t, skew):
    w = np.exp(-skew * np.arange(t)); w /= w.sum()
    # 重みに比例した確率で1位から順に引くのと同じ並びを、重みの対数に乱数の差を足した値の大きい順で作る
    orders = np.argsort(-(np.log(w)[None, :] + rng.gumbel(size=(n, t))), axis=1)
    R = np.zeros((n, t), int); R[np.arange(n)[:, None], orders] = np.arange(1, t + 1)
    return R


def assign_order(R, cap):
    n, t = R.shape
    left = np.full(t, cap); out = np.empty(n, int)
    for i in range(n):
        j = next(j for j in np.argsort(R[i]) if left[j] > 0); out[i] = j; left[j] -= 1
    return out


def assign_sum(R, cap, eps):
    n, t = R.shape
    rows, c = linear_sum_assignment(np.repeat(R + eps, cap, axis=1))
    out = np.empty(n, int); out[rows] = c // cap
    return out


def refill(R, cur, cap):
    """空きのある講座のうち、いまより上の希望がある人を、受け付けた順の早い人から移す（並びは受け付けた順）"""
    cur = cur.copy(); n, t = R.shape; I = np.arange(n)
    left = cap - np.bincount(cur, minlength=t); moves = 0
    while True:
        ok = (left > 0)[None, :] & (R < R[I, cur][:, None])
        who = np.flatnonzero(ok.any(1))
        if len(who) == 0:
            return cur, moves
        i = who[0]; j = int(np.argmin(np.where(ok[i], R[i], 99)))
        left[cur[i]] += 1; left[j] -= 1; cur[i] = j; moves += 1


def one(seed_key, n, t, slack, skew, decline, keep=False):
    rng = np.random.default_rng(seed_key)
    cap = int(round(n * slack / t))
    R = make_ranks(rng, n, t, skew); eps = rng.random((n, t)) * 1e-3  # 並びは受け付けた順（でたらめ）
    stay = np.sort(rng.choice(n, n - int(round(n * decline)), replace=False))
    R2 = R[stay]; I = np.arange(len(stay)); out = {}; kept = {}
    for k in RULES:
        a = assign_order(R, cap) if k == "order" else assign_sum(R, cap, eps)
        cur = a[stay]
        w, moves = refill(R2, cur, cap)
        rd = assign_order(R2, cap) if k == "order" else assign_sum(R2, cap, eps[stay])
        r0 = R2[I, cur]
        for wk, new in (("wait", w), ("redo", rd)):
            rn = R2[I, new]
            out[(k, wk)] = {"moved": int((new != cur).sum()), "up": int((rn < r0).sum()), "down": int((rn > r0).sum()),
                            "down_levels": (rn - r0)[rn > r0], "first_after": np.mean(rn == 1), "rank_mean_after": rn.mean()}
        out[(k, "wait")]["moves"] = moves
        out[(k, "init")] = {"first_before": np.mean(r0 == 1), "rank_mean_before": r0.mean(), "same_result": int((w == rd).all()),
                           "diff_people": int((w != rd).sum())}
        kept[k] = (cur, w, rd)
    if keep:
        return out, (R2, stay, kept)
    return out


def summarize(lst):
    s = {}
    for k in RULES:
        for wk in WAYS:
            d = [x[(k, wk)] for x in lst]
            lv = np.concatenate([x["down_levels"] for x in d])
            s[f"{k}_{wk}"] = {"moved_mean": r(np.mean([x["moved"] for x in d]), 2), "up_mean": r(np.mean([x["up"] for x in d]), 2),
                              "down_mean": r(np.mean([x["down"] for x in d]), 2),
                              "down_p95": r(np.quantile([x["down"] for x in d], .95), 1),
                              "down_reps_pct": r(np.mean([x["down"] > 0 for x in d]) * 100, 1),
                              "down_levels_mean": r(lv.mean(), 2) if len(lv) else None, "down_levels_max": int(lv.max()) if len(lv) else 0,
                              "first_after_pct": r(np.mean([x["first_after"] for x in d]) * 100, 2),
                              "rank_mean_after": r(np.mean([x["rank_mean_after"] for x in d]), 3)}
        d = [x[(k, "init")] for x in lst]
        s[f"{k}_init"] = {"first_before_pct": r(np.mean([x["first_before"] for x in d]) * 100, 2),
                          "rank_mean_before": r(np.mean([x["rank_mean_before"] for x in d]), 3),
                          "same_result_reps_pct": r(np.mean([x["same_result"] for x in d]) * 100, 1),
                          "diff_people_mean": r(np.mean([x["diff_people"] for x in d]), 2)}
        s[f"{k}_wait"]["moves_mean"] = r(np.mean([x[(k, "wait")]["moves"] for x in lst]), 2)
    return s


def main():
    t0 = time.time()
    lst = []; rep1 = None
    for rep in range(REPS):
        if rep == 0:
            o, rep1 = one([SEED, 0, rep], N, T, SLACK, SKEW, DECLINE, keep=True)
        else:
            o = one([SEED, 0, rep], N, T, SLACK, SKEW, DECLINE)
        lst.append(o)
    base = summarize(lst)
    tbl = []
    for k in RULES:
        for wk in WAYS:
            b = base[f"{k}_{wk}"]
            tbl.append({"rule": k, "way": wk, "label": f"{RULES[k]}・{WAYS[wk]}", **{m: b[m] for m in ("moved_mean", "up_mean", "down_mean", "down_p95", "down_reps_pct", "down_levels_mean", "down_levels_max", "first_after_pct", "rank_mean_after")},
                        "first_before_pct": base[f"{k}_init"]["first_before_pct"]})
    tbl = pd.DataFrame(tbl); tbl.to_csv(RES / "base_ways.csv", index=False)
    lv = np.concatenate([x[("sum", "redo")]["down_levels"] for x in lst])
    dist = pd.DataFrame({"down_levels": np.arange(1, 8), "sum_redo_people": [int((lv == q).sum()) for q in range(1, 8)],
                         "sum_redo_share_pct": [r((lv == q).mean() * 100, 2) for q in range(1, 8)]})
    dist.to_csv(RES / "base_sum_redo_down_levels.csv", index=False)

    R2, stay, kept = rep1
    d1 = pd.DataFrame({"person": stay + 1, "order": ["".join(COURSES[j] for j in np.argsort(R2[i])) for i in range(len(stay))]})
    for k in RULES:
        cur, w, rd = kept[k]
        d1[f"{k}_before"] = [COURSES[j] for j in cur]; d1[f"{k}_wait"] = [COURSES[j] for j in w]; d1[f"{k}_redo"] = [COURSES[j] for j in rd]
    d1.to_csv(DATA / "rep1_stayers.csv", index=False)
    rep1_sum = {}
    for k in RULES:
        cur, w, rd = kept[k]
        I = np.arange(len(stay)); r0, rw, rr = R2[I, cur], R2[I, w], R2[I, rd]
        rep1_sum[k] = {"wait_moved": int((w != cur).sum()), "wait_up": int((rw < r0).sum()), "redo_moved": int((rd != cur).sum()),
                       "redo_up": int((rr < r0).sum()), "redo_down": int((rr > r0).sum())}
    print("base sec", time.time() - t0)

    grid = []
    for dec in (0.05, 0.1, 0.2):
        for slack in (1.0, 1.1, 1.3):
            for skew in (0.15, 0.3, 0.6):
                acc = [one([SEED, 1, int(dec * 100), int(slack * 10), int(skew * 100), rep], N, T, slack, skew, dec) for rep in range(GRID_REPS)]
                s = summarize(acc)
                row = {"decline_pct": int(dec * 100), "slack": slack, "pop_skew": skew}
                for k in RULES:
                    for wk in WAYS:
                        for m in ("moved_mean", "up_mean", "down_mean"):
                            row[f"{k}_{wk}_{m}"] = s[f"{k}_{wk}"][m]
                    row[f"{k}_same_result_reps_pct"] = s[f"{k}_init"]["same_result_reps_pct"]
                grid.append(row)
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)
    summ = {"base": {"n_people": N, "n_courses": T, "cap": int(round(N * SLACK / T)), "n_decline": int(round(N * DECLINE)), "reps": REPS, **base},
            "example_rep1": rep1_sum,
            "grid_summary": {"sum_redo_down_range": [r(grid.sum_redo_down_mean.min(), 2), r(grid.sum_redo_down_mean.max(), 2)],
                             "sum_redo_moved_range": [r(grid.sum_redo_moved_mean.min(), 2), r(grid.sum_redo_moved_mean.max(), 2)],
                             "sum_wait_moved_range": [r(grid.sum_wait_moved_mean.min(), 2), r(grid.sum_wait_moved_mean.max(), 2)],
                             "sum_redo_up_minus_wait_up_range": [r((grid.sum_redo_up_mean - grid.sum_wait_up_mean).min(), 2), r((grid.sum_redo_up_mean - grid.sum_wait_up_mean).max(), 2)],
                             "order_redo_down_max": r(grid.order_redo_down_mean.max(), 2), "wait_down_max": r(max(grid.order_wait_down_mean.max(), grid.sum_wait_down_mean.max()), 2),
                             "order_same_result_min_pct": r(grid.order_same_result_reps_pct.min(), 1),
                             "order_wait_moved_range": [r(grid.order_wait_moved_mean.min(), 2), r(grid.order_wait_moved_mean.max(), 2)],
                             "sum_redo_down_by_decline": {str(d): [r(grid[grid.decline_pct == d].sum_redo_down_mean.min(), 2), r(grid[grid.decline_pct == d].sum_redo_down_mean.max(), 2)] for d in (5, 10, 20)}}}

    # 図1：基本の4通り（動いた人の内訳）
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    labs = tbl.label.values; up = tbl.up_mean.values; dn = tbl.down_mean.values
    y = np.arange(4)[::-1]
    ax.barh(y, up, color=BLUE, label="希望の順位が上がった人")
    ax.barh(y, dn, left=up, color=ORANGE, label="希望の順位が下がった人")
    for yi, u, d_ in zip(y, up, dn):
        ax.text(u + d_ + 0.6, yi, f"上がる{u:.2f}人・下がる{d_:.2f}人", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9.5); ax.set_xlim(0, max(up + dn) * 1.6)
    ax.set_xlabel("講座が変わった人（残る360人のうち、200回の平均）"); ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("40人が辞退したあと、講座が変わった人の内訳", pad=26)
    save(fig, "a1328_ways.png", SRC)

    # 図2：③・割り当て直しで下がった人の下がり幅
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    dd = dist[dist.sum_redo_people > 0]
    ax.bar(dd.down_levels, dd.sum_redo_share_pct, color=ORANGE)
    for x_, v in zip(dd.down_levels, dd.sum_redo_share_pct):
        ax.text(x_, v + 1, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(dd.down_levels); ax.set_xticklabels([f"{q}つ下" for q in dd.down_levels])
    ax.set_ylim(0, 105); ax.set_ylabel("下がった人のうちの割合（%）")
    ax.set_title("③で全員を割り当て直したとき、下がった人は希望の順位がいくつ下がったか")
    save(fig, "a1328_down_levels.png", SRC + "。200回を合わせた人数で数えた")

    # 図3：確かめ（③・割り当て直しで下がる人）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    for ax, dec in zip(axes, (5, 10, 20)):
        for slack, colr in zip((1.0, 1.1, 1.3), (INK, ORANGE, BLUE)):
            d = grid[(grid.decline_pct == dec) & (grid.slack == slack)]
            ax.plot(d.pop_skew, d.sum_redo_down_mean, "o-", color=colr, label=f"枠の余裕{slack}倍")
        ax.set_title(f"辞退{dec}%", fontsize=11); ax.set_xticks((0.15, 0.3, 0.6)); ax.set_xlabel("人気の偏り")
        ax.set_ylim(0, grid.sum_redo_down_mean.max() * 1.15)
    axes[0].set_ylabel("希望の順位が下がった人（人）"); axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("③で全員を割り当て直したときに下がる人（27通り・各30回）", fontsize=12, y=1.04)
    save(fig, "a1328_grid.png", SRC + "。(a)待っている人で埋めるときは、27通りすべてで0人")

    rs = r(time.time() - t0, 1)
    with open(RES / "a1328_main.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(tbl.to_string()); print(json.dumps(summ, ensure_ascii=False, indent=1)); print(dist.to_string()); print("sec", rs)


if __name__ == "__main__":
    main()
