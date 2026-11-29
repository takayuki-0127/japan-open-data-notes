"""1317 第1希望が通った人の割合だけで2つの割り当ての決まりを比べると、どの希望にも入れなかった人の数の違いはどれだけ見落とされるのか？（架空のデータ）

作成者が置いた架空の社内研修（講座A〜Hの8つ、参加する人400人、枠の合計420）。
1人が書く希望は3つ（本当の行きたさの上から3つをそのまま書く）。
希望の作り方：人気の重み w に比例する確率で第1希望を選び、残りの講座から同じ決まりで第2・第3希望を選ぶ。
決まり ①第1希望を先に入れる：全員の第1希望を先に入れ（多すぎる講座は受付番号の順）、
          外れた人を残った枠へ第2希望、次に第3希望の順で入れる。
       ②まとめて割り当てる：どの希望にも入れない人がいちばん少なくなるようにし、
          その中で希望の順位の合計がいちばん小さくなる組み合わせを選ぶ。
基本は200回。確かめ：枠の合計÷人数（1.0・1.05・1.1・1.2）×人気の偏り（重みの0.5乗・1乗・1.5乗）を各100回。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1317
SRC = "架空の社内研修の割り当て（作成者が置いた人数・枠・人気の重みからの乱数、seed 1317）"
N, L, REPS, REPS_GRID = 400, 3, 200, 100
COURSES = list("ABCDEFGH")
W = np.array([0.30, 0.20, 0.13, 0.10, 0.09, 0.07, 0.06, 0.05])
SLACKS = [1.0, 1.05, 1.1, 1.2]
ALPHAS = [0.5, 1.0, 1.5]
BIG = 1000


def seats_for(slack):
    total = int(round(N * slack))
    s = np.full(8, total // 8)
    s[: total - s.sum()] += 1
    return s


def make_prefs(rng, alpha):
    w = W ** alpha
    w = w / w.sum()
    u = np.log(w)[None, :] + rng.gumbel(size=(N, 8))
    return np.argsort(-u, axis=1)[:, :L], w


def rule_first_first(lists, seats):
    """①第1希望を先に入れる（多すぎる講座は受付番号＝人の番号の順）"""
    cap = seats.copy()
    got = np.full(N, -1); rank = np.full(N, -1)
    for r in range(L):
        for c in range(8):
            if cap[c] == 0:
                continue
            idx = np.where((got < 0) & (lists[:, r] == c))[0][: cap[c]]
            got[idx] = c; rank[idx] = r + 1; cap[c] -= len(idx)
    return got, rank


def rule_joint(lists, seats):
    """②まとめて：どこにも入れない人を最少に、その中で順位の合計を最小に"""
    col_course = np.repeat(np.arange(8), seats)
    cost = np.full((N, len(col_course)), BIG, dtype=float)
    for r in range(L):
        cost[lists[:, r][:, None] == col_course[None, :]] = r + 1
    # どこにも入れない列（人数分）を足す。BIG より少し大きい費用にして、入れる人を最大にする
    cost = np.hstack([cost, np.full((N, N), BIG + 1.0)])
    ri, ci = linear_sum_assignment(cost)
    got = np.full(N, -1); rank = np.full(N, -1)
    for i, j in zip(ri, ci):
        if j < len(col_course) and cost[i, j] <= L:
            got[i] = col_course[j]; rank[i] = int(cost[i, j])
    return got, rank


def counts(rank):
    return {"first": int((rank == 1).sum()), "second": int((rank == 2).sum()),
            "third": int((rank == 3).sum()), "none": int((rank < 0).sum())}


def run_cell(rng, slack, alpha, reps):
    seats = seats_for(slack)
    rows = []
    for t in range(reps):
        lists, w = make_prefs(rng, alpha)
        g1, r1 = rule_first_first(lists, seats)
        g2, r2 = rule_joint(lists, seats)
        c1, c2 = counts(r1), counts(r2)
        rows.append({"rep": t + 1, **{f"r1_{k}": v for k, v in c1.items()}, **{f"r2_{k}": v for k, v in c2.items()}})
        if t == 0:
            first = (lists, g1, r1, g2, r2, seats, w)
    return pd.DataFrame(rows), first


def summarize(df, slack, alpha, w):
    d = {"seats_per_person": slack, "alpha": alpha, "seats_total": int(seats_for(slack).sum()),
         "top_course_first_share": round(float(w[0] * 100), 1)}
    for k in ["first", "second", "third", "none"]:
        d[f"r1_{k}_mean"] = round(float(df[f"r1_{k}"].mean()), 2)
        d[f"r2_{k}_mean"] = round(float(df[f"r2_{k}"].mean()), 2)
    d["r1_first_pct"] = round(d["r1_first_mean"] / N * 100, 2)
    d["r2_first_pct"] = round(d["r2_first_mean"] / N * 100, 2)
    d["first_gap_pts"] = round(d["r1_first_pct"] - d["r2_first_pct"], 2)
    d["first_gap_people"] = round(d["r1_first_mean"] - d["r2_first_mean"], 2)
    d["none_gap_people"] = round(d["r1_none_mean"] - d["r2_none_mean"], 2)
    d["share_reps_r1_more_none"] = round(float((df.r1_none > df.r2_none).mean() * 100), 1)
    d["share_reps_r1_more_first"] = round(float((df.r1_first > df.r2_first).mean() * 100), 1)
    d["share_reps_r1_first_ge_r2"] = round(float((df.r1_first >= df.r2_first).mean() * 100), 1)
    d["share_reps_r2_none_le_r1"] = round(float((df.r2_none <= df.r1_none).mean() * 100), 1)
    for p in ["r1", "r2"]:
        d[f"{p}_none_p10"] = round(float(np.quantile(df[f"{p}_none"], .1)), 1)
        d[f"{p}_none_p90"] = round(float(np.quantile(df[f"{p}_none"], .9)), 1)
        d[f"{p}_none_max"] = int(df[f"{p}_none"].max())
    return d


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df, first = run_cell(rng, 1.05, 1.0, REPS)
    lists, g1, r1, g2, r2, seats, w = first
    base = summarize(df, 1.05, 1.0, w)
    base["second_gap_people"] = round(base["r1_second_mean"] - base["r2_second_mean"], 2)
    base["third_gap_people"] = round(base["r1_third_mean"] - base["r2_third_mean"], 2)
    base["none_gap_per_first_gap"] = round(base["none_gap_people"] / base["first_gap_people"], 2)
    df.to_csv(RES / "base_reps.csv", index=False)
    pd.DataFrame({"course": COURSES, "seats": seats, "weight": W,
                  "first_choice_people_rep1": np.bincount(lists[:, 0], minlength=8)}).to_csv(DATA / "courses.csv", index=False)
    lab = lambda g: [COURSES[x] if x >= 0 else "" for x in g]
    pd.DataFrame({"person_id": np.arange(1, N + 1),
                  "choice1": [COURSES[x] for x in lists[:, 0]], "choice2": [COURSES[x] for x in lists[:, 1]],
                  "choice3": [COURSES[x] for x in lists[:, 2]],
                  "rule1_course": lab(g1), "rule1_rank": r1, "rule2_course": lab(g2), "rule2_rank": r2}).to_csv(
        DATA / "rep1_people.csv", index=False)
    # 1回目：どこにも入れなかった人の第1希望
    un1 = pd.Series([COURSES[x] for x in lists[r1 < 0, 0]]).value_counts().reindex(COURSES, fill_value=0)
    un2 = pd.Series([COURSES[x] for x in lists[r2 < 0, 0]], dtype=object).value_counts().reindex(COURSES, fill_value=0)
    rep1 = {"r1": counts(r1), "r2": counts(r2), "r1_none_by_first_choice": un1.to_dict(),
            "r2_none_by_first_choice": un2.to_dict(),
            "first_choice_people": dict(zip(COURSES, np.bincount(lists[:, 0], minlength=8).tolist()))}
    # 確かめ
    rows = []
    for si, s in enumerate(SLACKS):
        for ai, a in enumerate(ALPHAS):
            g = np.random.default_rng(SEED * 100 + si * 10 + ai)
            d, f = run_cell(g, s, a, REPS_GRID)
            rows.append(summarize(d, s, a, f[6]))
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid.csv", index=False)
    out = {"setup": {"people": N, "courses": 8, "list_len": L, "weights": W.tolist(), "reps": REPS,
                     "reps_grid": REPS_GRID, "seats_base": seats.tolist()},
           "base": base, "rep1": rep1, "grid": grid.to_dict("records"),
           "grid_range": {"first_gap_pts_min": float(grid.first_gap_pts.min()), "first_gap_pts_max": float(grid.first_gap_pts.max()),
                          "none_gap_min": float(grid.none_gap_people.min()), "none_gap_max": float(grid.none_gap_people.max())}}
    json.dump(out, open(RES / "a1317_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：基本の置き方での内訳（200回の平均）
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    names = ["①第1希望を先に入れる", "②まとめて割り当てる"]
    parts = [("第1希望", "first", BLUE), ("第2希望", "second", LIGHT), ("第3希望", "third", GRAY), ("どの希望にも入れない", "none", ORANGE)]
    for yi, p in enumerate(["r1", "r2"]):
        left = 0
        for lab_, k, col in parts:
            v = base[f"{p}_{k}_mean"]
            ax.barh(yi, v, left=left, color=col, label=lab_ if yi == 0 else None)
            if v >= 30:
                ax.text(left + v / 2, yi, f"{v:g}", ha="center", va="center", fontsize=9,
                        color="white" if col in (BLUE, ORANGE) else INK)
            left += v
        ax.text(left + 4, yi, f"入れない {base[f'{p}_none_mean']:g}人", va="center", fontsize=9, color=ORANGE)
    ax.set_yticks([0, 1]); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, 460); ax.set_xlabel("人数（400人、200回の平均）")
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    ax.set_title(f"第1希望は①が{base['first_gap_people']:g}人多く、入れない人も①が{base['none_gap_people']:g}人多い")
    save(fig, "a1317_breakdown.png", SRC, y=-0.3)

    # 図2：200回ごとのどこにも入れなかった人数
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    mx = int(max(df.r1_none.max(), df.r2_none.max()))
    bins = np.arange(-0.5, mx + 1.5, 1)
    ax.hist(df.r2_none, bins=bins, color=BLUE, alpha=.75, label="②まとめて割り当てる")
    ax.hist(df.r1_none, bins=bins, color=ORANGE, alpha=.65, label="①第1希望を先に入れる")
    ax.set_xlabel("どの希望にも入れなかった人数（1回ごと）"); ax.set_ylabel("回数（200回のうち）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("1回ごとの、どの希望にも入れなかった人数（枠420・400人）")
    save(fig, "a1317_none_hist.png", SRC)

    # 図3：確かめ12通り：第1希望の差（ポイント）とどこにも入れない人の差（人）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    xs = np.arange(len(SLACKS)); wd = 0.26
    cols = [LIGHT, BLUE, INK]
    for k, (col_, ttl, unit) in enumerate([("first_gap_pts", "第1希望の割合の差（①−②、ポイント）", "pt"),
                                            ("none_gap_people", "どの希望にも入れない人の差（①−②、人）", "人")]):
        ax = axes[k]
        for ai, a in enumerate(ALPHAS):
            v = grid[grid.alpha == a].sort_values("seats_per_person")[col_].values
            ax.bar(xs + (ai - 1) * wd, v, wd, color=cols[ai], label=f"偏り：重みの{a:g}乗")
            top = grid[col_].max()
            for xi, vi in zip(xs + (ai - 1) * wd, v):
                ax.text(xi, vi + top * 0.01, f"{vi:g}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(xs); ax.set_xticklabels([f"{s:g}倍" for s in SLACKS]); ax.set_xlabel("枠の合計÷人数")
        ax.set_ylim(0, None); ax.set_title(ttl, fontsize=11)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"12通りで第1希望の差は{grid.first_gap_pts.min():g}〜{grid.first_gap_pts.max():g}ポイント、"
                 f"入れない人の差は{grid.none_gap_people.min():g}〜{grid.none_gap_people.max():g}人（各100回の平均）", fontsize=12, y=1.04)
    save(fig, "a1317_grid.png", SRC)
    print(json.dumps({"base": base, "rep1": rep1, "range": out["grid_range"]}, ensure_ascii=False, indent=1))
    print(grid[["seats_per_person", "alpha", "r1_first_pct", "r2_first_pct", "first_gap_pts", "r1_none_mean", "r2_none_mean",
                "none_gap_people", "share_reps_r1_more_none"]].to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
