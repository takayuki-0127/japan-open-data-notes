"""1319 受け付けた順に、空いている中でいちばん上の希望の講座へ入れていく決まりと、全員の希望を集めてから決める決まりでは、受け付けの遅かった人の希望の順位はどれだけ違うのか？（架空のデータ）

作成者が置いた架空の社内研修（講座A〜Hの8つ、参加する人400人、枠の合計420＝A〜Dが53、E〜Hが52）。
1人が書く希望は3つ（本当の行きたさの上から3つ）。人気の重み w に比例する確率で第1希望を選び、残りから同じ決まりで第2・第3希望。
受け付けの順は人の番号の順（基本は、受け付けの順と希望は関係なし）。
決まり ①受け付けた順に入れる：受け付けた人から順に、その時点で空いている中でいちばん上の希望へ入れる（空きが無ければ入れない）。
       ②集めてから・名簿の番号：全員の希望を集め、第1希望を先に入れ、外れた人を第2・第3希望の順に入れる。
          多すぎる講座は、受け付けと関係なく先に決めてあった名簿の番号の順で入れる。
       ③集めてから・受け付けの順：②と同じだが、多すぎる講座は受け付けの順で入れる。
受け付けの順で5組（80人ずつ）に分け、組ごとに第1希望に入れた割合・どの希望にも入れなかった割合・入れた人の希望の順位の平均を数える。
基本200回。確かめ：人気の偏り（重みの0.5・1・1.5乗）×枠の合計÷人数（1.0・1.05・1.2）×早く受け付けた人ほど講座Aを好むか（なし・あり）を各100回。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1319
SRC = "架空の社内研修の受け付けと割り当て（作成者が置いた人数・枠・人気の重みからの乱数、seed 1319）"
N, K, L, REPS, REPS_GRID, G = 400, 8, 3, 200, 100, 5
COURSES = list("ABCDEFGH")
W = np.array([0.30, 0.20, 0.13, 0.10, 0.09, 0.07, 0.06, 0.05])
ALPHAS, SLACKS, TILTS = [0.5, 1.0, 1.5], [1.0, 1.05, 1.2], [0.0, 1.0]
RULES = ["r1", "r2", "r3"]
RULE_NAMES = {"r1": "①受け付けた順に入れる", "r2": "②集めてから（名簿の番号）", "r3": "③集めてから（受け付けの順）"}
GROUP_NAMES = ["1〜80番", "81〜160番", "161〜240番", "241〜320番", "321〜400番"]


def seats_for(slack):
    total = int(round(N * slack))
    s = np.full(K, total // K)
    s[: total - s.sum()] += 1
    return s


def make_lists(rng, alpha, tilt):
    w = W ** alpha
    w = w / w.sum()
    u = np.log(w)[None, :] + rng.gumbel(size=(N, K))
    t = np.arange(N) / (N - 1)                 # 0＝最初に受け付けた人、1＝最後
    u[:, 0] += tilt * (1 - 2 * t)              # tilt>0 なら、早い人ほど講座Aを好む
    return np.argsort(-u, axis=1)[:, :L]


def rule_first_come(lists, seats):
    cap = seats.copy(); rank = np.full(N, -1)
    for i in range(N):
        for r in range(L):
            c = lists[i, r]
            if cap[c] > 0:
                cap[c] -= 1; rank[i] = r + 1
                break
    return rank


def rule_collect(lists, seats, prio):
    """prio：多すぎる講座で先に入れる並び（人の番号の並び）"""
    cap = seats.copy(); rank = np.full(N, -1)
    pos = np.empty(N, int); pos[prio] = np.arange(N)
    for r in range(L):
        for c in range(K):
            if cap[c] == 0:
                continue
            idx = np.where((rank < 0) & (lists[:, r] == c))[0]
            idx = idx[np.argsort(pos[idx], kind="stable")][: cap[c]]
            rank[idx] = r + 1; cap[c] -= len(idx)
    return rank


def by_group(rank):
    g = np.arange(N) // (N // G)
    out = []
    for k in range(G):
        r = rank[g == k]
        got = r[r > 0]
        out.append({"first": float((r == 1).mean() * 100), "none": float((r < 0).mean() * 100),
                    "rank_mean": float(got.mean()) if len(got) else np.nan})
    return out


def run_cell(rng, alpha, slack, tilt, reps):
    seats = seats_for(slack)
    acc = {k: [] for k in RULES}
    keep = None
    for t in range(reps):
        lists = make_lists(rng, alpha, tilt)
        roster = rng.permutation(N)
        ranks = {"r1": rule_first_come(lists, seats), "r2": rule_collect(lists, seats, roster),
                 "r3": rule_collect(lists, seats, np.arange(N))}
        for k in RULES:
            acc[k].append(by_group(ranks[k]))
        if t == 0:
            keep = (lists, roster, ranks, seats)
    rows = []
    for k in RULES:
        for gi in range(G):
            f = np.array([a[gi]["first"] for a in acc[k]]); n = np.array([a[gi]["none"] for a in acc[k]])
            rm = np.array([a[gi]["rank_mean"] for a in acc[k]])
            rows.append({"rule": k, "group": gi + 1, "first_pct": round(float(f.mean()), 2),
                         "none_pct": round(float(n.mean()), 2), "rank_mean": round(float(np.nanmean(rm)), 3)})
    return pd.DataFrame(rows), keep


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base, keep = run_cell(rng, 1.0, 1.05, 0.0, REPS)
    base.to_csv(RES / "base_by_group.csv", index=False)
    lists, roster, ranks, seats = keep
    pd.DataFrame({"arrival": np.arange(1, N + 1), "roster_no": np.argsort(roster) + 1,
                  "choice1": [COURSES[x] for x in lists[:, 0]], "choice2": [COURSES[x] for x in lists[:, 1]],
                  "choice3": [COURSES[x] for x in lists[:, 2]],
                  "rule1_rank": ranks["r1"], "rule2_rank": ranks["r2"], "rule3_rank": ranks["r3"]}).to_csv(
        DATA / "rep1_people.csv", index=False)
    pd.DataFrame({"course": COURSES, "seats": seats, "weight": W}).to_csv(DATA / "courses.csv", index=False)

    def pick(df, k, gi, m):
        return float(df[(df.rule == k) & (df.group == gi)][m].iloc[0])

    def overall(df, k, m):
        return round(float(df[df.rule == k][m].mean()), 2)

    summ = {}
    for k in RULES:
        summ[k] = {"first_g1": pick(base, k, 1, "first_pct"), "first_g5": pick(base, k, 5, "first_pct"),
                   "none_g1": pick(base, k, 1, "none_pct"), "none_g5": pick(base, k, 5, "none_pct"),
                   "rank_g1": pick(base, k, 1, "rank_mean"), "rank_g5": pick(base, k, 5, "rank_mean"),
                   "first_all": overall(base, k, "first_pct"), "none_all": overall(base, k, "none_pct")}
    summ["late_first_gap_r2_minus_r1"] = round(summ["r2"]["first_g5"] - summ["r1"]["first_g5"], 2)
    summ["late_none_gap_r1_minus_r2"] = round(summ["r1"]["none_g5"] - summ["r2"]["none_g5"], 2)
    summ["r1_first_drop_g1_g5"] = round(summ["r1"]["first_g1"] - summ["r1"]["first_g5"], 2)
    summ["r2_first_drop_g1_g5"] = round(summ["r2"]["first_g1"] - summ["r2"]["first_g5"], 2)
    summ["r3_first_drop_g1_g5"] = round(summ["r3"]["first_g1"] - summ["r3"]["first_g5"], 2)
    # 1回目：①で講座ごとに埋まった受け付けの番号
    lists1 = lists; cap = seats.copy(); full_at = {}
    for i in range(N):
        for r in range(L):
            c = lists1[i, r]
            if cap[c] > 0:
                cap[c] -= 1
                if cap[c] == 0:
                    full_at[COURSES[c]] = i + 1
                break
    rep1 = {"r1_course_full_at_arrival": full_at,
            "r1_none_count": int((ranks["r1"] < 0).sum()), "r2_none_count": int((ranks["r2"] < 0).sum()),
            "r3_none_count": int((ranks["r3"] < 0).sum())}

    rows = []
    for ai, a in enumerate(ALPHAS):
        for si, s in enumerate(SLACKS):
            for ti, tl in enumerate(TILTS):
                g = np.random.default_rng(SEED * 1000 + ai * 100 + si * 10 + ti)
                df, _ = run_cell(g, a, s, tl, REPS_GRID)
                d = {"alpha": a, "seats_per_person": s, "early_prefer_A": tl}
                for k in RULES:
                    d[f"{k}_first_g1"] = pick(df, k, 1, "first_pct"); d[f"{k}_first_g5"] = pick(df, k, 5, "first_pct")
                    d[f"{k}_none_g5"] = pick(df, k, 5, "none_pct"); d[f"{k}_rank_g5"] = pick(df, k, 5, "rank_mean")
                    d[f"{k}_first_all"] = overall(df, k, "first_pct")
                d["late_first_gap_r2_minus_r1"] = round(d["r2_first_g5"] - d["r1_first_g5"], 2)
                d["late_none_gap_r1_minus_r2"] = round(d["r1_none_g5"] - d["r2_none_g5"], 2)
                rows.append(d)
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid.csv", index=False)
    rng_ = lambda c: [float(grid[c].min()), float(grid[c].max())]
    out = {"setup": {"people": N, "courses": K, "list_len": L, "seats_base": seats.tolist(), "weights": W.tolist(),
                     "reps": REPS, "reps_grid": REPS_GRID, "groups": GROUP_NAMES},
           "base": summ, "rep1": rep1, "grid": grid.to_dict("records"),
           "grid_range": {"late_first_gap_r2_minus_r1": rng_("late_first_gap_r2_minus_r1"),
                          "late_none_gap_r1_minus_r2": rng_("late_none_gap_r1_minus_r2"),
                          "r1_first_g5": rng_("r1_first_g5"), "r2_first_g5": rng_("r2_first_g5"),
                          "cells_r1_late_first_lower": int((grid.late_first_gap_r2_minus_r1 > 0).sum()),
                          "cells": int(len(grid))}}
    for tl in TILTS:
        sub = grid[grid.early_prefer_A == tl]
        out["grid_range"][f"late_first_gap_tilt{tl:g}"] = [float(sub.late_first_gap_r2_minus_r1.min()),
                                                          float(sub.late_first_gap_r2_minus_r1.max())]
    json.dump(out, open(RES / "a1319_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    cols = {"r1": ORANGE, "r2": BLUE, "r3": GRAY}
    x = np.arange(1, G + 1)
    # 図1：受け付けの組ごとの第1希望の割合
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    for k in RULES:
        v = base[base.rule == k].sort_values("group").first_pct.values
        ax.plot(x, v, "o-", color=cols[k], label=RULE_NAMES[k])
        ax.text(5.08, v[-1], f"{v[-1]:g}%", color=cols[k], fontsize=8.5, va="center")
    ax.set_xticks(x); ax.set_xticklabels(GROUP_NAMES, fontsize=9); ax.set_xlabel("受け付けの順（80人ずつの組）")
    ax.set_ylim(0, 100); ax.set_xlim(0.7, 5.6); ax.set_ylabel("第1希望に入れた割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("①と③では、受け付けの遅い組ほど第1希望に入れた割合が下がる（200回の平均）", fontsize=12)
    save(fig, "a1319_first_by_arrival.png", SRC)

    # 図2：どの希望にも入れなかった割合
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    wd = 0.26
    for j, k in enumerate(RULES):
        v = base[base.rule == k].sort_values("group").none_pct.values
        ax.bar(x + (j - 1) * wd, v, wd, color=cols[k], label=RULE_NAMES[k])
        for xi, vi in zip(x + (j - 1) * wd, v):
            ax.text(xi, vi + 0.3, f"{vi:g}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(GROUP_NAMES, fontsize=9); ax.set_xlabel("受け付けの順（80人ずつの組）")
    ax.set_ylim(0, None); ax.set_ylabel("どの希望にも入れなかった割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("どの希望にも入れなかった人の割合（枠420・400人、200回の平均）")
    save(fig, "a1319_none_by_arrival.png", SRC)

    # 図3：確かめ18通り：最後の組の第1希望の割合（②−①）
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    combos = [(a, s_) for a in ALPHAS for s_ in SLACKS]
    xs = np.arange(len(combos)); wd = 0.4
    for j, (tl, col, lab_) in enumerate([(0.0, BLUE, "受け付けの順と希望は関係なし"), (1.0, ORANGE, "早い人ほど講座Aを好む")]):
        v = [float(grid[(grid.alpha == a) & (grid.seats_per_person == s_) & (grid.early_prefer_A == tl)]
                   .late_first_gap_r2_minus_r1.iloc[0]) for a, s_ in combos]
        ax.bar(xs + (j - 0.5) * wd, v, wd, color=col, label=lab_)
        for xi, vi in zip(xs + (j - 0.5) * wd, v):
            ax.text(xi, vi + 0.6, f"{vi:g}", ha="center", fontsize=6.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{a:g}乗\n{s_:g}倍" for a, s_ in combos], fontsize=8.5)
    ax.set_ylim(0, 60); ax.set_ylabel("最後の80人の第1希望の割合\n②−①（ポイント）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_xlabel("上段：人気の偏り（重みの何乗）、下段：枠の合計÷人数")
    ax.set_title("18通りの、最後の80人の第1希望の割合の差（各100回の平均）")
    save(fig, "a1319_grid_late_gap.png", SRC, y=-0.07)
    print(json.dumps({"base": summ, "rep1": rep1, "range": out["grid_range"]}, ensure_ascii=False, indent=1))
    print(base.to_string()); print(grid.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
