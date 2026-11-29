"""1318 割り当てのあとに参加する人どうしで講座を交換してよいことにすると、第1希望に入れた人はどれだけ増え、割り当ての決まりによる違いはどれだけ縮まるのか？（架空のデータ）

作成者が置いた架空の社内研修（講座A〜Hの8つ、各50席、参加する人400人。席の合計と人数が同じなので全員がどこかに入る）。
本当の行きたさの順位：人気の重み w に比例する確率で1位を選び、残りから同じ決まりで2位、…8位まで並べる。
割り当ての決まり：
 ①3つ書く・第1希望を先に入れる：本当の上から3つを書く。全員の第1希望を先に入れ（多すぎる講座は名簿の番号の順）、
   外れた人を残った席へ第2希望、第3希望の順に入れる。3つとも入れない人は、残った席へ名簿の順に回す。
 ②第1希望だけを書く：第1希望だけで入れ（多すぎる講座は名簿の番号の順）、外れた人は残った席へ名簿の順に回す。
 ③希望を見ずに配る：名簿の順に A,B,…,H,A,… と配る。
交換：2人とも本当の順位が上がるときだけ、2人で講座を入れかえる（名簿の番号の小さい人から）。入れかえる組が無くなるまで続ける。
確かめ：3人で順に回す交換も許す。人気の偏り（重みの0.5乗・1乗・1.5乗）。基本200回、確かめ各100回。
"""
import json
import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1318
SRC = "架空の社内研修の割り当てと交換（作成者が置いた人数・席・人気の重みからの乱数、seed 1318）"
N, K, SEAT, L, REPS, REPS_GRID = 400, 8, 50, 3, 200, 100
COURSES = list("ABCDEFGH")
W = np.array([0.30, 0.20, 0.13, 0.10, 0.09, 0.07, 0.06, 0.05])
ALPHAS = [0.5, 1.0, 1.5]
RULES = ["r1", "r2", "r3"]
RULE_NAMES = {"r1": "①3つ書く・第1希望を先に", "r2": "②第1希望だけを書く", "r3": "③希望を見ずに配る"}


def make_prefs(rng, alpha):
    w = W ** alpha
    w = w / w.sum()
    u = np.log(w)[None, :] + rng.gumbel(size=(N, K))
    order = np.argsort(-u, axis=1)            # order[i, r] = r 番目に行きたい講座
    pos = np.argsort(order, axis=1)           # pos[i, c] = 講座 c の順位（0が1位）
    return order, pos


def fill_rest(got):
    cap = np.full(K, SEAT) - np.bincount(got[got >= 0], minlength=K)
    seats = np.repeat(np.arange(K), cap)
    rest = np.where(got < 0)[0]
    got[rest] = seats[: len(rest)]
    return got


def rule_first_first(order, n_list):
    cap = np.full(K, SEAT)
    got = np.full(N, -1)
    for r in range(n_list):
        for c in range(K):
            if cap[c] == 0:
                continue
            idx = np.where((got < 0) & (order[:, r] == c))[0][: cap[c]]
            got[idx] = c; cap[c] -= len(idx)
    return fill_rest(got)


def rule_blind():
    return np.arange(N) % K


def swap_pairs(a, pos):
    n = 0
    while True:
        moved = False
        for c, d in itertools.combinations(range(K), 2):
            I = np.where((a == c) & (pos[:, d] < pos[:, c]))[0]
            J = np.where((a == d) & (pos[:, c] < pos[:, d]))[0]
            k = min(len(I), len(J))
            if k:
                a[I[:k]] = d; a[J[:k]] = c; n += k; moved = True
        if not moved:
            return a, n


def swap_triples(a, pos):
    """2人の交換が無くなってから、3人で順に回す交換を1組ずつ探す"""
    n2 = n3 = 0
    while True:
        a, k2 = swap_pairs(a, pos); n2 += k2
        found = False
        for c in range(K):
            for d in range(K):
                for e in range(K):
                    if len({c, d, e}) < 3 or not (c < d and c < e):
                        continue
                    I = np.where((a == c) & (pos[:, d] < pos[:, c]))[0]
                    J = np.where((a == d) & (pos[:, e] < pos[:, d]))[0]
                    Kk = np.where((a == e) & (pos[:, c] < pos[:, e]))[0]
                    k = min(len(I), len(J), len(Kk))
                    if k:
                        a[I[:k]] = d; a[J[:k]] = e; a[Kk[:k]] = c; n3 += k; found = True
        if not found:
            return a, n2, n3


def stats(a, pos):
    r = pos[np.arange(N), a] + 1
    return {"first": int((r == 1).sum()), "top3": int((r <= 3).sum()), "mean_rank": float(r.mean())}


def run_cell(rng, alpha, reps, triples):
    rows = []
    keep = None
    for t in range(reps):
        order, pos = make_prefs(rng, alpha)
        alloc = {"r1": rule_first_first(order, L), "r2": rule_first_first(order, 1), "r3": rule_blind()}
        row = {"rep": t + 1}
        after_all = {}
        for k, a0 in alloc.items():
            b = stats(a0, pos)
            if triples:
                a1, n2, n3 = swap_triples(a0.copy(), pos)
            else:
                a1, n2 = swap_pairs(a0.copy(), pos); n3 = 0
            f = stats(a1, pos)
            after_all[k] = a1
            row.update({f"{k}_first_before": b["first"], f"{k}_first_after": f["first"],
                        f"{k}_top3_before": b["top3"], f"{k}_top3_after": f["top3"],
                        f"{k}_rank_before": round(b["mean_rank"], 4), f"{k}_rank_after": round(f["mean_rank"], 4),
                        f"{k}_moved": int((a1 != a0).sum()), f"{k}_pair_swaps": n2, f"{k}_triple_moves": n3})
        rows.append(row)
        if t == 0:
            keep = (order, pos, alloc, after_all)
    return pd.DataFrame(rows), keep


def summarize(df, alpha, triples):
    d = {"alpha": alpha, "exchange": "2人と3人" if triples else "2人"}
    for k in RULES:
        for m in ["first_before", "first_after", "top3_before", "top3_after"]:
            d[f"{k}_{m}_pct"] = round(float(df[f"{k}_{m}"].mean() / N * 100), 2)
        d[f"{k}_rank_before"] = round(float(df[f"{k}_rank_before"].mean()), 3)
        d[f"{k}_rank_after"] = round(float(df[f"{k}_rank_after"].mean()), 3)
        d[f"{k}_moved_mean"] = round(float(df[f"{k}_moved"].mean()), 2)
        d[f"{k}_first_gain_pts"] = round(d[f"{k}_first_after_pct"] - d[f"{k}_first_before_pct"], 2)
    for k in ["r2", "r3"]:
        gb = d[f"r1_first_before_pct"] - d[f"{k}_first_before_pct"]
        ga = d[f"r1_first_after_pct"] - d[f"{k}_first_after_pct"]
        d[f"first_gap_r1_{k}_before_pts"] = round(gb, 2)
        d[f"first_gap_r1_{k}_after_pts"] = round(ga, 2)
        d[f"first_gap_r1_{k}_shrink_pct"] = round((1 - ga / gb) * 100, 1) if abs(gb) > 1e-9 else None
        rb = d[f"{k}_rank_before"] - d["r1_rank_before"]
        ra = d[f"{k}_rank_after"] - d["r1_rank_after"]
        d[f"rank_gap_{k}_r1_before"] = round(rb, 3)
        d[f"rank_gap_{k}_r1_after"] = round(ra, 3)
        d[f"rank_gap_{k}_r1_shrink_pct"] = round((1 - ra / rb) * 100, 1)
    return d


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df, keep = run_cell(rng, 1.0, REPS, False)
    base = summarize(df, 1.0, False)
    df.to_csv(RES / "base_reps.csv", index=False)
    order, pos, alloc, after = keep
    lab = lambda a: [COURSES[x] for x in a]
    people = pd.DataFrame({"person_id": np.arange(1, N + 1),
                           "true_order": ["".join(COURSES[x] for x in o) for o in order]})
    for k in RULES:
        people[f"{k}_before"] = lab(alloc[k]); people[f"{k}_after"] = lab(after[k])
        people[f"{k}_rank_before"] = pos[np.arange(N), alloc[k]] + 1
        people[f"{k}_rank_after"] = pos[np.arange(N), after[k]] + 1
    people.to_csv(DATA / "rep1_people.csv", index=False)
    # ③で交換のあとも第1希望に入れない人：その人の第1希望の講座
    r3_after_rank = pos[np.arange(N), after["r3"]] + 1
    miss = pd.Series([COURSES[x] for x in order[r3_after_rank > 1, 0]]).value_counts().reindex(COURSES, fill_value=0)
    want = pd.Series([COURSES[x] for x in order[:, 0]]).value_counts().reindex(COURSES, fill_value=0)
    r1_after_rank = pos[np.arange(N), after["r1"]] + 1
    miss1 = pd.Series([COURSES[x] for x in order[r1_after_rank > 1, 0]]).value_counts().reindex(COURSES, fill_value=0)
    rep1 = {"first_choice_people": want.to_dict(), "r1_after_not_first_by_first_choice": miss1.to_dict(),
            "r3_after_not_first_by_first_choice": miss.to_dict(),
            "r1_after_not_first": int((r1_after_rank > 1).sum()), "r3_after_not_first": int((r3_after_rank > 1).sum()),
            "r3_after_first": int((r3_after_rank == 1).sum())}
    # 第1希望の人数が席（50）を超えた講座の分だけは、どの決まりでも第1希望に入れない（作りどおりの上限）
    cap_bound = []
    rng_b = np.random.default_rng(SEED)
    for t in range(REPS):
        o, _ = make_prefs(rng_b, 1.0)
        cnt = np.bincount(o[:, 0], minlength=K)
        cap_bound.append(np.minimum(cnt, SEAT).sum())
    base["first_upper_bound_pct"] = round(float(np.mean(cap_bound) / N * 100), 2)
    cb = np.array(cap_bound)
    base["reps_r1_r2_at_upper_bound_pct"] = round(float(((df.r1_first_before.values == cb) & (df.r2_first_before.values == cb)
                                                         & (df.r1_first_after.values == cb)).mean() * 100), 1)

    rows = []
    for ai, a in enumerate(ALPHAS):
        for ti, tr in enumerate([False, True]):
            g = np.random.default_rng(SEED * 100 + ai * 10)
            d_, _ = run_cell(g, a, REPS_GRID, tr)
            s = summarize(d_, a, tr)
            ub = []
            g2 = np.random.default_rng(SEED * 100 + ai * 10)
            for t in range(REPS_GRID):
                o, _ = make_prefs(g2, a)
                ub.append(np.minimum(np.bincount(o[:, 0], minlength=K), SEAT).sum())
            s["first_upper_bound_pct"] = round(float(np.mean(ub) / N * 100), 2)
            rows.append(s)
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid.csv", index=False)
    out = {"setup": {"people": N, "courses": K, "seats_each": SEAT, "list_len_r1": L, "weights": W.tolist(),
                     "reps": REPS, "reps_grid": REPS_GRID},
           "base": base, "rep1": rep1, "grid": grid.to_dict("records"),
           "grid_range": {"first_gap_r3_shrink_min": float(grid.first_gap_r1_r3_shrink_pct.min()),
                          "first_gap_r3_shrink_max": float(grid.first_gap_r1_r3_shrink_pct.max()),
                          "rank_gap_r3_shrink_min": float(grid.rank_gap_r3_r1_shrink_pct.min()),
                          "rank_gap_r3_shrink_max": float(grid.rank_gap_r3_r1_shrink_pct.max()),
                          "rank_gap_r2_shrink_min": float(grid.rank_gap_r2_r1_shrink_pct.min()),
                          "rank_gap_r2_shrink_max": float(grid.rank_gap_r2_r1_shrink_pct.max()),
                          "r1_gain_max": float(grid.r1_first_gain_pts.max()),
                          "first_gap_r3_shrink_pairs_only": [float(grid[grid.exchange == "2人"].first_gap_r1_r3_shrink_pct.min()),
                                                             float(grid[grid.exchange == "2人"].first_gap_r1_r3_shrink_pct.max())],
                          "first_gap_r3_after_pairs_only": [float(grid[grid.exchange == "2人"].first_gap_r1_r3_after_pts.min()),
                                                            float(grid[grid.exchange == "2人"].first_gap_r1_r3_after_pts.max())]}}
    json.dump(out, open(RES / "a1318_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：交換の前と後の第1希望の割合（基本）
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    x = np.arange(3); wd = 0.36
    bef = [base[f"{k}_first_before_pct"] for k in RULES]; aft = [base[f"{k}_first_after_pct"] for k in RULES]
    ax.bar(x - wd / 2, bef, wd, color=LIGHT, label="交換の前")
    ax.bar(x + wd / 2, aft, wd, color=BLUE, label="交換の後（2人の交換）")
    for xi, v in zip(x - wd / 2, bef):
        ax.text(xi, v + 1, f"{v}%", ha="center", fontsize=8.5)
    for xi, v in zip(x + wd / 2, aft):
        ax.text(xi, v + 1, f"{v}%", ha="center", fontsize=8.5)
    ax.axhline(base["first_upper_bound_pct"], color=ORANGE, ls="--", lw=1)
    ax.text(2.45, base["first_upper_bound_pct"] + 1.2, f"席で決まる上限 {base['first_upper_bound_pct']}%",
            color=ORANGE, fontsize=8.5, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([RULE_NAMES[k] for k in RULES], fontsize=9.5)
    ax.set_ylim(0, 100); ax.set_ylabel("第1希望に入れた人の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    ax.set_title("交換で③は第1希望が増えるが、①との差は残る（400人、200回の平均）")
    save(fig, "a1318_first_before_after.png", SRC)

    # 図2：平均の順位（前と後）
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    bef = [base[f"{k}_rank_before"] for k in RULES]; aft = [base[f"{k}_rank_after"] for k in RULES]
    ax.bar(x - wd / 2, bef, wd, color=LIGHT, label="交換の前")
    ax.bar(x + wd / 2, aft, wd, color=BLUE, label="交換の後（2人の交換）")
    for xi, v in zip(x - wd / 2, bef):
        ax.text(xi, v + 0.05, f"{v:g}", ha="center", fontsize=8.5)
    for xi, v in zip(x + wd / 2, aft):
        ax.text(xi, v + 0.05, f"{v:g}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([RULE_NAMES[k] for k in RULES], fontsize=9.5)
    ax.set_ylim(0, 5); ax.set_ylabel("入った講座の本当の順位の平均（1が最良）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("入った講座の順位の平均（小さいほど上の希望、200回の平均）")
    save(fig, "a1318_rank_before_after.png", SRC)

    # 図3：確かめ：①と③の差がどれだけ縮んだか
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    xs = np.arange(len(ALPHAS))
    for ti, (tr, col) in enumerate([("2人", LIGHT), ("2人と3人", BLUE)]):
        g = grid[grid.exchange == tr].sort_values("alpha")
        v = g.first_gap_r1_r3_shrink_pct.values
        ax.bar(xs + (ti - 0.5) * wd, v, wd, color=col, label=f"交換：{tr}")
        for xi, vi in zip(xs + (ti - 0.5) * wd, v):
            ax.text(xi, vi + 1, f"{vi}%", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"偏り：重みの{a:g}乗" for a in ALPHAS])
    ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("①と③の第1希望の差が縮んだ割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    ax.set_title("交換で、①と③の第1希望の差はどれだけ縮んだか（各100回の平均）")
    save(fig, "a1318_gap_shrink.png", SRC)
    print(json.dumps({"base": base, "rep1": rep1, "range": out["grid_range"]}, ensure_ascii=False, indent=1))
    print(grid.T.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
