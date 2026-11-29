"""1335 計算を途中で打ち切った答えは、本当にいちばん良い答えとどれだけ差があり、計算が示す「差はこれ以下」はその差をどれだけ大きく見せるのか？（架空のデータ）

作成者が置いた架空の部品工場。1種類の部品について、注文60件（1件5〜40個）のうち、どれを受けて作るかを決める。
1件は分けて作れない（受けるか受けないか）。1件を作るには、1個あたりの材料（計画ごとに3〜8kg）×個数に、段取りの材料30kgを足した量を使う。
材料の上限は、全部の注文を作るのに要る材料の50%（切り捨て）。良さは「足りない個数」（受けなかった注文の個数の合計）で、小さいほど良い。

いちばん良い計画を選ぶ計算：注文を「材料1kgあたりの個数」の多い順に並べ、1件ずつ「受ける」「受けない」の枝に分けて調べる。
まだ調べていない枝には、「注文を分けて作れるとしたら」の値で、その枝でどんなに良くても足りない個数はこれより減らない、という見込みを付け、
今の答えより良くなる見込みのない枝は捨てる。途中で打ち切ったときに計算が示す「差はこれ以下」は、
今の答えの足りない個数 − 残った枝の見込みのうちいちばん良い値。
本当にいちばん良い答えは、別の数え方（材料の量ごとに作れる個数の最大を表にして全部数える）で求める。
(1) 基本の200計画で、調べた枝の数 1・100・1,000・10,000・100,000 で打ち切ったときの本当の差と、計算が示す差の上限を数える
(2) 確かめ：注文の件数40・60・80件 × 材料の上限30・50・70% の9通り（各100計画、10,000枝まで）
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1335
SRC = "架空の部品工場の注文（作成者が置いた個数・材料・上限からの乱数、seed 1335）"
SETUP = 30
CHECKS = [1, 100, 1000, 10000, 100000]
GRID_CHECKS = [1, 100, 1000, 10000]


def r(x, d=4):
    return None if x is None else round(float(x), d)


def make(rng, K=60, tight=0.5):
    a = int(rng.integers(3, 9))
    q = rng.integers(5, 41, size=K)
    w = q * a + SETUP
    cap = int(np.floor(w.sum() * tight))
    return a, q, w, cap


def best_by_table(q, w, cap):
    """材料の量ごとに、作れる個数の最大を表にして全部数える"""
    best = np.zeros(cap + 1, dtype=np.int64)
    for qi, wi in zip(q, w):
        if wi <= cap:
            best[wi:] = np.maximum(best[wi:], best[:cap + 1 - wi] + qi)
    return int(best[cap])


def branch_search(q, w, cap, checks):
    """枝に分けて調べる計算。checks の枝の数ごとに（今の答えの作る個数, 見込みのいちばん良い作る個数, 終わったか）を返す"""
    order = sorted(range(len(q)), key=lambda i: (-q[i] / w[i], i))
    v = [int(q[i]) for i in order]
    ww = [int(w[i]) for i in order]
    n = len(v)

    def bound(k, room, val):
        while k < n and ww[k] <= room:
            room -= ww[k]
            val += v[k]
            k += 1
        return val + (v[k] * room) // ww[k] if k < n else val

    # 初めの答え：並べた順に、入るものを受ける
    room, inc = cap, 0
    for k in range(n):
        if ww[k] <= room:
            room -= ww[k]
            inc += v[k]
    stack = [(0, cap, 0, bound(0, cap, 0))]
    nodes, out, ci = 0, {}, 0
    while stack and ci < len(checks):
        k, room, val, ub = stack.pop()
        if ub <= inc:
            continue
        nodes += 1
        if k < n:
            ub0 = bound(k + 1, room, val)
            if ub0 > inc:
                stack.append((k + 1, room, val, ub0))
            if ww[k] <= room:
                nv = val + v[k]
                ub1 = bound(k + 1, room - ww[k], nv)
                if nv > inc:
                    inc = nv
                if ub1 > inc:
                    stack.append((k + 1, room - ww[k], nv, ub1))
        while ci < len(checks) and nodes >= checks[ci]:
            gb = max([s[3] for s in stack if s[3] > inc] + [inc])
            out[checks[ci]] = (inc, gb, False)
            ci += 1
    if ci < len(checks):
        # 枝が尽きた＝計算が終わった
        for c in checks[ci:]:
            out[c] = (inc, inc, True)
    return out, nodes


def run(rng, plans, K, tight, checks, keep=False):
    rows = []
    for p in range(plans):
        a, q, w, cap = make(rng, K, tight)
        total = int(q.sum())
        best = best_by_table(q, w, cap)
        out, nodes = branch_search(q, w, cap, checks)
        row = {"plan": p + 1, "kg_per_unit": a, "orders_units": total, "material_cap": cap,
               "best_short": total - best, "nodes_to_finish": nodes if out[checks[-1]][2] else None}
        for c in checks:
            inc, gb, fin = out[c]
            row[f"short_{c}"] = total - inc
            row[f"gap_true_{c}"] = best - inc
            row[f"gap_shown_{c}"] = gb - inc
            row[f"done_{c}"] = int(fin)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df, checks):
    out = []
    for c in checks:
        tg, sg, fin = df[f"gap_true_{c}"], df[f"gap_shown_{c}"], df[f"done_{c}"]
        out.append({
            "branches": c,
            "finished_share_pct": r(fin.mean() * 100, 2),
            "already_best_share_pct": r((tg == 0).mean() * 100, 2),
            "true_gap_mean_units": r(tg.mean(), 3),
            "shown_gap_mean_units": r(sg.mean(), 3),
            "shown_gap_p90_units": r(np.percentile(sg, 90), 2),
            "shown_gap_max_units": int(sg.max()),
            "best_but_shown_gt0_pct": r(((tg == 0) & (sg > 0)).mean() * 100, 2),
            "shown_over_true_ratio": r(sg.sum() / tg.sum(), 3) if tg.sum() > 0 else None,
            "true_gap_pct_of_best_short": r(tg.sum() / df["best_short"].sum() * 100, 3),
            "shown_gap_pct_of_best_short": r(sg.sum() / df["best_short"].sum() * 100, 3),
            "shown_ge_true_all": bool((sg >= tg).all()),
        })
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base = run(rng, 200, 60, 0.5, CHECKS)
    base.to_csv(DATA / "plans_base.csv", index=False)
    base_sum = summarize(base, CHECKS)
    fin = base[base["nodes_to_finish"].notna()]
    check_finished = bool((fin[f"gap_true_{CHECKS[-1]}"] == 0).all())

    grid = []
    for K in [40, 60, 80]:
        for tight in [0.3, 0.5, 0.7]:
            g = run(rng, 100, K, tight, GRID_CHECKS)
            for s in summarize(g, GRID_CHECKS):
                grid.append({"orders": K, "material_cap_pct": int(tight * 100), **s,
                             "best_short_mean_units": r(g["best_short"].mean(), 2)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    g1000 = grid[grid["branches"] == 1000]
    g1 = grid[grid["branches"] == 1]

    main_json = {
        "setting": {"orders": 60, "units_per_order": "5〜40個（等しい確率）", "kg_per_unit": "計画ごとに3〜8kg",
                    "setup_kg": SETUP, "material_cap": "全部の注文に要る材料の50%（切り捨て）", "plans": 200,
                    "checks_branches": CHECKS, "seed": SEED},
        "base_scale": {"orders_units_mean": r(base["orders_units"].mean(), 2),
                       "best_short_mean_units": r(base["best_short"].mean(), 2),
                       "best_short_min_units": int(base["best_short"].min()),
                       "best_short_max_units": int(base["best_short"].max())},
        "base_by_branches": base_sum,
        "base_finish": {"finished_within_100000_count": int(len(fin)), "finished_within_100000_pct": r(len(fin) / len(base) * 100, 2),
                        "branches_to_finish_median": r(fin["nodes_to_finish"].median(), 1),
                        "branches_to_finish_max": int(fin["nodes_to_finish"].max()),
                        "finished_equal_table_best": check_finished},
        "grid_at_1": {
            "already_best_pct_range": [r(g1["already_best_share_pct"].min(), 2), r(g1["already_best_share_pct"].max(), 2)],
            "true_gap_mean_range": [r(g1["true_gap_mean_units"].min(), 3), r(g1["true_gap_mean_units"].max(), 3)],
            "shown_gap_mean_range": [r(g1["shown_gap_mean_units"].min(), 3), r(g1["shown_gap_mean_units"].max(), 3)],
            "shown_over_true_ratio_range": [r(g1["shown_over_true_ratio"].min(), 3), r(g1["shown_over_true_ratio"].max(), 3)],
        },
        "grid_at_1000": {
            "already_best_pct_range": [r(g1000["already_best_share_pct"].min(), 2), r(g1000["already_best_share_pct"].max(), 2)],
            "true_gap_mean_range": [r(g1000["true_gap_mean_units"].min(), 3), r(g1000["true_gap_mean_units"].max(), 3)],
            "shown_gap_mean_range": [r(g1000["shown_gap_mean_units"].min(), 3), r(g1000["shown_gap_mean_units"].max(), 3)],
            "best_but_shown_gt0_pct_range": [r(g1000["best_but_shown_gt0_pct"].min(), 2), r(g1000["best_but_shown_gt0_pct"].max(), 2)],
            "finished_pct_range": [r(g1000["finished_share_pct"].min(), 2), r(g1000["finished_share_pct"].max(), 2)],
            "shown_ge_true_all": bool(grid["shown_ge_true_all"].all()),
        },
    }
    with open(RES / "a1335_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：打ち切った枝の数ごとの本当の差と計算が示す上限
    bs = pd.DataFrame(base_sum)
    labels = [f"{c:,}" for c in CHECKS]
    x = np.arange(len(CHECKS))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    b1 = ax.bar(x - 0.2, bs["true_gap_mean_units"], 0.4, color=BLUE, label="本当にいちばん良い答えとの差")
    b2 = ax.bar(x + 0.2, bs["shown_gap_mean_units"], 0.4, color=ORANGE, label="計算が示す「差はこれ以下」")
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.04, f"{bb.get_height():.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, labels)
    ax.set_xlabel("打ち切るまでに調べた枝の数")
    ax.set_ylabel("足りない個数の差（1計画の平均、個）")
    ax.set_ylim(0, max(bs["shown_gap_mean_units"]) * 1.2)
    ax.set_title("打ち切った答えの差と、計算が示す差の上限（基本の200計画）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1335_gap_by_branches.png", SRC)

    # 図2：割合
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    w3 = 0.27
    for i, (col, lab, colr) in enumerate([("already_best_share_pct", "今の答えがすでにいちばん良い", BLUE),
                                          ("best_but_shown_gt0_pct", "いちばん良いのに上限が0でない", ORANGE),
                                          ("finished_share_pct", "計算が終わった（上限が0）", GREEN)]):
        bars = ax.bar(x + (i - 1) * w3, bs[col], w3, color=colr, label=lab)
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1, f"{bb.get_height():.1f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, labels)
    ax.set_xlabel("打ち切るまでに調べた枝の数")
    ax.set_ylabel("200計画のうちの割合（%）")
    ax.set_ylim(0, 112)
    ax.set_title("いちばん良い答えに着いていても、計算はまだ終わらない")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=1)
    save(fig, "a1335_shares.png", SRC)

    # 図3：9通り（1,000枝で打ち切り）
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    gl = [f"{int(o)}件\n{int(t)}%" for o, t in zip(g1000["orders"], g1000["material_cap_pct"])]
    xx = np.arange(len(g1000))
    b1 = ax.bar(xx - 0.2, g1000["true_gap_mean_units"], 0.4, color=BLUE, label="本当にいちばん良い答えとの差")
    b2 = ax.bar(xx + 0.2, g1000["shown_gap_mean_units"], 0.4, color=ORANGE, label="計算が示す「差はこれ以下」")
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.04, f"{bb.get_height():.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(xx, gl, fontsize=8.5)
    ax.set_xlabel("注文の件数／材料の上限（全部の注文に要る材料に対する%）")
    ax.set_ylabel("足りない個数の差（1計画の平均、個）")
    ax.set_ylim(0, max(g1000["shown_gap_mean_units"]) * 1.2)
    ax.set_title("1,000枝で打ち切ったとき（9通り、各100計画）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1335_grid.png", SRC)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
