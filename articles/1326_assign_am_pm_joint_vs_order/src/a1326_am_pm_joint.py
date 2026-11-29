"""1326 午前と午後の分科会に割り当てるとき、午前を先に決めてから午後を決めるのと、2つをまとめて決めるのとで、午前も午後も第1希望に入れた人の割合はどれだけ違うのか？（架空のデータ）

作成者が置いた架空の社内の研修の日。参加する人240人。分科会のテーマは6つ（テーマA〜F）で、どれも午前と午後に1回ずつ開く。
各回の枠は44人（午前・午後それぞれ合計264人分＝参加する人の1.1倍）。同じテーマに午前と午後の2回は出られない。
希望：1人ずつ、テーマを行きたい順に並べる。並べ方は、人気の重み（k番目のテーマに exp(-0.3k)）に比例した確率で、1位から順に引く。
行きたい順の1位と2位のテーマを、午前の第1希望と午後の第1希望に振り分ける（どちらを午前にするかは半々の確率）。
午前の希望の順位：1番目＝午前の第1希望、2番目＝午後の第1希望のテーマ、3番目以下＝行きたい順の3位以下。午後も同じ形（2番目は午前の第1希望のテーマ）。
割り当ての決まり（4つ）：
  ①受け付けた順・午前→午後：受け付けた順（でたらめに置く）に、空いている中でいちばん上の希望の午前の回へ入れる。全員の午前が決まってから、同じ順で午後を決める（午前と同じテーマは除く）
  ②受け付けた順・まとめて：受け付けた順に1人ずつ、空いている午前と午後の組から、2つの希望の順位の合計がいちばん小さい組に入れる（同じなら午前の順位が上の組）
  ③順位の合計を最小・午前→午後：午前だけで全員の希望の順位の合計がいちばん小さくなるように決め、そのあと午後を同じように決める（午前と同じテーマは除く）
  ④順位の合計を最小・まとめて：午前と午後の順位の合計を全員で足した値がいちばん小さくなるように、2つを一度に決める
同じ合計の割り当てが複数あるときは、作成者が置いた小さな乱数（1人・1回ごとに0〜0.001）の差で決める。
(1) 基本：60回（希望と受け付けた順を作り直す）
(2) 確かめ：枠の余裕（1.1・1.2・1.3倍）× 人気の偏り（0.1・0.3・0.6）× テーマの数（4・6・8）の27通り、各5回
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds, linear_sum_assignment
from scipy.sparse import coo_matrix
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1326
SRC = "架空の社内の研修の日の分科会（作成者が置いた人気の重み・希望の順位からの乱数、seed 1326）"
N, T, SLACK, SKEW = 240, 6, 1.1, 0.3
REPS, GRID_REPS = 60, 5
RULES = {"order_seq": "①受け付けた順・午前→午後", "order_joint": "②受け付けた順・まとめて",
         "sum_seq": "③順位の合計を最小・午前→午後", "sum_joint": "④順位の合計を最小・まとめて"}
THEMES = "ABCDEFGH"


def r(x, d=4):
    return round(float(x), d)


def make_prefs(rng, n, t, skew):
    """午前・午後の希望の順位（1が第1希望）と、行きたい順"""
    w = np.exp(-skew * np.arange(t)); w /= w.sum()
    # 重みに比例した確率で1位から順に引くのと同じ並びを、重みの対数に乱数の差を足した値の大きい順で作る
    orders = np.argsort(-(np.log(w)[None, :] + rng.gumbel(size=(n, t))), axis=1)
    swap = rng.random(n) < 0.5
    am, pm = orders.copy(), orders.copy()
    am[swap, 0], am[swap, 1] = orders[swap, 1], orders[swap, 0]
    pm[~swap, 0], pm[~swap, 1] = orders[~swap, 1], orders[~swap, 0]
    r_am = np.zeros((n, t), int); r_pm = np.zeros((n, t), int); I = np.arange(n)[:, None]
    r_am[I, am] = np.arange(1, t + 1); r_pm[I, pm] = np.arange(1, t + 1)
    return r_am, r_pm, orders


def assign_sum(cost, cap):
    n, t = cost.shape
    rows, cols = linear_sum_assignment(np.repeat(cost, cap, axis=1))
    out = np.empty(n, int); out[rows] = cols // cap
    return out


def sum_seq(r_am, r_pm, cap, e_am, e_pm):
    am = assign_sum(r_am + e_am, cap)
    c = (r_pm + e_pm).astype(float); c[np.arange(len(am)), am] = 1e4
    return am, assign_sum(c, cap)


def sum_joint(r_am, r_pm, cap, e_am, e_pm):
    n, t = r_am.shape
    pa = np.array([a for a in range(t) for b in range(t) if a != b])
    pb = np.array([b for a in range(t) for b in range(t) if a != b])
    p = len(pa)
    c = ((r_am + e_am)[:, pa] + (r_pm + e_pm)[:, pb]).ravel()
    col = np.arange(n * p); ii = np.repeat(np.arange(n), p); kk = np.tile(np.arange(p), n)
    A = coo_matrix((np.ones(3 * n * p), (np.r_[ii, n + pa[kk], n + t + pb[kk]], np.r_[col, col, col])),
                   shape=(n + 2 * t, n * p)).tocsr()
    res = milp(c, constraints=LinearConstraint(A, np.r_[np.ones(n), np.zeros(2 * t)], np.r_[np.ones(n), np.full(2 * t, cap)]),
               integrality=np.ones(n * p), bounds=Bounds(0, 1))
    assert res.status == 0
    x = res.x.reshape(n, p).argmax(1)
    return pa[x], pb[x]


def order_seq(r_am, r_pm, cap, *_):
    n, t = r_am.shape
    la, lp = np.full(t, cap), np.full(t, cap); am, pm = np.empty(n, int), np.empty(n, int)
    for i in range(n):
        a = next(k for k in np.argsort(r_am[i]) if la[k] > 0); am[i] = a; la[a] -= 1
    for i in range(n):
        b = next((k for k in np.argsort(r_pm[i]) if lp[k] > 0 and k != am[i]), None)
        if b is None:  # 残った午後の回が午前と同じテーマだけのとき：先に決まった人と入れかえる（数えて results に残す）
            f = int(np.flatnonzero(lp > 0)[0])
            j = next(j for j in range(i) if pm[j] != am[i] and am[j] != f)
            b = pm[j]; pm[j] = f; lp[f] -= 1; lp[b] += 1; FALLBACK[0] += 1
        pm[i] = b; lp[b] -= 1
    return am, pm


def order_joint(r_am, r_pm, cap, *_):
    n, t = r_am.shape
    la, lp = np.full(t, cap), np.full(t, cap); am, pm = np.empty(n, int), np.empty(n, int)
    for i in range(n):
        best = None
        for a in range(t):
            if la[a] <= 0:
                continue
            for b in range(t):
                if b == a or lp[b] <= 0:
                    continue
                key = (r_am[i, a] + r_pm[i, b], r_am[i, a])
                if best is None or key < best[0]:
                    best = (key, a, b)
        if best is None:  # 残った午前と午後の回が同じテーマだけのとき：先に決まった人と午後を入れかえる（数えて results に残す）
            a = int(np.flatnonzero(la > 0)[0])
            j = next(j for j in range(i) if pm[j] != a and am[j] != a)
            b = pm[j]; pm[j] = a; lp[a] -= 1; lp[b] += 1; FALLBACK[0] += 1
            best = (None, a, b)
        _, a, b = best; am[i], pm[i] = a, b; la[a] -= 1; lp[b] -= 1
    return am, pm


FALLBACK = [0]
FUNCS = {"order_seq": order_seq, "order_joint": order_joint, "sum_seq": sum_seq, "sum_joint": sum_joint}


def one(seed_key, n, t, slack, skew, keep=False):
    rng = np.random.default_rng(seed_key)
    cap = int(round(n * slack / t))
    r_am, r_pm, orders = make_prefs(rng, n, t, skew)  # 並びは受け付けた順（でたらめ）
    e_am, e_pm = rng.random((n, t)) * 1e-3, rng.random((n, t)) * 1e-3
    I = np.arange(n); out = {}; kept = {}
    for k, f in FUNCS.items():
        am, pm = f(r_am, r_pm, cap, e_am, e_pm)
        assert (am != pm).all() and np.bincount(am, minlength=t).max() <= cap and np.bincount(pm, minlength=t).max() <= cap
        ra, rp = r_am[I, am], r_pm[I, pm]
        pm_first_theme = np.argmin(r_pm, 1)
        out[k] = {"both_first": np.mean((ra == 1) & (rp == 1)), "am_first": np.mean(ra == 1), "pm_first": np.mean(rp == 1),
                  "rank_sum": np.mean(ra + rp), "third_or_lower": np.mean((ra >= 3) | (rp >= 3)),
                  "am_took_pm_first": np.mean(am == pm_first_theme)}
        kept[k] = (am, pm, ra, rp)
    if keep:
        return out, (r_am, r_pm, orders, kept, cap)
    return out


def main():
    t0 = time.time()
    rows = []; rep1 = None
    for rep in range(REPS):
        if rep == 0:
            o, rep1 = one([SEED, 0, rep], N, T, SLACK, SKEW, keep=True)
        else:
            o = one([SEED, 0, rep], N, T, SLACK, SKEW)
        for k, v in o.items():
            rows.append({"rep": rep, "rule": k, **{m: r(x * (1 if m == "rank_sum" else 100), 4) for m, x in v.items()}})
    reps = pd.DataFrame(rows)
    reps.rename(columns={"both_first": "both_first_pct", "am_first": "am_first_pct", "pm_first": "pm_first_pct",
                         "third_or_lower": "third_or_lower_pct", "am_took_pm_first": "am_took_pm_first_pct"}, inplace=True)
    reps.to_csv(RES / "base_reps.csv", index=False)
    g = reps.groupby("rule", sort=False)
    base = []
    for k, lab in RULES.items():
        d = reps[reps.rule == k]
        base.append({"rule": k, "label": lab, "both_first_pct": r(d.both_first_pct.mean(), 2),
                     "both_first_p5_pct": r(np.quantile(d.both_first_pct, .05), 2), "both_first_p95_pct": r(np.quantile(d.both_first_pct, .95), 2),
                     "am_first_pct": r(d.am_first_pct.mean(), 2), "pm_first_pct": r(d.pm_first_pct.mean(), 2),
                     "rank_sum_mean": r(d.rank_sum.mean(), 3), "third_or_lower_pct": r(d.third_or_lower_pct.mean(), 2),
                     "am_took_pm_first_pct": r(d.am_took_pm_first_pct.mean(), 2)})
    base = pd.DataFrame(base); base.to_csv(RES / "base_rules.csv", index=False)
    piv = reps.pivot(index="rep", columns="rule", values="both_first_pct")
    diff_sum = piv.sum_joint - piv.sum_seq; diff_order = piv.order_joint - piv.order_seq
    B = base.set_index("rule")

    # 1回目のデータ
    r_am, r_pm, orders, kept, cap = rep1
    d1 = pd.DataFrame({"person": np.arange(N) + 1, "order": [",".join(THEMES[x] for x in o) for o in orders],
                       "am_first": [THEMES[x] for x in np.argmin(r_am, 1)], "pm_first": [THEMES[x] for x in np.argmin(r_pm, 1)]})
    for k in ("sum_seq", "sum_joint"):
        am, pm, ra, rp = kept[k]
        d1[f"{k}_am"] = [THEMES[x] for x in am]; d1[f"{k}_pm"] = [THEMES[x] for x in pm]
        d1[f"{k}_am_rank"] = ra; d1[f"{k}_pm_rank"] = rp
    d1.to_csv(DATA / "rep1_people.csv", index=False)
    seq_both = (d1.sum_seq_am_rank == 1) & (d1.sum_seq_pm_rank == 1); joint_both = (d1.sum_joint_am_rank == 1) & (d1.sum_joint_pm_rank == 1)
    rep1_sum = {"seq_both_first": int(seq_both.sum()), "joint_both_first": int(joint_both.sum()),
                "seq_only": int((seq_both & ~joint_both).sum()), "joint_only": int((joint_both & ~seq_both).sum()),
                "seq_am_took_pm_first": int((d1.sum_seq_am == d1.pm_first).sum()), "joint_am_took_pm_first": int((d1.sum_joint_am == d1.pm_first).sum()),
                "first_choice_counts_am": {THEMES[t]: int((np.argmin(r_am, 1) == t).sum()) for t in range(T)},
                "first_choice_counts_pm": {THEMES[t]: int((np.argmin(r_pm, 1) == t).sum()) for t in range(T)}, "cap": cap}

    # (2) 確かめ
    print("base sec", time.time() - t0)
    grid = []
    for slack in (1.1, 1.2, 1.3):
        for skew in (0.1, 0.3, 0.6):
            for t in (4, 6, 8):
                acc = {k: [] for k in RULES}
                for rep in range(GRID_REPS):
                    o = one([SEED, 1, int(round(slack * 100)), int(round(skew * 10)), t, rep], N, t, slack, skew)
                    for k in RULES:
                        acc[k].append(o[k])
                row = {"slack": slack, "pop_skew": skew, "n_themes": t, "cap": int(round(N * slack / t))}
                for k in RULES:
                    row[f"{k}_both_first_pct"] = r(np.mean([x["both_first"] for x in acc[k]]) * 100, 2)
                for k in RULES:
                    row[f"{k}_pm_first_pct"] = r(np.mean([x["pm_first"] for x in acc[k]]) * 100, 2)
                row["sum_joint_minus_seq_pt"] = r(row["sum_joint_both_first_pct"] - row["sum_seq_both_first_pct"], 2)
                row["order_joint_minus_seq_pt"] = r(row["order_joint_both_first_pct"] - row["order_seq_both_first_pct"], 2)
                grid.append(row)
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)

    summ = {"base": {"n_people": N, "n_themes": T, "cap_per_session": int(round(N * SLACK / T)), "reps": REPS,
                     "sum_joint_minus_seq_pt": r(diff_sum.mean(), 2), "sum_joint_minus_seq_p5_pt": r(np.quantile(diff_sum, .05), 2),
                     "sum_joint_minus_seq_p95_pt": r(np.quantile(diff_sum, .95), 2), "sum_joint_higher_reps_pct": r((diff_sum > 0).mean() * 100, 1),
                     "order_joint_minus_seq_pt": r(diff_order.mean(), 2), "order_joint_minus_seq_p5_pt": r(np.quantile(diff_order, .05), 2),
                     "order_joint_minus_seq_p95_pt": r(np.quantile(diff_order, .95), 2),
                     "sum_seq_pm_first_minus_both_pt": r(B.loc["sum_seq", "pm_first_pct"] - B.loc["sum_seq", "both_first_pct"], 2)},
            "example_rep1": rep1_sum,
            "grid_summary": {"sum_diff_min_pt": r(grid.sum_joint_minus_seq_pt.min(), 2), "sum_diff_max_pt": r(grid.sum_joint_minus_seq_pt.max(), 2),
                             "sum_diff_positive_n": int((grid.sum_joint_minus_seq_pt > 0).sum()),
                             "order_diff_min_pt": r(grid.order_joint_minus_seq_pt.min(), 2), "order_diff_max_pt": r(grid.order_joint_minus_seq_pt.max(), 2),
                             "sum_diff_by_slack": {str(s): [r(grid[grid.slack == s].sum_joint_minus_seq_pt.min(), 2), r(grid[grid.slack == s].sum_joint_minus_seq_pt.max(), 2)] for s in (1.1, 1.2, 1.3)},
                             "sum_seq_both_range": [r(grid.sum_seq_both_first_pct.min(), 2), r(grid.sum_seq_both_first_pct.max(), 2)],
                             "sum_joint_both_range": [r(grid.sum_joint_both_first_pct.min(), 2), r(grid.sum_joint_both_first_pct.max(), 2)]},
            "order_seq_swaps": None, "run_sec": None}

    # 図1：4つの決まりの「午前も午後も第1希望」
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ys = base.both_first_pct.values; cols = [LIGHT, BLUE, LIGHT, ORANGE]
    ax.barh(range(4)[::-1], ys, color=[GRAY, BLUE, GRAY, ORANGE])
    for i, y in enumerate(ys):
        ax.text(y + 0.8, 3 - i, f"{y:.2f}%", va="center", fontsize=10)
    ax.set_yticks(range(4)[::-1]); ax.set_yticklabels(base.label.values)
    ax.set_xlim(0, 100); ax.set_xlabel("午前も午後も第1希望に入れた人の割合（%、60回の平均）")
    ax.set_title("午前も午後も第1希望に入れた人（240人・テーマ6つ・各回44人）")
    save(fig, "a1326_rules.png", SRC)

    # 図2：③と④の内訳
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    mets = [("am_first_pct", "午前が第1希望"), ("pm_first_pct", "午後が第1希望"), ("both_first_pct", "両方とも第1希望"), ("am_took_pm_first_pct", "午前に午後の第1希望の\nテーマへ入った")]
    x = np.arange(len(mets)); wdt = 0.38
    for j, (k, colr) in enumerate([("sum_seq", GRAY), ("sum_joint", ORANGE)]):
        vals = [B.loc[k, m] for m, _ in mets]
        ax.bar(x + (j - 0.5) * wdt, vals, wdt, color=colr, label=RULES[k])
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 0.5) * wdt, v + 1, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in mets], fontsize=9.5)
    ax.set_ylim(0, 105); ax.set_ylabel("人の割合（%、60回の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("③午前を先に決めると、午後が第1希望の人が減った")
    save(fig, "a1326_breakdown.png", SRC)

    # 図3：確かめ（④−③）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    mx = max(grid.sum_joint_minus_seq_pt.max(), grid.order_joint_minus_seq_pt.max())
    mn = min(0, grid.sum_joint_minus_seq_pt.min(), grid.order_joint_minus_seq_pt.min())
    for ax, t in zip(axes, (4, 6, 8)):
        for slack, colr in zip((1.1, 1.2, 1.3), (INK, ORANGE, BLUE)):
            d = grid[(grid.n_themes == t) & (grid.slack == slack)]
            ax.plot(d.pop_skew, d.sum_joint_minus_seq_pt, "o-", color=colr, label=f"枠の余裕{slack}倍")
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_title(f"テーマ{t}つ", fontsize=11); ax.set_xticks((0.1, 0.3, 0.6)); ax.set_xlabel("人気の偏り")
        ax.set_ylim(mn - 1, mx + 2)
    axes[0].set_ylabel("④−③（ポイント）"); axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("まとめて決めたときに増える「両方とも第1希望」（④−③、27通り・各5回）", fontsize=12, y=1.04)
    save(fig, "a1326_grid.png", SRC + "。各点は5回の平均")

    summ["order_seq_swaps"] = FALLBACK[0]
    summ["run_sec"] = r(time.time() - t0, 1)
    rs = summ.pop("run_sec")
    with open(RES / "a1326_main.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(base.to_string()); print(json.dumps(summ, ensure_ascii=False, indent=1)); print("sec", rs)


if __name__ == "__main__":
    main()
