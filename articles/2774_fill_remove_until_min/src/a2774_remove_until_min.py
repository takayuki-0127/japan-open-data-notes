"""2774 答えが1つに決まる盤から手がかりを消せるだけ消すと、残る手がかりは平均何個で、盤によって何個の幅があるのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769、答えの盤1,000枚）。81個とも埋まった盤から、消す順の後ろから1マスずつ消し、
答えが1つでなくなるなら戻す。81マスを1回ずつ調べ終えたときに残った手がかりの数を、1,000枚で数える。
確かめ：消す順を前からにする（1,000枚）、盤1〜50 で消す順だけを10通り引き直す（種2774）、
盤を作り直す（seed 2774×100＋1〜5、500枚ずつ）、残った手がかりをもう1個消せるか（盤1〜100）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, ladder, is_unique, n_clues, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2774
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画165の共通の場、乱数 seed 2769"
R = lambda x, nd=4: round_half_up(x, nd)
N_RE, N_ORD_BOARDS, N_ORD = 500, 50, 10
KR = range(20, 31)


def summary(label, m):
    m = np.asarray(m)
    assert m.min() >= KR[0] and m.max() <= KR[-1]
    return {"case": label, "n": len(m), "mean": R(m.mean()), "sd": R(m.std()), "min": int(m.min()), "max": int(m.max()),
            "width": int(m.max() - m.min()), "q10": int(q_inv(m, .1)), "median": int(q_inv(m, .5)), "q90": int(q_inv(m, .9)),
            **{f"n{k}": int((m == k).sum()) for k in KR}}


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    LAD = [ladder(b) for b in B]
    m0 = np.array([m for _, m, _ in LAD])
    checks = {c for _, _, c in LAD}
    rows = [summary("場（消す順の後ろから）", m0)]
    # 残った手がかりを、もう1個だけ消せるか（盤1〜100）
    more = 0; tried = 0
    for sn, mk, _ in LAD[:100]:
        p = sn[mk]; assert n_clues(p) == mk
        for i in range(81):
            if p[i]:
                q = p[:]; q[i] = 0; tried += 1; more += is_unique(q)
    # 消す順を前からにする
    m_rev = np.array([ladder({**b, "order": b["order"][::-1]})[1] for b in B])
    rows.append(summary("消す順の前から", m_rev))
    # 盤1〜50 で消す順だけを10通り引き直す
    rng = np.random.default_rng(NO)
    M = np.zeros((N_ORD_BOARDS, N_ORD), int)
    for j in range(N_ORD_BOARDS):
        for r in range(N_ORD):
            M[j, r] = ladder({**B[j], "order": rng.permutation(81).tolist()})[1]
    rows.append(summary("盤1〜50 で消す順を10通り", M.ravel()))
    within = float(M.var(axis=1, ddof=1).mean()); board_means = M.mean(axis=1)
    wd = M.max(axis=1) - M.min(axis=1)
    # 作り直し
    for k in range(1, 6):
        sd = NO * 100 + k
        rows.append(summary(f"作り直し（seed {sd}）", [ladder(b)[1] for b in make_field(seed=sd, n=N_RE)]))
    d = m_rev - m0
    out["main"] = {**rows[0], "checks_per_board": sorted(checks),
                   "removed_mean": R(81 - m0.mean()), "share_23_to_26_pct": R(((m0 >= 23) & (m0 <= 26)).mean() * 100)}
    out["one_more_check"] = {"boards": 100, "clues_tried": tried, "still_unique": more}
    out["reverse_order"] = {"same": int((d == 0).sum()), "fewer_when_reversed": int((d < 0).sum()), "more_when_reversed": int((d > 0).sum()),
                            "diff_min": int(d.min()), "diff_max": int(d.max()), "abs_diff_mean": R(np.abs(d).mean()),
                            "corr": R(np.corrcoef(m0, m_rev)[0, 1])}
    out["same_board_other_orders"] = {
        "boards": N_ORD_BOARDS, "orders": N_ORD, "width_mean": R(wd.mean()), "width_min": int(wd.min()), "width_max": int(wd.max()),
        "within_board_sd": R(np.sqrt(within)), "all500_sd_ddof1": R(M.std(ddof=1)), "within_var_share_pct": R(within / M.var(ddof=1) * 100),
        "board_mean_min": R(board_means.min()), "board_mean_max": R(board_means.max()), "board_mean_sd": R(board_means.std(ddof=1)),
        "expected_board_mean_sd_if_only_order": R(np.sqrt(within / N_ORD)),
        "boards_with_fewer_than_field": int((M.min(axis=1) < m0[:N_ORD_BOARDS]).sum())}
    out["cases"] = rows
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", rows)
    write_csv(DATA / "min_clues_per_board.csv", [{"board": j + 1, "from_back": int(a), "from_front": int(b)} for j, (a, b) in enumerate(zip(m0, m_rev))])
    write_csv(DATA / "same_board_orders.csv", [{"board": j + 1, "field_order": int(m0[j]), **{f"order{r + 1}": int(M[j, r]) for r in range(N_ORD)}}
                                               for j in range(N_ORD_BOARDS)])
    figs(m0, M, rows)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def figs(m0, M, rows):
    # 図1：残った手がかりの数の内訳
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ks = np.arange(20, 30); c = [(m0 == k).sum() for k in ks]
    ax.bar(ks, c, color=BLUE, width=0.75)
    for k, v in zip(ks, c):
        if v:
            ax.text(k, v + 5, f"{v}枚", ha="center", fontsize=9)
    ax.axvline(m0.mean(), color=ORANGE, lw=1.8, ls="--")
    ax.text(27.0, 330, f"平均 {rows[0]['mean']:.3f}個（点線）\n{m0.min()}〜{m0.max()}個", color=ORANGE, fontsize=10)
    ax.set_xticks(ks); ax.set_ylim(0, 400); ax.set_xlabel("消せるだけ消したあとに残った手がかりの数"); ax.set_ylabel("盤の数（1,000枚のうち）")
    save(fig, f"a{NO}_min_clues_hist.png", SRC)
    # 図2：同じ盤で消す順だけを変えたときの幅
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    x = np.arange(1, len(M) + 1)
    ax.vlines(x, M.min(axis=1), M.max(axis=1), color=LIGHT, lw=5, label="消す順10通りの最小〜最大")
    ax.plot(x, M.mean(axis=1), "o", color=BLUE, ms=4.5, label="消す順10通りの平均")
    ax.plot(x, m0[:len(M)], "x", color=ORANGE, ms=6, mew=1.6, label="場の消す順")
    ax.set_ylim(20, 30.5); ax.set_xlim(0, len(M) + 1); ax.set_xlabel("盤の番号（盤1〜50）"); ax.set_ylabel("残った手がかりの数（個）")
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9)
    save(fig, f"a{NO}_same_board_orders.png", SRC + "。消す順の引き直しは seed 2774。縦の軸は20個から")
    # 図3：置き方を変えたとき
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    y = np.arange(len(rows))[::-1]
    for yy, r in zip(y, rows):
        ax.plot([r["min"], r["max"]], [yy, yy], color=LIGHT, lw=6, solid_capstyle="butt")
        ax.plot([r["q10"], r["q90"]], [yy, yy], color=BLUE, lw=6, solid_capstyle="butt")
        ax.plot(r["mean"], yy, "D", color=ORANGE, ms=7)
        ax.text(29.4, yy, f"平均 {r['mean']:.3f}（{r['min']}〜{r['max']}）", va="center", fontsize=9)
    ax.set_yticks(y, [f"{r['case']}\n{r['n']:,}{'回' if '10通り' in r['case'] else '枚'}" for r in rows], fontsize=9); ax.set_xlim(19.5, 32.5); ax.set_xticks(range(20, 30))
    ax.set_xlabel("残った手がかりの数（個）")
    save(fig, f"a{NO}_cases.png", SRC + "。薄い帯は最小〜最大、濃い帯は10%点〜90%点、ひし形は平均")


if __name__ == "__main__":
    main()
