"""2578 1日ずつ式で進めるのと、1匹ずつ動かすシミュレーションとで、1,000日のうちに食べる側がいなくなる割合は何%と何%なのか？（箱庭の生き物）

企画149の共通の場（場の種2577）のまま。式（期待値で1本、その日の終わりに1未満なら0）と、
1匹ずつ1,000回で、1,000日目までに食べる側の数が0になった割合を数える。
確かめ：200日・500日までの割合、種を変える（257801〜257805）、いなくなった日の分布。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, gone_day, field_check, FIELD_EXPECTED, FIELD_SEED, q_inv, round_half_up as r,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2578
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の箱庭のゲーム、企画149の共通の場（場の種2577）"
CUTS = (200, 500, 1000)


def gone_stats(s):
    gN, gP = gone_day(s["N"]), gone_day(s["P"])
    out = {"runs": int(len(gP)),
           "gone_P_pct": r(100 * (gP >= 0).mean(), 1), "gone_P_runs": int((gP >= 0).sum()),
           "gone_N_pct": r(100 * (gN >= 0).mean(), 1), "gone_N_runs": int((gN >= 0).sum()),
           "gone_both_pct": r(100 * ((gN >= 0) & (gP >= 0)).mean(), 1),
           "gone_both_runs": int(((gN >= 0) & (gP >= 0)).sum())}
    for c in CUTS:
        out[f"gone_P_by{c}_pct"] = r(100 * ((gP >= 0) & (gP <= c)).mean(), 1)
    return out, gN, gP


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    d = simulate(det=True)
    dN, dP = d["N"][:, 0], d["P"][:, 0]
    s = simulate()
    N, P = s["N"], s["P"]
    st, gN, gP = gone_stats(s)
    g = gP[gP >= 0]
    # 食べる側がいなくなった回で、食べられる側との順
    both = (gN >= 0) & (gP >= 0)
    p_only = (gP >= 0) & (gN < 0)
    n_first = both & (gN < gP)
    p_first = both & (gP < gN)
    same = both & (gP == gN)
    minP_alive = P[:, gP < 0].min(axis=0)
    det = {"gone_P": bool(gone_day(dP) >= 0), "gone_N": bool(gone_day(dN) >= 0), "gone_P_pct": 0.0 if gone_day(dP) < 0 else 100.0,
           "P_min": r(dP.min(), 3), "P_min_day": int(np.argmin(dP)),
           "P_min_after_day100": r(dP[100:].min(), 3), "P_min_after_day100_day": int(100 + np.argmin(dP[100:])),
           "N_min": r(dN.min(), 3), "N_min_day": int(np.argmin(dN))}
    sto = dict(st)
    sto.update({"gone_P_day_mean": r(g.mean(), 3), "gone_P_day_median": r(q_inv(g, 0.5), 3),
                "gone_P_day_q10": r(q_inv(g, 0.1), 3), "gone_P_day_q90": r(q_inv(g, 0.9), 3),
                "gone_P_day_min": int(g.min()), "gone_P_day_max": int(g.max()),
                "P_gone_N_stayed_runs": int(p_only.sum()), "both_N_first_runs": int(n_first.sum()),
                "both_P_first_runs": int(p_first.sum()), "both_same_day_runs": int(same.sum()),
                "P_stayed_runs": int((gP < 0).sum()),
                "P_stayed_min_median": r(q_inv(minP_alive, 0.5), 3), "P_stayed_min_q10": r(q_inv(minP_alive, 0.1), 3),
                "P_stayed_min_q90": r(q_inv(minP_alive, 0.9), 3),
                "P_stayed_min_le3_runs": int((minP_alive <= 3).sum())})
    out["main"] = {"formula": det, "individual": sto}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：種を変える ----
    rob = [dict(variant="種2577（共通の場）", seed=FIELD_SEED, **{k: st[k] for k in st if k != "runs"})]
    cum_seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        sk, _, gPk = gone_stats(simulate(seed=sd))
        rob.append(dict(variant=f"種{sd}", seed=sd, **{kk: sk[kk] for kk in sk if kk != "runs"}))
        cum_seeds.append([100 * ((gPk >= 0) & (gPk <= t)).mean() for t in range(1001)])
        print("seed", sd, round(time.time() - t0, 1))
    out["robust"] = rob
    vals = [x["gone_P_pct"] for x in rob[1:]]
    out["robust_range_gone_P_pct"] = [min(vals), max(vals)]

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(str(x[k]) for k in ks) + "\n")
    cumP = np.array([100 * ((gP >= 0) & (gP <= t)).mean() for t in range(1001)])
    cumN = np.array([100 * ((gN >= 0) & (gN <= t)).mean() for t in range(1001)])
    with open(DATA / "gone_by_day.csv", "w", encoding="utf-8") as f:
        f.write("day,formula_predator,gone_predator_pct,gone_prey_pct\n")
        for t in range(1001):
            f.write(f"{t},{dP[t]:.6f},{cumP[t]:.1f},{cumN[t]:.1f}\n")
    with open(DATA / "runs_gone.csv", "w", encoding="utf-8") as f:
        f.write("run,gone_day_prey,gone_day_predator,min_predator\n")
        for j in range(len(gP)):
            f.write(f"{j + 1},{gN[j]},{gP[j]},{int(P[:, j].min())}\n")

    # ---- 図1：食べる側の数の動き（式と1匹ずつの10回） ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    days = np.arange(1001)
    first10 = range(10)
    for j in first10:
        gone = gP[j] >= 0
        ax.plot(days, P[:, j], color=ORANGE if gone else LIGHT, lw=0.9 if gone else 0.7, alpha=0.95,
                label=("1匹ずつ：いなくなった回" if gone else "1匹ずつ：1,000日いた回") if j == min(
                    [i for i in first10 if (gP[i] >= 0) == gone]) else None)
    ax.plot(days, dP, color=INK, lw=1.6, label="式の1本")
    ax.set_xlim(0, 1000); ax.set_ylim(0, None)
    ax.set_xlabel("日"); ax.set_ylabel("食べる側の数（匹）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    n_gone10 = int((gP[:10] >= 0).sum())
    ax.set_title(f"食べる側の数：式は1未満にならず、1匹ずつの最初の10回では{n_gone10}回がいなくなった")
    save(fig, f"a{NO}_predator_paths.png", SRC + "。1匹ずつは種2577の1〜10回目")

    # ---- 図2：いなくなった割合の積み上がり ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    cs = np.array(cum_seeds)
    ax.fill_between(days, cs.min(axis=0), cs.max(axis=0), color=LIGHT, alpha=0.6, label="種257801〜257805 の幅（食べる側）")
    ax.plot(days, cumP, color=ORANGE, lw=1.8, label=f"1匹ずつ：食べる側（1,000日で{st['gone_P_pct']:.1f}%）")
    ax.plot(days, cumN, color=BLUE, lw=1.2, ls="--", label=f"1匹ずつ：食べられる側（{st['gone_N_pct']:.1f}%）")
    ax.plot(days, np.zeros(1001), color=INK, lw=1.8, label="式：食べる側（0%）")
    for c in (200, 500):
        ax.plot(c, st[f"gone_P_by{c}_pct"], "o", color=ORANGE, ms=5)
        ax.text(c + 15, st[f"gone_P_by{c}_pct"] - 1.6, f"{c}日まで {st[f'gone_P_by{c}_pct']:.1f}%", ha="left", fontsize=8.5)
    ax.set_xlim(0, 1000); ax.set_ylim(-0.5, 30)
    ax.set_xlabel("日"); ax.set_ylabel("その日までにいなくなった回の割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("1,000回のうち、その日までに0になった回の割合")
    save(fig, f"a{NO}_gone_cumulative.png", SRC + "。1匹ずつ1,000回（種2577）")

    # ---- 図3：いなくなった日の分布 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(g, bins=np.arange(0, 1001, 50), color=ORANGE, edgecolor="white")
    ax.axvline(sto["gone_P_day_mean"], color=INK, lw=1.2, ls="--", label=f"平均 {sto['gone_P_day_mean']:.3f}日目")
    ax.set_xlim(0, 1000)
    ax.set_xlabel("食べる側がいなくなった日（50日ごと）"); ax.set_ylabel("回の数")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"食べる側がいなくなった{st['gone_P_runs']}回の、いなくなった日")
    save(fig, f"a{NO}_gone_day_hist.png", SRC + "。1匹ずつ1,000回（種2577）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
