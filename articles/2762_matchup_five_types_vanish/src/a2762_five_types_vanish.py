"""2762 5つの型で、全部の型に勝ち越す型がないのに、200日後に使われる割合が0に近づく型はいくつ出るのか？（相性表）

企画164の共通の場（5つの型の表 TABLE5、選び直す人5%）。「0に近づく」＝101〜200日の平均が2%未満（この記事で決めた線）。
式の値・乱数を使わない割合のくり返しの値・シミュレーション（1,000回）の値を分けて出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, iterate, eq_iter, equilibrium, random_tables, field_check, q_inv, round_half_up, table_pick,
                    FIELD_EXPECTED, TABLE5, TYPES5, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SEED, REPS, LINE = 2762, 1000, 0.02
SRC = "出典：作成者が置いた架空のデータ（記事2762）"


def dist(c):
    c = np.asarray(c)
    return {str(int(k)): int((c == k).sum()) for k in np.unique(c)}


def day_below(x, line):
    """その日から200日目までずっと line 未満になる最初の日（200日目が line 以上なら None）"""
    k = np.nonzero(x >= line)[0]
    if len(k) == 0:
        return 1
    return int(k[-1]) + 2 if k[-1] + 1 < len(x) else None


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    S = simulate(TABLE5, reps=REPS, seed=SEED); X, n = S["X"], S["n"]
    mm = X[:, 100:].mean(1); d200 = X[:, -1]
    e = equilibrium(TABLE5); ei = eq_iter(TABLE5); it = iterate(TABLE5)["X"][0]
    cnt = (mm < LINE).sum(1)
    out["main"] = {
        "beats": (TABLE5 > 0.5).sum(1).tolist(), "table_mean_pct": (TABLE5.mean(1) * 100).tolist(),
        "formula_pct": (e * 100).tolist(), "formula_zero": [TYPES5[i] for i in np.nonzero(e < 1e-9)[0]],
        "formula_winrate_pct": ((TABLE5 @ e) * 100).tolist(), "formula_winrate_minus50_pt": ((TABLE5 @ e - 0.5) * 100).tolist(),
        "iter_settled_pct": (ei * 100).tolist(), "iter_101_200_pct": (it[100:].mean(0) * 100).tolist(),
        "sim_101_200_pct": (mm.mean(0) * 100).tolist(),
        "sim_101_200_q10_pct": [float(q_inv(mm[:, i], 0.1) * 100) for i in range(5)],
        "sim_101_200_q90_pct": [float(q_inv(mm[:, i], 0.9) * 100) for i in range(5)],
        "sim_day200_pct": (d200.mean(0) * 100).tolist(),
        "sim_day200_people": n[:, -1].mean(0).tolist(),
        "count_lt2_runs": dist(cnt), "types_lt2_runs": {t: int((mm[:, i] < LINE).sum()) for i, t in enumerate(TYPES5)},
        "day200_exact_zero_runs": {t: int((n[:, -1, i] == 0).sum()) for i, t in enumerate(TYPES5)},
        "any_day_zero_runs": {t: int((n[:, :, i] == 0).any(1).sum()) for i, t in enumerate(TYPES5)},
        "iter_day_below2": {t: day_below(it[:, i], LINE) for i, t in enumerate(TYPES5)}}

    # ---- 確かめ：線を変える・200日目で見る・選び直す人の割合を変える ----
    lines = []

    def addl(name, M):
        for ln in (0.01, 0.02, 0.05):
            c = (M < ln).sum(1)
            lines.append({"variant": name, "line_pct": ln * 100, "count_mean": float(c.mean()),
                          **{f"runs_{k}": int((c == k).sum()) for k in range(4)},
                          **{f"share_{t}_pct": float(M[:, i].mean() * 100) for i, t in enumerate(TYPES5)}})
    addl("101〜200日の平均（選び直す人5%）", mm)
    addl("200日目の値（選び直す人5%）", d200)
    for m in (0.01, 0.10):
        Xm = simulate(TABLE5, reps=REPS, seed=SEED, m=m)["X"]
        addl(f"101〜200日の平均（選び直す人{int(m * 100)}%）", Xm[:, 100:].mean(1))
    out["lines"] = lines

    # ---- 確かめ：でたらめな表200枚 ----
    tabs = random_tables(SEED, 200); rows = []
    for i, W in enumerate(tabs):
        dom = bool((W > 0.5).sum(1).max() == 4)
        ew = equilibrium(W)
        r = {"table": i, "one_beats_all": int(dom), "formula_zero": int((ew < 1e-9).sum()),
             "iter_lt2": "", "iter_last100_move_pt": "", "sim_lt2": "", "most_beats_type_formula_zero": ""}
        if not dom:
            iw = iterate(W, days=2000)["X"][0]
            r["iter_lt2"] = int((iw[-1] < LINE).sum())
            r["iter_last100_move_pt"] = float((iw[-100:].max(0) - iw[-100:].min(0)).max() * 100)
            sm = simulate(W, seed=SEED * 1000 + i)["X"][0, 100:].mean(0)
            r["sim_lt2"] = int((sm < LINE).sum())
            top = table_pick(W)
            r["most_beats_type_formula_zero"] = int(ew[top] < 1e-9)
        rows.append(r)
    nd = [r for r in rows if not r["one_beats_all"]]
    f0, s2, i2 = (np.array([r[k] for r in nd]) for k in ("formula_zero", "sim_lt2", "iter_lt2"))
    out["random200"] = {"tables": 200, "no_type_beats_all": len(nd), "formula_zero_dist": dist(f0), "iter_lt2_dist": dist(i2),
                        "sim_lt2_dist": dist(s2), "sim_equals_formula": int((s2 == f0).sum()), "sim_at_least_one": int((s2 >= 1).sum()),
                        "sim_mean": float(s2.mean()),
                        "iter_not_settled_over_0p1pt": int(sum(r["iter_last100_move_pt"] > 0.1 for r in nd)),
                        "most_beats_type_formula_zero": int(sum(r["most_beats_type_formula_zero"] for r in nd))}

    with open(RES / "a2762_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0]); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "lines.csv", lines)
    wcsv(RES / "random_tables.csv", rows)
    Xm = X.mean(0)
    with open(DATA / "daily_mean.csv", "w", encoding="utf-8") as f:
        f.write("day," + ",".join(f"sim_{t}" for t in TYPES5) + "," + ",".join(f"iter_{t}" for t in TYPES5) + "\n")
        for k in range(200):
            f.write(f"{k + 1}," + ",".join(f"{v:.6f}" for v in np.r_[Xm[k], it[k]]) + "\n")

    col = [ORANGE, GREEN, GRAY, BLUE, INK]
    # ---- 図1：日ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); dd = np.arange(1, 201)
    for i, t in enumerate(TYPES5):
        ax.plot(dd, Xm[:, i] * 100, color=col[i], lw=1.8, label=f"型{t}")
    ax.axhline(2, color=ORANGE, lw=0.9, ls="--"); ax.text(203, 2, "2%の線", fontsize=8.5, va="center", color=ORANGE)
    ax.set_xlim(1, 200); ax.set_ylim(0, 56); ax.set_xlabel("日"); ax.set_ylabel("使われる割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=5, loc="upper center")
    ax.set_title("型Aと型Cは2%を下回ったまま、0にはならずに残る")
    save(fig, "a2762_daily_share.png", SRC + "。シミュレーション1,000回の日ごとの平均")

    # ---- 図2：3つの値を分けて ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [3, 2]})
    sets = [("式の値", e * 100, LIGHT), ("くり返しの落ち着いた値", ei * 100, GRAY),
            ("シミュレーション（101〜200日の平均）", mm.mean(0) * 100, BLUE)]
    for ax, idx, tt, top, off in ((axes[0], [0, 1, 2, 3, 4], "5つの型", 76, 0.8), (axes[1], [0, 2], "0に近づいた型だけを拡大", 2.4, 0.03)):
        for j, (nm, v, c) in enumerate(sets):
            p = np.arange(len(idx)) + (j - 1) * 0.28
            ax.bar(p, v[idx], 0.26, color=c, label=nm)
            for a, b in zip(p, v[idx]):
                ax.text(a, b + off, f"{round_half_up(round(b, 8), 2):.2f}" if len(idx) == 2 else f"{round_half_up(round(b, 8), 1):.1f}", ha="center", fontsize=8.5 if len(idx) == 2 else 7)
        ax.set_xticks(range(len(idx))); ax.set_xticklabels([f"型{TYPES5[i]}" for i in idx]); ax.set_ylim(0, top); ax.set_title(tt, fontsize=12)
    axes[0].set_ylabel("使われる割合（%）"); axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[1].axhline(2, color=ORANGE, lw=0.9, ls="--"); axes[1].text(0.5, 2.04, "2%の線", fontsize=8.5, color=ORANGE, ha="center")
    save(fig, "a2762_three_values.png", SRC + "。くり返し＝乱数を使わない日ごとの計算を5,000日", y=-0.03)

    # ---- 図3：でたらめな表 ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); ks = list(range(int(max(f0.max(), s2.max(), i2.max())) + 1))
    for j, (nm, c, cl) in enumerate((("式で0になる型の数", f0, LIGHT), ("くり返しの落ち着いた値が2%未満の型の数", i2, GRAY),
                                     ("シミュレーションで2%未満の型の数", s2, BLUE))):
        v = [int((c == k).sum()) for k in ks]; p = np.arange(len(v)) + (j - 1) * 0.28
        ax.bar(p, v, 0.26, color=cl, label=nm)
        for a, b in zip(p, v):
            ax.text(a, b + 1.5, str(b), ha="center", fontsize=9)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}つ" for k in ks]); ax.set_ylim(0, 175)
    ax.set_xlabel("0に近づいた型の数"); ax.set_ylabel(f"表の枚数（{len(nd)}枚のうち）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("表を作り直しても、式では多くの表で2つの型が0になる")
    save(fig, "a2762_random_tables.png", SRC + f"。でたらめな表200枚のうち全部に勝ち越す型がない{len(nd)}枚。シミュレーションは1枚1回")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
