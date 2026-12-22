"""2764 使われる割合の1位の型は、相性表の勝つ割合の平均がいちばん高い型と同じなのか、5つの型の表で何回に何回合うのか？（相性表）

企画164の共通の場（選び直す人5%）に、でたらめな5つの型の表 random_tables(2764, 100) を当てる。
使われる割合の1位は、式の値・乱数を使わない割合のくり返しの値・シミュレーション（1枚1回）の値で別々に出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, table_pick, iterate, equilibrium, random_tables, field_check, round_half_up, FIELD_EXPECTED, TABLE5, TYPES5,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SEED, NT = 2764, 100
SRC = "出典：作成者が置いた架空のデータ（記事2764）"


def top(v):
    """1位の型（同じ値の1位が2つ以上あれば、前の型）"""
    v = np.asarray(v)
    return int(np.nonzero(v > v.max() - 1e-9)[0][0])


def tops(v):
    """1位の型の集まり（計算の端数の分だけ違う値は同じ値とみなす）"""
    v = np.asarray(v)
    return {int(k) for k in np.nonzero(v > v.max() - 1e-9)[0]}


def hit(a, b):
    """合ったか：同じ値の1位が2つ以上あるときは、どれか1つでも合えば合ったと数える"""
    return int(bool(tops(a) & tops(b)))


def names(v):
    return "・".join(TYPES5[k] for k in sorted(tops(v)))


def table_row(i, W, extra_seeds=()):
    mean = W.mean(1); e = equilibrium(W)
    it = iterate(W, days=2000)["X"][0]
    s = simulate(W, seed=SEED * 1000 + i)["X"][0, 100:].mean(0)
    order = np.argsort(-s, kind="stable"); beats = (W > 0.5).sum(1)
    tm = min(tops(mean), key=lambda k: list(order).index(k))      # 平均の1位（同じ平均なら、割合の順位が上の型）
    r = {"table": i, "one_beats_all": int(beats.max() == 4), "top_mean": names(mean),
         "top_formula": names(e), "top_iter": names(it[-1]), "top_sim": names(s),
         "hit_formula": hit(e, mean), "hit_iter": hit(it[-1], mean), "hit_sim": hit(s, mean),
         "hit_formula_first": int(top(e) == top(mean)), "hit_sim_first": int(top(s) == top(mean)),
         "hit_formula_no_tie_rule": int(np.argmax(e) == np.argmax(mean)),
         "hit_iter_last100": hit(it[-100:].mean(0), mean),
         "sim_vs_formula": hit(s, e), "sim_vs_iter": hit(s, it[-1]),
         "rank_of_top_mean_in_sim": list(order).index(tm) + 1,
         "share_of_top_mean_formula_pct": float(e[tm] * 100), "share_of_top_mean_sim_pct": float(s[tm] * 100),
         "share_top_sim_pct": float(s.max() * 100), "gap_top2_sim_pt": float((s[order[0]] - s[order[1]]) * 100),
         "mean_top_pct": float(mean[tm] * 100), "mean_of_top_sim_pct": float(mean[top(s)] * 100),
         "hit_most_beats_sim": int(table_pick(W) == top(s)),
         "mean_tie": int(len(tops(mean)) > 1), "formula_tie": int(len(tops(e)) > 1),
         "iter_last100_move_pt": float((it[-100:].max(0) - it[-100:].min(0)).max() * 100)}
    for k in extra_seeds:
        s2 = simulate(W, seed=(SEED * 1000 + i) * 10 + k)["X"][0, 100:].mean(0)
        r[f"hit_sim_seed{k}"] = hit(s2, mean)
    return r


def summary(rows):
    n = len(rows); f = lambda k, rr=rows: int(sum(r[k] for r in rr))
    nd = [r for r in rows if not r["one_beats_all"]]; dm = [r for r in rows if r["one_beats_all"]]
    miss = [r for r in rows if not r["hit_sim"]]
    return {"tables": n, "hit_formula": f("hit_formula"), "hit_iter": f("hit_iter"), "hit_sim": f("hit_sim"),
            "no_type_beats_all": len(nd), "nd_hit_formula": f("hit_formula", nd), "nd_hit_iter": f("hit_iter", nd), "nd_hit_sim": f("hit_sim", nd),
            "one_beats_all": len(dm), "dom_hit_formula": f("hit_formula", dm), "dom_hit_iter": f("hit_iter", dm), "dom_hit_sim": f("hit_sim", dm),
            "sim_top_differs_from_formula": n - f("sim_vs_formula"),
            "sim_top_differs_from_iter": n - f("sim_vs_iter"),
            "rank_of_top_mean_dist": {str(k): int(sum(r["rank_of_top_mean_in_sim"] == k for r in rows)) for k in range(1, 6)},
            "top_mean_formula_zero": int(sum(r["share_of_top_mean_formula_pct"] < 1e-7 for r in rows)),
            "nd_top_mean_formula_zero": int(sum(r["share_of_top_mean_formula_pct"] < 1e-7 for r in nd)),
            "nd_hit_most_beats_sim": f("hit_most_beats_sim", nd),
            "miss_mean_gap_pt": float(np.mean([r["mean_top_pct"] - r["mean_of_top_sim_pct"] for r in miss])),
            "hit_formula_first": f("hit_formula_first"), "hit_sim_first": f("hit_sim_first"),
            "hit_formula_no_tie_rule": f("hit_formula_no_tie_rule"), "hit_iter_last100_mean": f("hit_iter_last100"),
            "mean_ties": f("mean_tie"), "formula_ties": f("formula_tie"),
            "iter_not_settled_over_0p1pt": int(sum(r["iter_last100_move_pt"] > 0.1 for r in rows))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows = [table_row(i, W, range(1, 6)) for i, W in enumerate(random_tables(SEED, NT))]
    out["main"] = summary(rows)
    out["main"]["hit_sim_other_seeds"] = [int(sum(r[f"hit_sim_seed{k}"] for r in rows)) for k in range(1, 6)]
    out["main"]["tables_same_hit_all_seeds"] = int(sum(len({r["hit_sim"], *[r[f"hit_sim_seed{k}"] for k in range(1, 6)]}) == 1 for r in rows))

    # ---- 確かめ：200枚（前の100枚は主な100枚と同じ）・別の種の表・TABLE5 ----
    rows200 = rows + [table_row(i, W) for i, W in enumerate(random_tables(SEED, 200)) if i >= NT]
    out["tables200"] = summary(rows200)
    oth = []
    for k in range(1, 6):
        h = nd = hn = 0
        for W in random_tables(SEED * 100 + k, 100):
            a = hit(equilibrium(W), W.mean(1)); d = int((W > 0.5).sum(1).max() < 4)
            h += a; nd += d; hn += a * d
        oth.append({"table_seed": SEED * 100 + k, "tables": 100, "hit_formula": h, "no_type_beats_all": nd, "nd_hit_formula": hn})
    out["other_table_seeds_formula"] = oth
    e5 = equilibrium(TABLE5); s5 = simulate(TABLE5, reps=1000, seed=SEED)["X"][:, 100:].mean(1)
    i5 = iterate(TABLE5, days=2000)["X"][0, -1]
    out["table5"] = {"mean_pct": (TABLE5.mean(1) * 100).tolist(), "formula_pct": (e5 * 100).tolist(), "iter_pct": (i5 * 100).tolist(),
                     "sim_101_200_pct": (s5.mean(0) * 100).tolist(), "top_mean": TYPES5[top(TABLE5.mean(1))],
                     "top_formula": TYPES5[top(e5)], "top_iter": TYPES5[top(i5)], "top_sim_mean": TYPES5[top(s5.mean(0))],
                     "runs_top": {t: int((s5.argmax(1) == i).sum()) for i, t in enumerate(TYPES5)}}

    with open(RES / "a2764_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0]); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "tables100.csv", rows)
    wcsv(RES / "other_table_seeds.csv", oth)
    with open(DATA / "random_tables100.csv", "w", encoding="utf-8") as f:
        prs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        f.write("table," + ",".join(f"{TYPES5[i]}_beats_{TYPES5[j]}_pct" for i, j in prs) + "\n")
        for k, W in enumerate(random_tables(SEED, NT)):
            f.write(f"{k}," + ",".join(str(int(round(W[i, j] * 100))) for i, j in prs) + "\n")

    M = out["main"]
    # ---- 図1：合った回数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    g = [(f"100枚の全部", M["hit_formula"], M["hit_iter"], M["hit_sim"], 100),
         (f"全部に勝ち越す型が\nある表（{M['one_beats_all']}枚）", M["dom_hit_formula"], M["dom_hit_iter"], M["dom_hit_sim"], M["one_beats_all"]),
         (f"全部に勝ち越す型が\nない表（{M['no_type_beats_all']}枚）", M["nd_hit_formula"], M["nd_hit_iter"], M["nd_hit_sim"], M["no_type_beats_all"])]
    for j, (nm, c) in enumerate((("式の値の1位", LIGHT), ("くり返しの値の1位", GRAY), ("シミュレーションの1位", BLUE))):
        v = [100 * r[1 + j] / r[4] for r in g]; p = np.arange(3) + (j - 1) * 0.27
        ax.bar(p, v, 0.25, color=c, label=nm)
        for a, b, r in zip(p, v, g):
            ax.text(a, b + 1.5, f"{r[1 + j]}枚", ha="center", fontsize=9)
    ax.axhline(20, color=ORANGE, lw=0.9, ls="--"); ax.set_xlim(-0.5, 2.5); ax.text(2.53, 20, "でたらめに\n選ぶと20%", fontsize=8.5, color=ORANGE, va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([r[0] for r in g]); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("平均の1位と合った表の割合（%）"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
    ax.set_title("割合の1位と平均の1位が合うのは、100枚のうち6割ほど")
    save(fig, "a2764_hits.png", SRC + "。シミュレーションは1枚1回、101〜200日の平均")

    # ---- 図2：平均の1位の型は、使われる割合で何位か ----
    fig, ax = plt.subplots(figsize=(8, 4.1)); dd = [r for r in rows if r["one_beats_all"]]; nn = [r for r in rows if not r["one_beats_all"]]
    a = [sum(r["rank_of_top_mean_in_sim"] == k for r in dd) for k in range(1, 6)]
    b = [sum(r["rank_of_top_mean_in_sim"] == k for r in nn) for k in range(1, 6)]
    ax.bar(range(5), b, 0.6, color=BLUE, label="全部に勝ち越す型がない表"); ax.bar(range(5), a, 0.6, bottom=b, color=LIGHT, label="全部に勝ち越す型がある表")
    for k in range(5):
        ax.text(k, a[k] + b[k] + 1, f"{a[k] + b[k]}枚", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{k}位" for k in range(1, 6)]); ax.set_ylim(0, 72)
    ax.set_xlabel("平均の1位の型の、使われる割合の順位"); ax.set_ylabel("表の枚数（100枚のうち）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("平均の1位の型が、使われる割合では下の順位のこともある")
    save(fig, "a2764_rank_of_top_mean.png", SRC + "。シミュレーション（1枚1回、101〜200日の平均）")

    # ---- 図3：TABLE5 の平均と割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1)); mean5 = TABLE5.mean(1) * 100
    cs = [ORANGE if i == top(mean5) else LIGHT for i in range(5)]
    axes[0].bar(range(5), mean5, 0.6, color=cs); axes[0].set_ylim(0, 65); axes[0].set_title("勝つ割合の平均（1位は型E）", fontsize=12); axes[0].set_ylabel("相性表の勝つ割合の平均（%）")
    for i, v in enumerate(mean5): axes[0].text(i, v + 1, f"{v:.1f}", ha="center", fontsize=9)
    sm = s5.mean(0) * 100
    for j, (nm, v, c) in enumerate((("式の値", e5 * 100, LIGHT), ("くり返しの値", i5 * 100, GRAY), ("シミュレーション", sm, BLUE))):
        p = np.arange(5) + (j - 1) * 0.28; axes[1].bar(p, v, 0.26, color=c, label=nm)
        for x, y in zip(p, v): axes[1].text(x, y + 0.8, f"{round_half_up(round(y, 8), 1):.1f}", ha="center", fontsize=7)
    axes[1].set_ylim(0, 65); axes[1].set_title("使われる割合（1位は型D）", fontsize=12); axes[1].set_ylabel("使われる割合（%）"); axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    for ax in axes: ax.set_xticks(range(5)); ax.set_xticklabels([f"型{t}" for t in TYPES5])
    fig.tight_layout()
    save(fig, "a2764_table5.png", SRC + "。共通の場の5つの型の表。シミュレーションは1,000回、101〜200日の平均", y=-0.02)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
