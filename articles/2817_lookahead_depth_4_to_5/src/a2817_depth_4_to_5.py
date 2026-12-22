"""2817 1手で選べる手が20の盤で、読む深さを4から5に1つ増やすと、調べる局面の数は何倍になり、1手にかかる時間は何秒から何秒になるのか？（先読みの深さ）

全部読むときの調べる局面の数は式で決まる（20＋20²＋…）。1つの局面を調べる時間は10µs と置く。
式の値が、始まりの局面から数えた局面の数と合うことを確かめる。
新しく数えるのは、見込みのない枝を捨てて読んだときの深さ4→5の倍率（1行だけ添える）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (Boards, positions, prune_read, full_count, tree_count, field_check, FIELD_EXPECTED, FIELD_SEED,
                    B_COUNT, LEN, PLIES, US_PER_POS, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の盤のゲーム（記事2817）。1局面10µs は置いた値で、測った時間ではない"


def walk_count(left, d):
    """1手ずつ実際にたどって数える（式を使わない確かめ）"""
    if d == 0:
        return 0
    n = 0
    for j in range(len(left)):
        if left[j] > 0:
            left[j] -= 1
            n += 1 + walk_count(left, d - 1)
            left[j] += 1
    return n


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    got, _ = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    b, us = B_COUNT, US_PER_POS
    sec = lambda n, u=us: n * u / 1e6

    # ---- 式：深さごと ----
    by_d = []
    for d in range(1, 7):
        n = full_count(b, d)
        by_d.append({"depth": d, "last_move_positions": b ** d, "positions": n, "sec": sec(n),
                     "times_vs_prev": n / full_count(b, d - 1) if d > 1 else float("nan"),
                     "counted_from_start": tree_count([LEN] * b, d)})
    assert all(r["positions"] == r["counted_from_start"] for r in by_d)
    walked = {d: walk_count([LEN] * b, d) for d in range(1, 5)}
    assert all(walked[d] == full_count(b, d) for d in walked)
    n4, n5 = full_count(b, 4), full_count(b, 5)
    turns = PLIES // 2
    out["main"] = {"b": b, "positions_d4": n4, "positions_d5": n5, "times": n5 / n4, "times_last_move_only": b ** 5 / b ** 4,
                   "added_positions": n5 - n4, "last_move_share_pct_d5": 100 * b ** 5 / n5,
                   "sec_d4": sec(n4), "sec_d5": sec(n5), "added_sec": sec(n5 - n4),
                   "one_game_20_turns_upper_sec_d4": turns * sec(n4), "one_game_20_turns_upper_sec_d5": turns * sec(n5)}
    # 1局の20回の番（先に動く側）：終わりの近くは残りの手の数までしか読まない
    rem = [PLIES - t for t in range(0, PLIES, 2)]
    out["main"]["one_game_real_sec_d4"] = sum(sec(full_count(b, min(4, r))) for r in rem)
    out["main"]["one_game_real_sec_d5"] = sum(sec(full_count(b, min(5, r))) for r in rem)
    out["walked_one_by_one"] = {str(k): v for k, v in walked.items()}
    out["by_depth"] = [{k: (None if v != v else v) for k, v in r.items()} for r in by_d]

    # ---- 確かめ：手の数と1局面の時間を変える（式） ----
    rob = []
    for bb in (5, 10, 20, 30):
        for u in (5, 10, 20):
            a4, a5 = full_count(bb, 4), full_count(bb, 5)
            rob.append({"b": bb, "us_per_position": u, "positions_d4": a4, "positions_d5": a5, "times": a5 / a4,
                        "sec_d4": sec(a4, u), "sec_d5": sec(a5, u)})
    out["robust"] = rob

    # ---- 新しく数える分：見込みのない枝を捨てて読む ----
    pr = {}
    bd = Boards(FIELD_SEED, 100, b)
    bm = Boards(2818, 100, b)
    for name, bo, tk in (("start", bd, np.zeros((100, b), np.int64)), ("after20", bm, positions(bm, 20, 2))):
        c = {d: np.array([prune_read(bo, i, tk[i], d)[2] for i in range(100)]) for d in (4, 5)}
        r = c[5] / c[4]
        pr[name] = {"boards": 100, "mean_d4": float(c[4].mean()), "mean_d5": float(c[5].mean()),
                    "times_of_means": float(c[5].mean() / c[4].mean()), "times_each_min": float(r.min()), "times_each_max": float(r.max()),
                    "sec_d4": sec(float(c[4].mean())), "sec_d5": sec(float(c[5].mean()))}
        print(name, pr[name], flush=True)
    out["prune"] = pr

    with open(RES / "a2817_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "by_depth.csv", by_d)

    # ---- 図1：深さごとの1手の時間（対数） ----
    ds = [r["depth"] for r in by_d]; ss = [r["sec"] for r in by_d]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(ds, ss, color=GRAY, lw=1.5, zorder=1)
    ax.scatter(ds, ss, s=60, color=[ORANGE if d in (4, 5) else BLUE for d in ds], zorder=2)
    for d, s, r in zip(ds, ss, by_d):
        ax.text(d + 0.1, s, f"{s:,.4f}秒\n{r['positions']:,}局面", va="top", fontsize=8.5, color=INK)
    ax.set_yscale("log"); ax.set_xlim(0.7, 7.1); ax.set_ylim(5e-5, 3e3); ax.set_xticks(ds)
    ax.set_xlabel("読む深さ（手）"); ax.set_ylabel("1手にかかる時間（秒、1目盛りで10倍）")
    ax.set_title("深さを1つ増やすたびに、時間は約20〜21倍になる（選べる手20、式どおり）", fontsize=12)
    save(fig, "a2817_time_by_depth.png", SRC)

    # ---- 図2：深さ4と5を同じ目盛りで。5手目だけが増える ----
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh([1, 0], [sec(n4), sec(n4)], color=BLUE, height=0.5, label="4手目までの局面")
    ax.barh([0], [sec(b ** 5)], left=[sec(n4)], color=ORANGE, height=0.5, label="5手目の局面")
    ax.text(sec(n4) + 0.4, 1, f"{sec(n4):.4f}秒", va="center", fontsize=10)
    ax.text(sec(n5) + 0.4, 0, f"{sec(n5):.4f}秒", va="center", fontsize=10)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["深さ4", "深さ5"]); ax.set_xlim(0, 40); ax.set_xlabel("1手にかかる時間（秒）")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("増えた32秒は、全部5手目の局面の分（式どおり）", fontsize=12)
    save(fig, "a2817_d4_vs_d5.png", SRC, y=-0.12)

    # ---- 図3：手の数を変える ----
    bs = [5, 10, 20, 30]; tm = [full_count(x, 5) / full_count(x, 4) for x in bs]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(4), tm, color=[ORANGE if x == 20 else BLUE for x in bs], width=0.55)
    for i, v in enumerate(tm):
        ax.text(i, v + 0.5, f"{v:.4f}倍", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([str(x) for x in bs]); ax.set_ylim(0, 34)
    ax.set_xlabel("1手で選べる手の数"); ax.set_ylabel("深さ4→5で局面の数が何倍か")
    ax.set_title("倍率は、選べる手の数とほぼ同じ（式どおり）", fontsize=12)
    save(fig, "a2817_times_by_moves.png", SRC)


if __name__ == "__main__":
    main()
