"""3865 15の穴に駒をでたらめに置いた盤のうち、1個だけにできるのは、駒が3個・6個・9個・12個のとき、何%ずつなのか？（跳び越して抜く駒）

駒の数ごとに、置き方の全部を同じ重みで数える。くり返しの乱数は、数え上げとの照らし合わせにだけ使う（種3865）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (triangle, STARTS, FIELD_EXPECTED, field_check, rounded, route_table, table, left_table, after, pegs, can_jump,
                    count_jumps, draw_board, save, RES, DATA, BLUE, GRAY, INK, LIGHT, ORANGE, GREEN, PURPLE)

SRC = "出典：作成者が置いた架空の盤（記事3865）。"
MAIN = (3, 6, 9, 12)
CHECK_PLAYS = 20_000


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow(["" if r[k] is None else f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def solvable_backward(bd):
    """別の数え方：1個だけの盤から、跳びを逆にたどって着ける盤を集める（逆の跳び＝着いた穴に駒があり、ほかの2つが空き）"""
    ok = np.zeros(1 << bd.n, bool); now = 1 << np.arange(bd.n, dtype=np.int64); ok[now] = True
    land = bd.look ^ bd.need
    while len(now):
        i, j = np.nonzero((now[:, None] & bd.look) == land)
        now = np.unique(now[i] ^ bd.look[j]); ok[now] = True
    return ok


def groups(bd, s):
    """となりどうしの駒をつないだとき、いくつの固まりに分かれるか"""
    near = {h: set() for h in range(bd.n)}
    for a, b in zip(bd.a, bd.b):
        near[int(a)].add(int(b)); near[int(b)].add(int(a))
    left, k = {h for h in range(bd.n) if s >> h & 1}, 0
    while left:
        k += 1; q = [left.pop()]
        while q:
            for x in near[q.pop()] & left:
                left.discard(x); q.append(x)
    return k


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = triangle(); every = np.arange(1 << bd.n, dtype=np.int64); k_all = pegs(every)
    so = route_table(bd)[:, 1] > 0; one = left_table(bd)[:, 1]; moves = count_jumps(bd, every)
    flat = route_table(triangle(ban=(0,)))[:, 1] > 0
    out["backward_check"] = {"solvable_boards": int(so.sum()), "backward": int(solvable_backward(bd).sum()),
                             "same_boards": bool((so == solvable_backward(bd)).all())}
    # でたらめに遊んで着いた盤（駒の数ごと。その手まで続いた遊びを分母にする）
    reach = {}
    for name, h in STARTS.items():
        for s, p in after(bd, bd.start(h)):
            reach[name, int(pegs(s[:1])[0])] = (float(p[so[s]].sum() / p.sum() * 100), float(p.sum() * 100))
    rng = np.random.default_rng([3865, 0]); rows = []
    for k in range(1, bd.n):
        g = every[k_all == k]; ok = so[g]; live = moves[g] > 0
        drawn = np.argsort(rng.random((CHECK_PLAYS, bd.n)), axis=1)[:, :k]; x = so[(1 << drawn).sum(1)]
        m = x.mean() * 100; e = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) * 100
        rows.append({"pegs": k, "boards": len(g), "solvable": int(ok.sum()), "solvable_pct": float(ok.mean() * 100),
                     "drawn_pct": float(m), "drawn_low95_pct": float(m - e), "drawn_high95_pct": float(m + e),
                     "no_jump": int((~live).sum()), "no_jump_pct": float((~live).mean() * 100),
                     "solvable_of_can_jump_pct": float(ok[live].mean() * 100) if live.any() else None,
                     "random_play_to_one_pct": float(one[g].mean() * 100), "random_play_to_one_solvable_only_pct": float(one[g][ok].mean() * 100),
                     "no_sideways_pct": float(flat[g].mean() * 100), "from_corner_pct": reach.get(("角", k), (None, None))[0],
                     "from_corner_games_going_pct": reach.get(("角", k), (None, None))[1],
                     "from_next_to_corner_pct": reach.get(("角のとなり", k), (None, None))[0], "from_mid_edge_pct": reach.get(("辺の真ん中", k), (None, None))[0],
                     "from_inside_pct": reach.get(("真ん中の内側", k), (None, None))[0]})
    out["by_pegs"] = rows
    out["main"] = {str(k): {"solvable": rows[k - 1]["solvable"], "boards": rows[k - 1]["boards"], "pct": rows[k - 1]["solvable_pct"]} for k in MAIN}
    out["lowest_pegs"] = min(rows, key=lambda r: r["solvable_pct"])["pegs"]
    # 固まった盤と離れた盤（分け方：となりどうしをつなぐと1つの固まりになるか）
    gr = []
    for k in MAIN:
        g = every[k_all == k]; c = np.array([groups(bd, int(s)) for s in g])
        for name, m in (("1つに固まる", c == 1), ("2つに分かれる", c == 2), ("3つ以上に分かれる", c >= 3)):
            gr.append({"pegs": k, "shape": name, "boards": int(m.sum()), "solvable": int(so[g][m].sum()), "solvable_pct": float(so[g][m].mean() * 100) if m.any() else None})
    out["groups"] = gr
    # ほかの大きさの盤
    sizes = []
    for side in (4, 5, 6):
        b = triangle(side); a = pegs(np.arange(1 << b.n)); q = table(b, (a == 1)[:, None], "routes")[:, 0] > 0
        for k in range(1, b.n):
            sizes.append({"side": side, "holes": b.n, "pegs": k, "pegs_share_pct": k / b.n * 100, "solvable_pct": float(q[a == k].mean() * 100)})
    out["sizes"] = sizes
    json.dump(out, open(RES / "a3865_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_pegs.csv", rows); wcsv(RES / "groups.csv", gr); wcsv(RES / "sizes.csv", sizes)
    wcsv(DATA / "boards_3_pegs.csv", [{"holes": "・".join(str(h) for h in range(15) if s >> h & 1), "can_jump": int(moves[s] > 0), "solvable": int(so[s]),
                                      "random_play_to_one_pct": float(one[s] * 100)} for s in every[k_all == 3].tolist()])

    # 図1：盤と、駒3個の置き方3つ
    g3 = every[k_all == 3]
    pick = [bd.full, int(g3[so[g3]][0]), int(g3[(moves[g3] > 0) & ~so[g3]][0]), int(g3[moves[g3] == 0][0])]
    n = [int(so[g3].sum()), int(((moves[g3] > 0) & ~so[g3]).sum()), int((moves[g3] == 0).sum())]
    out_t = ["穴の番号（15の穴）", f"1個にできる\n455通りのうち{n[0]}通り", f"跳べるが、1個にできない\n455通りのうち{n[1]}通り", f"1つも跳べない\n455通りのうち{n[2]}通り"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0))
    for ax, s, t in zip(axes, pick, out_t):
        draw_board(ax, bd, s, number=True); ax.set_title(t, fontsize=11)
    fig.suptitle("駒を3個置いた盤は、3つに分かれる", y=1.0); fig.subplots_adjust(top=0.72, bottom=0.02, left=0.02, right=0.98, wspace=0.08)
    save(fig, "a3865_three_pegs.png", SRC + "右の3つは、それぞれ番号の小さい盤の例。黒い丸＝駒、白い丸＝空いた穴")
    # 図2：駒の数ごと
    fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(1, 15); y = [r["solvable_pct"] for r in rows]
    ax.bar(x, y, color=LIGHT, width=0.68, label="でたらめに置いた盤（全部の置き方）")
    c = [(r["pegs"], r["from_corner_pct"]) for r in rows if r["from_corner_pct"] is not None]
    ax.plot(*zip(*c), color=BLUE, marker="o", ms=5, label="角を空けた盤から、でたらめに遊んで着いた盤")
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\n{b:.1f}%" if b < 100 else f"{a}\n100%" for a, b in zip(x, y)], fontsize=9.5); ax.set_xlabel("盤にある駒の数（個）。下の段は、置いた盤の割合"); ax.set_ylabel("1個だけにできる盤の割合（%）"); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
    ax.legend(loc="upper left", fontsize=9, frameon=False, bbox_to_anchor=(0.08, 1.0)); ax.set_title("置いた盤は3個がいちばん低い。遊んで着いた盤とは形が違う")
    save(fig, "a3865_by_pegs.png", SRC + "置いた盤は駒の数ごとに全部の置き方を数え上げた。遊んだ盤は、その駒の数まで続いた遊びが分母", y=-0.06)
    # 図3：盤の大きさ
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for side, col, ls, mk in ((4, GRAY, ":", "^"), (5, LIGHT, "-", "o"), (6, GRAY, "--", "s")):
        r = [z for z in sizes if z["side"] == side]
        ax.plot([z["pegs_share_pct"] for z in r], [z["solvable_pct"] for z in r], color=col, ls=ls, marker=mk, ms=5, lw=2.4 if side == 5 else 1.6,
                markeredgecolor=INK if side == 5 else col, markeredgewidth=0.6, label=f"1辺{side}（{r[0]['holes']}の穴）")
    ax.set_xlim(0, 100); ax.set_ylim(0, 105); ax.set_xlabel("駒の数が穴に占める割合（%）"); ax.set_ylabel("1個だけにできる盤の割合（%）")
    ax.legend(frameon=False, loc="lower right"); ax.set_title("3つの大きさとも、少ない側で一度下がってから上がる")
    save(fig, "a3865_sizes.png", SRC + "どの盤も、全部の置き方を数え上げた")
    print(json.dumps({k: v for k, v in out.items() if k not in ("field_check",)}, ensure_ascii=False)[:9000]); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
