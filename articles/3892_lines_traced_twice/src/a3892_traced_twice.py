"""3892 ペンを離さずに全部の線を通るために、もう一度なぞる線は、線の何%ずつ要り、始めの点へ戻る決まりでは何%ずつになるのか？

つながった図を全部使い、もう一度なぞる線のいちばん少ない数を、図ごとに2通りの作りで出して照らす。乱数は使わない。
作り1：奇数の点を2つずつ組にする組み方を全部ためし、組の間の道のりの合計をいちばん小さくする。
作り2：図の線を1本ずつ見て、もう一度なぞるか、なぞらないかの組を全部まとめる（どの点の線の数の偶数・奇数が入れかわるかで持つ）。
"""
import csv
import json
from itertools import combinations
import matplotlib.pyplot as plt
import numpy as np
from common import *

SRC = "出典：作成者が置いた架空の一筆書きの図（記事3892、図を全部並べた数え上げ）"
r4 = lambda x: round_half_up(x, 4)
B34, B44 = grid_board(3, 4), grid_board(4, 4)
BOARDS = [(f"12点{k}線", B34, k) for k in range(12, 18)] + [("縦2横6の12点13線", grid_board(2, 6), 13), ("16点18線", B44, 18), ("16点20線", B44, 20)]
MAIN = ("12点14線", "12点16線", "16点20線")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def by_pairs(board, figs):
    """作り1。離さず描くだけ（1組だけ組にしないでよい）と、始めの点へ戻る（全部を組にする）"""
    count, n = len(figs), board.n
    way = np.full((count, n, n), 99, dtype=np.int16); way[:, range(n), range(n)] = 0
    for i, (x, y) in enumerate(board.lines):
        on = (figs >> i & 1) == 1; way[on, x, y] = 1; way[on, y, x] = 1
    for z in range(n):
        way = np.minimum(way, way[:, :, z:z + 1] + way[:, z:z + 1, :])
    odd = odd_points(board, figs); free, back = np.zeros(count, int), np.zeros(count, int)
    for a in range(count):
        q = np.nonzero(odd[a])[0]; m = len(q)
        if m == 0:
            continue
        d = way[a][np.ix_(q, q)].tolist(); memo = {0: (0, 0)}

        def go(left):
            if left in memo:
                return memo[left]
            i = (left & -left).bit_length() - 1; rest = left ^ (1 << i); best = [99, 99]
            for j in range(i + 1, m):
                if rest >> j & 1:
                    o, c = go(rest ^ (1 << j)); best[1] = min(best[1], c + d[i][j]); best[0] = min(best[0], o + d[i][j], c)
            memo[left] = tuple(best); return memo[left]
        free[a], back[a] = go((1 << m) - 1)
    return free, back


def by_lines(board, figs):
    """作り2。始めの点を選べるとき、始めの点へ戻るとき、始めの点を決めておいたとき（点ごとの平均と最大）"""
    n = board.n; mark = np.arange(1 << n); swap = [mark ^ (1 << int(a)) ^ (1 << int(b)) for a, b in board.lines]
    odd = (odd_points(board, figs) << np.arange(n)).sum(axis=1); ends = np.array([[1 << s ^ 1 << t for t in range(n)] for s in range(n)])
    out = np.zeros((len(figs), 2), int); fixed = np.zeros((len(figs), n), int)
    for a, f in enumerate(figs):
        need = np.full(1 << n, 99, dtype=np.uint8); need[0] = 0
        for i in range(board.size):
            if int(f) >> i & 1:
                need = np.minimum(need, need[swap[i]] + 1)
        fixed[a] = need[odd[a] ^ ends].min(axis=1)          # s から始め、t で終わる（t は選べる。t＝s なら戻る）
        out[a] = fixed[a].min(), need[odd[a]]
    return out[:, 0], out[:, 1], fixed


def best_lines(board, fig, back):
    """見本の図で、もう一度なぞる線の組を1つ見つける"""
    have = [i for i in range(board.size) if int(fig) >> i & 1]; odd = odd_points(board, [fig])[0]
    for k in range(len(have) + 1):
        for c in combinations(have, k):
            o = odd.copy()
            for i in c:
                o[board.lines[i]] ^= True
            if o.sum() <= (0 if back else 2):
                return c


def draw(ax, board, fig, twice, title):
    odd = odd_points(board, [fig])[0]
    for i, (a, b) in enumerate(board.lines):
        if int(fig) >> i & 1:
            p, q = np.array(board.xy[a], float), np.array(board.xy[b], float); ax.plot(*zip(p, q), color=INK, lw=2, zorder=1)
            if i in twice:
                s = .1 * np.array([-(q - p)[1], (q - p)[0]]); ax.plot(*zip(p + s, q + s), color=BROWN, lw=4, ls=(0, (1.2, .8)), zorder=1)
    for v, (x, y) in enumerate(board.xy):
        ax.scatter(x, y, s=230 if odd[v] else 45, color=INK, zorder=2)
    ax.set_title(title, fontsize=12); ax.set_xlim(-.4, 3.4); ax.set_ylim(-2.4, .4); ax.set_aspect("equal"); ax.axis("off")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "boards": {}}
    rows, spread = [], []
    for name, b, k in BOARDS:
        figs = all_figures(b, k); every = len(figs); weight = np.ones(every)
        if name == "16点18線":                              # 83,956枚。回す・裏返すと重なる図は同じ値なので、形ごとに1枚だけ数えて枚数を掛ける
            _, first, weight = np.unique(same_shape(4, 4, figs), return_index=True, return_counts=True); figs = figs[first]
        free, back, fixed = by_lines(b, figs); mean = lambda v: float(np.average(v, weights=weight))
        check = np.concatenate([np.array(by_pairs(b, figs[i:i + 2000])) for i in range(0, len(figs), 2000)], axis=1)
        one = {"board": name, "figures": every, "lines": k, "free_mean": r4(mean(free)), "free_pct": r4(100 * mean(free) / k), "free_min": int(free.min()), "free_max": int(free.max()),
               "back_mean": r4(mean(back)), "back_pct": r4(100 * mean(back) / k), "back_min": int(back.min()), "back_max": int(back.max()), "times": r4(mean(back) / mean(free)),
               "fixed_start_mean": r4(mean(fixed.mean(axis=1))), "fixed_start_pct": r4(100 * mean(fixed.mean(axis=1)) / k),
               "worst_start_pct": r4(100 * mean(fixed.max(axis=1)) / k), "starts_as_good_as_best_pct": r4(100 * mean((fixed == free[:, None]).mean(axis=1))),
               "two_ways_differ": int(((check[0] != free) | (check[1] != back)).sum())}
        rows.append(one); out["boards"][name] = one
        for v in range(int(back.max()) + 1):
            spread.append({"board": name, "traced_again": v, "free_share_pct": r4(100 * weight[free == v].sum() / every), "back_share_pct": r4(100 * weight[back == v].sum() / every)})
        if name == "12点14線":
            write_csv(DATA / "per_figure_12p14.csv", [{"figure": int(f), "free": int(x), "back": int(y), "fixed_start_mean": r4(z)} for f, x, y, z in zip(figs, free, back, fixed.mean(axis=1))])
            i = np.nonzero((free == 2) & (back == 4))[0][0]; example = figs[i]
            out["example"] = {"figure": int(example), "free_lines": [int(v) for v in best_lines(b, example, False)], "back_lines": [int(v) for v in best_lines(b, example, True)]}
        print(one, flush=True)
    out["main"] = {n: out["boards"][n] for n in MAIN}
    write_csv(RES / "boards.csv", rows); write_csv(RES / "spread.csv", spread)
    (RES / "a3892_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6)); e = out["example"]
    draw(ax[0], B34, example, (), "もとの図（12点14線）"); draw(ax[1], B34, example, e["free_lines"], f"離さず描くだけ：{len(e['free_lines'])}本")
    draw(ax[2], B34, example, e["back_lines"], f"始めの点へ戻る：{len(e['back_lines'])}本")
    ax[1].scatter([], [], s=130, color=INK, label="奇数の点"); ax[1].plot([], [], color=BROWN, lw=4, ls=(0, (1.2, .8)), label="もう一度なぞる線")
    ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.02), ncol=2, frameon=False, fontsize=10)
    save(fig, "a3892_example.png", SRC + "。2本と4本で済む図のうち、並べた順で始めの1枚（なぞり方は、いちばん少ない組の1つ）", y=-.06)

    def bars(names, title, file, size):
        R = [out["boards"][n] for n in names]; x = np.arange(len(R)); fig, ax = plt.subplots(figsize=size)
        for d, k, c, t in ((-.2, "free_pct", BLUE, "離さず描くだけ"), (.2, "back_pct", PURPLE, "始めの点へ戻る")):
            v = [r[k] for r in R]; ax.bar(x + d, v, .38, color=c, label=t)
            for i, h in enumerate(v):
                ax.text(i + d, h + .8, f"{round_half_up(h, 1)}", ha="center", fontsize=10)
        ax.set_xticks(x, [f"{r['board']}\n（{r['figures']:,}枚）" for r in R]); ax.set_ylabel("もう一度なぞる線（図の線の何%か）"); ax.set_ylim(0, max(r["back_pct"] for r in R) * 1.15)
        ax.set_title(title); ax.legend(frameon=False); save(fig, file, SRC)
    bars(MAIN, "3つの図では、始めの点へ戻る決まりで約1.8〜2.2倍になる", "a3892_main.png", (7.5, 4.6))
    bars([f"12点{k}線" for k in range(12, 18)], "12点の図：線が少ないほど、戻る決まりの割合が大きい（17線は逆に増える）", "a3892_by_lines.png", (9.5, 4.8))
    print(json.dumps(out["example"])); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
