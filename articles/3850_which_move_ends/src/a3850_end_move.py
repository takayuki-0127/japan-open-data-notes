"""3850 2人ともでたらめに置くと、5手目から9手目のどこで終わることがいちばん多く、2人とも勝てる手と止める手を
見落とさないと、その割合はどう変わるのか？（三つ並べの遊び）

終わる手ごとの割合を、全部の道の掛け算で出す。3×3と3×4の盤に乱数は使わない。
4×4の盤で見落とさない2人だけは200,000回遊んで数える（乱数の種は 3850 と 11〜15 の組）。
"""
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (Game, field_check, make_lines, rounded, round_half_up, share_band, FIELD_EXPECTED, RES, DATA, save,
                    GRAY, LIGHT, BROWN, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3850）"
GAMES = 200_000
HOWS = (("random", "2人ともでたらめ"), ("both", "2人とも見落とさない"), ("win", "2人とも勝てる手だけ見る"), ("block", "2人とも止める手だけ見る"))


def pct(x):
    return [round_half_up(100 * float(v)) for v in np.atleast_1d(x)]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def summary(d):
    """手数×結果の割合の表から、終わる手ごとの割合をまとめる"""
    n = np.arange(len(d)); every, won = d.sum(axis=1), d[:, :2].sum(axis=1)
    return {"moves": [int(t) for t in n[5:]], "all_pct": pct(every[5:]), "decided_pct_of_all": pct(won[5:]),
            "decided_pct_of_decided": pct(won[5:] / won.sum()), "draw_pct": pct(d[:, 2].sum())[0], "decided_total_pct": pct(won.sum())[0],
            "mean_moves": round_half_up((every * n).sum()), "mean_moves_decided": round_half_up((won * n).sum() / won.sum()),
            "most_move_all": int(every.argmax()), "most_move_decided": int(won.argmax())}


def random_end_big(h, w, k):
    """でたらめな2人の、終わる手ごとの割合（別の数え方）。t 手置いて、どちらも並んでいない盤の割合を全部数え、
    t−1 手から t 手への減りを「t 手目で終わる割合」とする。最後まで並ばない分は引き分け"""
    n = h * w; masks = [sum(1 << i for i in l) for l in make_lines(h, w, k)]
    x = np.arange(1 << n, dtype=np.int64)
    for m in masks:
        x = x[(x & m) != m]
    size = np.bitwise_count(x); keep = [1.0]
    for t in range(1, n + 1):
        A, B = x[size == (t + 1) // 2], x[size == t // 2]
        good = sum(int(((A[i:i + 500, None] & B) == 0).sum()) for i in range(0, len(A), 500))
        keep.append(good / (math.comb(n, (t + 1) // 2) * math.comb(n - (t + 1) // 2, t // 2)))
    s = np.array(keep); won = np.r_[0, s[:-1] - s[1:]]
    return won, s[-1]


def play_big_moves(h, w, k, how, games, rng, batch=20_000):
    """大きい盤で games 回遊び、終わる手ごとの回数を数える（手の選び方は共通の場と同じ）。
    返り値：勝ち負けがついた手ごとの回数、引き分けの回数"""
    lines, n = make_lines(h, w, k), h * w
    L = np.zeros((n, len(lines)), dtype=np.float32)
    for j, l in enumerate(lines):
        L[list(l), j] = 1
    won, draw = np.zeros(n + 1, dtype=np.int64), 0
    for a in range(0, games, batch):
        m = min(batch, games - a); own = np.zeros((2, m, n), dtype=np.float32); live = np.arange(m)
        for t in range(n):
            u = rng.random((m, n))[live]; me, other = own[t % 2][live], own[1 - t % 2][live]
            free = (me + other) == 0; pick = free
            if how == "both":
                mine = ((me @ L == k - 1).astype(np.float32) @ L.T > 0) & free
                stop = ((other @ L == k - 1).astype(np.float32) @ L.T > 0) & free
                pick = np.where(stop.any(axis=1)[:, None], stop, pick)
                pick = np.where(mine.any(axis=1)[:, None], mine, pick)
            own[t % 2][live, np.where(pick, u, -1).argmax(axis=1)] = 1
            made = (own[t % 2][live] @ L == k).any(axis=1)
            won[t + 1] += made.sum(); live = live[~made]
            if not len(live):
                break
        draw += len(live)
    return won, draw


def main():
    out = {}
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    g = Game(); flows = {}
    for h, nm in HOWS:
        flows[h] = g.flow(h, h)[1]; out[h] = summary(flows[h])
    wcsv(RES / "end_move_3x3.csv", ["players", "move", "all_pct", "decided_pct_of_all", "decided_pct_of_decided"],
         [[nm, t, out[h]["all_pct"][i], out[h]["decided_pct_of_all"][i], out[h]["decided_pct_of_decided"][i]]
          for h, nm in HOWS for i, t in enumerate(range(5, 10))])
    # 遊び方の数で割ると
    num = [int(round(v * m)) for v, m in zip(flows["random"].sum(axis=1), np.cumprod(np.r_[1, 9 - np.arange(9)]))]
    out["by_ways"] = {"ways": num[5:], "pct": pct(np.array(num[5:]) / sum(num))}
    # 別の数え方（並んでいない盤の割合の減り）
    won, dr = random_end_big(3, 3, 3)
    out["other_way_3x3"] = {"decided_pct_of_all": pct(won[5:]), "draw_pct": pct(dr)[0],
                            "same": bool(np.allclose(won, flows["random"][:, :2].sum(axis=1), atol=1e-12))}

    # 盤を広げる
    big = Game(3, 4, 3); b34 = {h: big.flow(h, h)[1] for h in ("random", "both")}
    out["board_3x4"] = {h: summary(d) for h, d in b34.items()}
    won, dr = random_end_big(4, 4, 3)
    d44 = np.zeros((17, 3)); d44[:, 0] = won; d44[16, 2] = dr
    out["board_4x4_random"] = summary(d44)
    runs = []
    for s in range(11, 16):
        w, dd = play_big_moves(4, 4, 3, "both", GAMES, np.random.default_rng([3850, s])); assert w.sum() + dd == GAMES
        e = np.zeros((17, 3)); e[:, 0] = w / GAMES; e[16, 2] = dd / GAMES; runs.append(e)
    out["board_4x4_both"] = summary(runs[0])
    m = out["board_4x4_both"]["most_move_all"]; p = runs[0].sum(axis=1)
    out["board_4x4_both"]["band_at_most_move_pct"] = pct(share_band(p[m], GAMES))
    out["board_4x4_both"]["remake_most_move"] = [int(e.sum(axis=1).argmax()) for e in runs[1:]]
    out["board_4x4_both"]["remake_at_most_move_pct"] = [pct(e.sum(axis=1)[m])[0] for e in runs[1:]]
    w, dd = play_big_moves(4, 4, 3, "random", GAMES, np.random.default_rng([3850, 21]))
    out["board_4x4_random"]["played_most_move_pct"] = pct(w[out["board_4x4_random"]["most_move_decided"]] / GAMES)[0]
    rows = []
    for nm, src, dd in (("3×4の盤・でたらめ", "数え上げ", b34["random"]), ("3×4の盤・見落とさない", "数え上げ", b34["both"]),
                        ("4×4の盤・でたらめ", "数え上げ", d44), ("4×4の盤・見落とさない", "200,000回遊んだ値", runs[0])):
        rows += [[nm, src, t, pct(dd[t].sum())[0], pct(dd[t, :2].sum())[0]] for t in range(5, len(dd))]
    wcsv(RES / "end_move_big.csv", ["board_and_players", "how_counted", "move", "all_pct", "decided_pct_of_all"], rows)

    # 200,000回遊んで照らす
    out["played"] = {}
    for h, nm in HOWS[:2]:
        r, n, _ = g.run(h, h, GAMES, np.random.default_rng([3850, 1]))
        out["played"][h] = {"all_pct": pct(np.bincount(n, minlength=10)[5:] / GAMES), "mean_moves": round_half_up(n.mean())}
    # でたらめどうしの5手目だけは、別の種30個（3850 と1001〜1030の組）でも遊ぶ
    five = [float((g.run("random", "random", GAMES, np.random.default_rng([3850, s]))[1] == 5).mean()) for s in (1, *range(1001, 1031))]
    band = [share_band(v, GAMES) for v in five]; truth = float(flows["random"][5].sum()); mean = float(np.mean(five[1:]))
    out["played"]["random_move5"] = {"pct": pct(five[0])[0], "band_pct": pct(band[0]), "again_seeds": 30, "again_games": 30 * GAMES, "again_pct": pct(mean)[0],
                                     "again_band_pct": pct(share_band(mean, 30 * GAMES)), "again_outside_count": int(sum(not lo <= truth <= hi for lo, hi in band[1:]))}
    out["played"]["max_gap_points"] = round_half_up(max(abs(a - b) for h, _ in HOWS[:2] for a, b in zip(out["played"][h]["all_pct"], out[h]["all_pct"])))
    (RES / "a3850_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(DATA / "main_two_pairs.csv", ["move", "random_all_pct", "random_draw_pct", "no_miss_all_pct", "no_miss_draw_pct"],
         [[t, *pct(flows["random"][t].sum()), *pct(flows["random"][t, 2]), *pct(flows["both"][t].sum()), *pct(flows["both"][t, 2])] for t in range(5, 10)])

    leg = [Patch(facecolor=LIGHT, edgecolor=INK, lw=.5, label="勝ち負けがついて終わる"), Patch(facecolor=GRAY, edgecolor=INK, lw=.5, label="引き分け（9手目だけ）")]

    def bars(ax, d, t0, top, dots=None, fs=9.5, nd=2):
        ts = range(t0, len(d))
        won, dr = 100 * d[t0:, :2].sum(axis=1), 100 * d[t0:, 2]
        ax.bar(ts, won, .7, color=LIGHT, edgecolor=INK, lw=.5); ax.bar(ts, dr, .7, bottom=won, color=GRAY, edgecolor=INK, lw=.5)
        for t, a, b in zip(ts, won, dr):
            if a + b > 0:
                ax.text(t, a + b + top * .02, f"{round_half_up(a + b, nd):.{nd}f}%", ha="center", fontsize=fs)
        if dots:
            ax.plot(ts, dots, "o", color=BROWN, ms=5)
        ax.set_xticks(list(ts)); ax.set_ylim(0, top); ax.set_xlabel("終わる手（手目）")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, (h, nm) in zip(axes, HOWS[:2]):
        bars(ax, flows[h], 5, 68, out["played"][h]["all_pct"]); ax.set_title(nm)
        v, w = 100 * flows[h][9, 2], 100 * flows[h][9, 0]; ax.text(9, w + v * .45, f"引き分け\n{round_half_up(v, 2):.2f}%", ha="center", va="center", fontsize=8)
    axes[0].set_ylabel("遊んだ回で割った割合（%）")
    axes[0].legend(handles=leg + [plt.Line2D([], [], color=BROWN, marker="o", ls="", label="200,000回遊んで数えた値")], frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("9手目には引き分けが入る。勝ち負けがつく分だけなら、7手目がいちばん多い", y=1.0)
    save(fig, "a3850_two_pairs.png", SRC + "。3×3の盤の数え上げ")

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.4), sharey=True)
    for ax, (h, nm) in zip(axes.ravel(), HOWS):
        bars(ax, flows[h], 5, 92); ax.set_title(f"{nm}（平均{round_half_up(out[h]['mean_moves'], 2):.2f}手）", fontsize=11.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("遊んだ回で割った割合（%）")
    axes[0, 0].legend(handles=leg, frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout(); save(fig, "a3850_four_pairs.png", SRC + "。3×3の盤の数え上げ", y=-.01)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey=True)
    for ax, d, nm in zip(axes.ravel(), (b34["random"], b34["both"], d44, runs[0]),
                         ("3×4の盤・2人ともでたらめ", "3×4の盤・2人とも見落とさない", "4×4の盤・2人ともでたらめ", "4×4の盤・2人とも見落とさない（遊んで数えた値）")):
        bars(ax, d, 5, 46, fs=7.8, nd=1); ax.set_title(nm, fontsize=11.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("遊んだ回で割った割合（%）")
    axes[0, 0].legend(handles=[leg[0], Patch(facecolor=GRAY, edgecolor=INK, lw=.5, label="引き分け（最後の手だけ）")], frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout(); save(fig, "a3850_bigger_boards.png", SRC + "。どの盤も3つ並べたら勝ち", y=-.01)


if __name__ == "__main__":
    main()
