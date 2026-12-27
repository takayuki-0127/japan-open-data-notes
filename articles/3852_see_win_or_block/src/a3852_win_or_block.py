"""3852 でたらめに置く先の人に対して、後の人が「勝てる手だけ見る」「止める手だけ見る」「両方見る」と、
後の人が負ける割合と勝つ割合は、それぞれ何%なのか？（三つ並べの遊び）

手の選び方を決めて、全部の道を割合の掛け算で数え上げる。主な値に乱数は使わない。
確かめにだけ200,000回ずつ遊ぶ（乱数の種は 3852 と 1 の組）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (Game, field_check, line_spots, rounded, round_half_up, share_band, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3852）。3×3の盤の数え上げ"
GAMES = 200_000
HOWS = (("random", "どちらも見ない"), ("win", "勝てる手だけ見る"), ("block", "止める手だけ見る"), ("both", "両方見る"),
        ("block_first", "両方見る（止める手が先）"), ("best", "最後まで読む"))
FIRSTS = (("random", "でたらめ"), ("win", "勝てる手だけ見る"), ("block", "止める手だけ見る"), ("both", "見落とさない"))


def pct(x):
    return [round_half_up(100 * float(v)) for v in np.atleast_1d(x)]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def spots(g, t):
    """t 手のあとの盤で、次に置く人の勝てる手と、止める手（勝てる手がある盤では、止める手を空にする）"""
    me = 1 if t % 2 == 0 else 2; f = g.free(t)
    win = line_spots(g.cells[t], me, g.lines, 3) & f; stop = line_spots(g.cells[t], 3 - me, g.lines, 3) & f
    return win, stop & ~win.any(axis=1)[:, None]


def missed(g, second, what):
    """後の人が、勝てる手（what=0）か止める手（what=1）を1回でも逃した回を、逃していない回と分けて数え上げる。
    返り値：その機会が1回でもあった割合、逃した割合、逃した回の結果3つの割合（どれも全部の回で割る）"""
    size = 3 ** g.n
    P = np.zeros((3, size)); P[0, 0] = 1        # 0＝機会なし、1＝機会はあったが逃していない、2＝逃した
    end = np.zeros((3, 3))
    for t in range(g.moves + 1):
        c = g.codes[t]
        for j in range(3):
            end[:, j] += P[:, c[g.end[c] == j + 1]].sum(axis=1)
        if t == g.moves:
            break
        m = g.going(t); W = g.choice("random" if t % 2 == 0 else second, t)[m]; to = g.after(t)[m]
        s = spots(g, t)[what][m] if t % 2 else np.zeros_like(W, dtype=bool)
        chance = s.any(axis=1)[:, None]
        for k in range(3):
            M = W * P[k, c[m]][:, None]
            for cond, k2 in ((~chance & np.ones_like(s), k), (chance & s, max(k, 1)), (chance & ~s, 2)):
                ok = cond & (M > 0); np.add.at(P[k2], to[ok], M[ok])
    return 1 - end[0].sum(), end[2].sum(), end[2]


def missed_by_play(g, second, what, path):
    """遊んだ回の置いたマスを1手ずつたどり、後の人が逃した回の割合を数える（別の数え方）"""
    lines = g.lines; D = np.zeros((len(path), 9), dtype=np.int8); hit = np.zeros(len(path), dtype=bool)
    for t in range(9):
        i = path[:, t]; live = i >= 0
        if t % 2:
            w = line_spots(D, 2, lines, 3); s = line_spots(D, 1, lines, 3)
            if what: w = s & ~w.any(axis=1)[:, None]
            hit |= live & w.any(axis=1) & ~w[np.arange(len(D)), np.maximum(i, 0)]
        D[np.nonzero(live)[0], i[live]] = 1 + t % 2
    return hit.mean()


def main():
    out = {}
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    g = Game(); head = ["first_player", "second_player", "second_loses_pct", "second_wins_pct", "draw_pct", "second_not_lose_pct", "win_plus_half_draw_pct"]
    rows, val = [], {}
    for a, an in FIRSTS:
        for b, bn in HOWS:
            c = g.chances(a, b)[0]; val[a, b] = c; rows.append([an, bn, *pct(c), *pct(1 - c[0]), *pct(c[1] + c[2] / 2)])
    wcsv(RES / "second_all_pairs.csv", head, rows)
    out["main"] = {b: dict(zip(head[1:], r[1:])) for (b, _), r in zip(HOWS, rows)}
    out["by_first"] = {a: {b: dict(zip(head[2:], rows[6 * i + j][2:])) for j, (b, _) in enumerate(HOWS)} for i, (a, _) in enumerate(FIRSTS)}
    out["block_minus_win_points"] = {a: {"second_wins": pct(val[a, "block"][1] - val[a, "win"][1])[0], "second_not_lose": pct(val[a, "win"][0] - val[a, "block"][0])[0]} for a, _ in FIRSTS}
    # 手を選ぶ側が先に始める
    r2 = []
    for b, bn in HOWS:
        c = g.chances(b, "random")[0]; r2.append([bn, *pct(c[1]), *pct(c[0]), *pct(c[2])])
    wcsv(RES / "chooser_starts.csv", ["first_player", "first_loses_pct", "first_wins_pct", "draw_pct"], r2)
    out["chooser_starts"] = {b: dict(zip(("loses_pct", "wins_pct", "draw_pct"), r[1:])) for (b, _), r in zip(HOWS, r2)}

    # 逃した回
    mrows, out["missed"] = [], {}
    for b, bn in HOWS[:5]:
        for w, wn in ((0, "勝てる手"), (1, "止める手")):
            ch, ms, e = missed(g, b, w); z = e / ms if ms > 1e-15 else np.zeros(3)
            mrows.append([bn, wn, *pct(ch), *pct(ms), *pct(ms / ch), *pct(z), *pct(e), *pct(val["random", b][0] - e[0])])
            out["missed"].setdefault(b, {})["win" if w == 0 else "stop"] = dict(zip(("chance_pct_of_all", "missed_pct_of_all", "missed_pct_of_chance",
                "after_miss_second_loses_pct", "after_miss_second_wins_pct", "after_miss_draw_pct",
                "missed_and_loses_pct_of_all", "missed_and_wins_pct_of_all", "missed_and_draw_pct_of_all", "loses_without_miss_pct_of_all"), mrows[-1][2:]))
    wcsv(RES / "missed.csv", ["second_player", "missed_what", "chance_pct_of_all_plays", "missed_pct_of_all_plays", "missed_pct_of_plays_with_chance",
                              "second_loses_pct_of_missed_plays", "second_wins_pct_of_missed_plays", "draw_pct_of_missed_plays",
                              "missed_and_loses_pct_of_all_plays", "missed_and_wins_pct_of_all_plays", "missed_and_draw_pct_of_all_plays",
                              "loses_without_this_miss_pct_of_all_plays"], mrows)

    out["played"] = {}
    for b, bn in HOWS[1:4]:
        r, _, path = g.run("random", b, GAMES, np.random.default_rng([3852, 1])); q = np.bincount(r, minlength=3) / GAMES
        out["played"][b] = {"pct": pct(q), "loses_band_pct": pct(share_band(q[0], GAMES)), "wins_band_pct": pct(share_band(q[1], GAMES)),
                            "missed_win_pct": pct(missed_by_play(g, b, 0, path))[0], "missed_stop_pct": pct(missed_by_play(g, b, 1, path))[0]}
    out["both_loses_again"] = []        # 両方見る人の負けを、別の種3つ（3852 と2〜4の組）でも遊ぶ
    for s in (2, 3, 4):
        q = float((g.run("random", "both", GAMES, np.random.default_rng([3852, s]))[0] == 0).mean())
        out["both_loses_again"].append({"seed": [3852, s], "pct": pct(q)[0], "band_pct": pct(share_band(q, GAMES))})
    (RES / "a3852_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(DATA / "main_second.csv", head[1:5], [r[1:5] for r in rows[:6]])

    f2 = lambda v: f"{round_half_up(v, 2):.2f}"
    order, col = (0, 1, 2), (BLUE, ORANGE, GRAY); nms = ("後の人が負ける", "後の人が勝つ", "引き分け")
    leg = [Patch(facecolor=c, label=s) for c, s in zip(col, nms)]

    def panel(ax, a, hows, top, fs=9):
        for k, (b, bn) in enumerate(hows):
            for j in order:
                v = 100 * val[a, b][j]; x = k + (j - 1) * .28
                ax.bar(x, v, .26, color=col[j]); ax.text(x, v + top * .013, f2(v), ha="center", fontsize=fs)
        ax.set_xticks(range(len(hows))); ax.set_xticklabels([n for _, n in hows], fontsize=10); ax.set_ylim(0, top)

    fig, ax = plt.subplots(figsize=(9.6, 4.9)); panel(ax, "random", HOWS[:4], 82)
    for k, (b, _) in enumerate(HOWS[1:4], 1):
        ax.plot([k + (j - 1) * .28 for j in order], out["played"][b]["pct"], "o", color=BROWN, ms=5)
    ax.set_ylabel("遊んだ回で割った割合（%）"); ax.set_xlabel("後の人の手の選び方（先の人はでたらめ）")
    ax.set_title("でたらめな相手には、勝つ割合なら「勝てる手だけ」、負けない割合なら「止める手だけ」が上")
    ax.legend(handles=leg + [plt.Line2D([], [], color=BROWN, marker="o", ls="", label="200,000回遊んで数えた値")], frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    save(fig, "a3852_lose_win.png", SRC)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), sharey=True)
    for ax, a, nm in zip(axes, ("random", "both"), ("先の人がでたらめ", "先の人も見落とさない")):
        panel(ax, a, HOWS[1:4], 104, 9.5); ax.set_title(nm); ax.set_xlabel("後の人の手の選び方")
    axes[0].set_ylabel("遊んだ回で割った割合（%）"); axes[0].legend(handles=leg, frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("先の人も見落とさないと、勝つ割合でも「止める手だけ」が上になる", y=1.01); fig.tight_layout()
    save(fig, "a3852_first_player_changes.png", SRC)

    fig, ax = plt.subplots(figsize=(8.8, 4.4)); bars = [("block", 0, "止める手だけ見る人が\n勝てる手を逃した回"), ("win", 1, "勝てる手だけ見る人が\n止める手を逃した回")]
    for k, (b, w, nm) in enumerate(bars):
        _, ms, e = missed(g, b, w); left = 0
        for j in (0, 2, 1):
            v = 100 * e[j]; ax.barh(1 - k, v, .5, left=left, color=col[j]); ax.text(left + v / 2, 1 - k, f2(v), ha="center", va="center", fontsize=10, color=INK if j == 2 else "white"); left += v
        ax.text(left + 1, 1 - k, f"合わせて{f2(100 * ms)}%", va="center", fontsize=10.5)
    ax.set_yticks([1, 0]); ax.set_yticklabels([b[2] for b in bars]); ax.set_xlim(0, 80); ax.set_xlabel("遊んだ全部の回で割った割合（%）")
    ax.set_title("1回でも逃した回は何%で、その回はどう終わったか", pad=30); ax.legend(handles=[leg[0], leg[2], leg[1]], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.45, 1.0), fontsize=9.5)
    save(fig, "a3852_missed.png", SRC + "。先の人はでたらめ")


if __name__ == "__main__":
    main()
