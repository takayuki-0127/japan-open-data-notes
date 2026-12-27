"""3849 先の人が勝つ割合は、全部の遊び方255,168通りで割るのと、2人ともでたらめに置いた回で割るのとで、何ポイント違うのか？（三つ並べの遊び）

全部の遊び方を数え上げ、遊び方の数で割った割合と、2人ともでたらめに置いた回で割った割合を並べる。
主な値に乱数は使わない。確かめにだけ200,000回遊ぶ（乱数の種は 3849 と 1 の組）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (Game, field_check, rounded, round_half_up, share_band, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3849）。3×3の盤の数え上げ"
NAMES = ("先の人の勝ち", "後の人の勝ち", "引き分け")
GAMES = 200_000


def pct(x):
    return [round_half_up(100 * float(v)) for v in np.atleast_1d(x)]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def ways_by_move(g):
    """手数ごと・結果ごとの、置く順の数（盤に着く順の数を1手目から足していく）"""
    N = np.zeros(3 ** g.n, dtype=np.int64); N[0] = 1
    out = np.zeros((g.moves + 1, 3), dtype=np.int64)
    for t in range(g.moves + 1):
        c = g.codes[t]
        for j in range(3):
            out[t, j] = N[c[g.end[c] == j + 1]].sum()
        if t < g.moves:
            m = g.going(t); ok = g.free(t)[m]
            np.add.at(N, g.after(t)[m][ok], np.repeat(N[c[m]], ok.sum(axis=1)))
    return out


def two(g):
    """遊び方で割った割合と、でたらめに置いた回で割った割合（丸める前、1が全部）"""
    w = g.ways()[0]
    return w / w.sum(), g.chances()[0], w


def main():
    out = {}
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    g = Game()
    a, b, w = two(g)
    ends = np.array([(g.end[np.concatenate(g.codes)] == j).sum() for j in (1, 2, 3)])
    out["main"] = {"by_ways_pct": pct(a), "by_plays_pct": pct(b), "plays_minus_ways_points": pct(b - a),
                   "ways": [int(v) for v in w], "by_end_boards_pct": pct(ends / ends.sum()), "end_boards": [int(v) for v in ends]}

    # 手数ごと
    n = ways_by_move(g); _, d = g.flow(); den = np.cumprod(np.r_[1, 9 - np.arange(9)])
    assert (n.sum(axis=0) == w).all()
    formula = (n / den[:, None]).sum(axis=0)
    out["formula"] = {"by_plays_pct": pct(formula), "matches_multiplying": bool(np.abs(formula - b).max() < 1e-12),
                      "weight_5_over_9": int(den[9] // den[5])}
    rows = []
    for t in range(5, 10):
        rows.append([t, *[int(v) for v in n[t]], int(n[t].sum()), int(den[t]), *pct(n[t].sum() / w.sum()), *pct(d[t].sum()),
                     *pct(n[t, 0] / n[t].sum())])
    head = ["moves", "ways_first", "ways_second", "ways_draw", "ways_all", "one_way_is_1_over", "share_by_ways_pct",
            "share_by_plays_pct", "first_wins_within_this_length_pct"]
    wcsv(RES / "by_length.csv", head, rows)
    out["by_length"] = [dict(zip(head, r)) for r in rows]
    out["mean_moves"] = {"by_ways": round_half_up((n.sum(axis=1) * np.arange(10)).sum() / w.sum()),
                         "by_plays": round_half_up((d.sum(axis=1) * np.arange(10)).sum())}

    # 決まりを変える
    var = [("主な決まり（3×3で3つ）", g), ("3×4の盤で3つ", Game(3, 4, 3)), ("3つ並べたら負け", Game(misere=True)),
           ("真ん中をふさぐ", Game(blocked=(4,))), ("角を1つふさぐ", Game(blocked=(0,))), ("辺を1つふさぐ", Game(blocked=(1,)))]
    vrows = []
    for nm, h in var:
        x, y, ww = two(h)
        vrows.append([nm, int(ww.sum()), *pct(x), *pct(y), *pct(y[0] - x[0])])
    vhead = ["rule", "ways_total", "first_by_ways_pct", "second_by_ways_pct", "draw_by_ways_pct", "first_by_plays_pct",
             "second_by_plays_pct", "draw_by_plays_pct", "first_plays_minus_ways_points"]
    wcsv(RES / "rules.csv", vhead, vrows)
    out["rules"] = [dict(zip(vhead, r)) for r in vrows]

    # 200,000回遊んで照らす
    res, length, _ = g.run("random", "random", GAMES, np.random.default_rng([3849, 1]))
    cnt = np.bincount(res, minlength=3)
    out["played"] = {"games": GAMES, "counts": [int(v) for v in cnt], "pct": pct(cnt / GAMES),
                     "band_low_pct": pct([share_band(v / GAMES, GAMES)[0] for v in cnt]),
                     "band_high_pct": pct([share_band(v / GAMES, GAMES)[1] for v in cnt]),
                     "mean_moves": round_half_up(length.mean())}
    (RES / "a3849_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(DATA / "two_shares.csv", ["result", "ways", "by_ways_pct", "by_plays_pct", "by_end_boards_pct"],
         [[NAMES[j], int(w[j]), pct(a)[j], pct(b)[j], pct(ends / ends.sum())[j]] for j in range(3)])

    col = (BLUE, ORANGE, GRAY)
    # 図1
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for j in range(3):
        for k, v in enumerate((100 * a[j], 100 * b[j])):
            x = j + (k - .5) * .38
            ax.bar(x, v, .34, facecolor=col[j] if k else "white", edgecolor=col[j], linewidth=2)
            ax.text(x, v + 1.8, f"{round_half_up(v):.4f}%", ha="center", fontsize=9.5)
    ax.plot([j + .19 for j in range(3)], out["played"]["pct"], "o", color=BROWN, ms=6)
    ax.set_xticks(range(3)); ax.set_xticklabels(NAMES); ax.set_ylim(0, 72); ax.set_ylabel("割合（%）")
    ax.set_title("同じ遊びでも、割り方で先の人の勝つ割合が変わる")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, lw=1.5, label="遊び方の数（255,168通り）で割る"),
                       Patch(facecolor=INK, edgecolor=INK, label="でたらめに置いた回で割る"),
                       plt.Line2D([], [], color=BROWN, marker="o", ls="", label="200,000回遊んで数えた値")], frameon=False, fontsize=9.5)
    save(fig, "a3849_two_shares.png", SRC)

    # 図2
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for i, t in enumerate(range(5, 10)):
        for k, v in enumerate((n[t] / w.sum(), d[t])):
            x, base = i + (k - .5) * .4, 0
            for j in range(3):
                h = 100 * v[j]
                if h > 0:
                    ax.bar(x, h, .34, bottom=base, facecolor=col[j] if k else "white", edgecolor=col[j], linewidth=1.8)
                base += h
            ax.text(x, base + .9, f"{round_half_up(base, 2):.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{t}手\n{den[t]:,}\n分の1" for t in range(5, 10)], fontsize=9)
    ax.set_xlabel("終わるまでの手数（下の数は、でたらめに置いた回での1通りの重み）"); ax.set_ylabel("割合（%）"); ax.set_ylim(0, 58)
    ax.set_title("短く終わる遊び方は、数は少なくても回では多い")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, lw=1.5, label="遊び方の数で割る（左・白抜き）"),
                       Patch(facecolor=INK, label="でたらめに置いた回で割る（右・塗り）")]
              + [Patch(facecolor=c, label=s) for c, s in zip(col, NAMES)], frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3849_by_length.png", SRC, y=-.08)

    # 図3
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for i, r in enumerate(vrows):
        for k, v in enumerate((r[2], r[5])):
            x = i + (k - .5) * .4
            ax.bar(x, v, .34, facecolor=BLUE if k else "white", edgecolor=BLUE, linewidth=1.8)
            ax.text(x, v + 1, f"{round_half_up(v, 2):.2f}", ha="center", fontsize=8.8)
        ax.text(i, 68, f"差 {round_half_up(r[8], 2):+.2f}".replace("-", "−"), ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(vrows))); ax.set_xticklabels([r[0].replace("（", "\n（").replace("盤で", "盤で\n") for r in vrows], fontsize=9)
    ax.set_ylim(0, 86); ax.set_ylabel("先の人の勝つ割合（%）")
    ax.set_title("「並べたら負け」にすると、差の向きが逆になる")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, lw=1.5, label="遊び方の数で割る"),
                       Patch(facecolor=BLUE, label="でたらめに置いた回で割る")], frameon=False, ncol=2, loc="upper center", fontsize=9.5)
    save(fig, "a3849_rules.png", SRC.replace("3×3の盤", "3×3と3×4の盤") + "。差は「回−遊び方」のポイント")


if __name__ == "__main__":
    main()
