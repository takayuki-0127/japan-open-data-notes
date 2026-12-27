"""3851 でたらめどうしで、始めの1手を真ん中・角・辺に置くと、先の人の勝つ割合は何%ずつで、遊び方の数で割った割合と順は同じなのか？（三つ並べの遊び）

始めの1手を決めた盤から先を全部数え上げる。主な値に乱数は使わない。
確かめにだけ、置く所ごとに200,000回遊ぶ（乱数の種は 3851 と 1 の組）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (Game, field_check, put, rounded, round_half_up, share_band, FIELD_EXPECTED, RES, DATA, save,
                    CENTER, CORNER, SIDE, BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3851）。3×3の盤の数え上げ"
GAMES = 200_000
SPOT = (("真ん中", CENTER), ("角", CORNER), ("辺", SIDE))
SAME = {CENTER: (4,), CORNER: (0, 2, 6, 8), SIDE: (1, 3, 5, 7)}
JP = {"random": "でたらめ", "win": "勝てる手だけ見る", "block": "止める手だけ見る", "both": "見落とさない"}
PAIRS = (("random", "random"), ("random", "win"), ("random", "block"), ("random", "both"),
         ("both", "random"), ("win", "win"), ("block", "block"), ("both", "both"))


def pct(x):
    return [round_half_up(100 * float(v)) for v in np.atleast_1d(x)]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def order(v):
    """大きい順に並べた、置く所の名前"""
    return "＞".join(SPOT[i][0] for i in np.argsort(-np.asarray(v), kind="stable"))


def main():
    out = {}
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    g = Game(); C, W = g.chances(), g.ways()
    P = np.array([C[put(i)] for _, i in SPOT]); N = np.array([W[put(i)] for _, i in SPOT]); Q = N / N.sum(axis=1)[:, None]
    # 同じ種類のマスは同じ値
    out["same_kind_same_value"] = bool(all(np.allclose(C[put(j)], C[put(i)], atol=1e-12) and (W[put(j)] == W[put(i)]).all()
                                           for i, js in SAME.items() for j in js))
    out["main"] = {nm: {"by_plays_pct": pct(P[k]), "by_ways_pct": pct(Q[k]), "ways": [int(v) for v in N[k]], "ways_total": int(N[k].sum()),
                        "places": len(SAME[i]), "first_minus_second_points": pct(P[k, 0] - P[k, 1])[0],
                        "plays_minus_ways_points": pct(P[k, 0] - Q[k, 0])[0], "first_not_lose_pct": pct(P[k, 0] + P[k, 2])[0]}
                   for k, (nm, i) in enumerate(SPOT)}
    out["order"] = {"by_plays": order(P[:, 0]), "by_ways": order(Q[:, 0])}
    total = sum(len(SAME[i]) * N[k].sum() for k, (_, i) in enumerate(SPOT)); mean = sum(len(SAME[i]) * P[k, 0] for k, (_, i) in enumerate(SPOT)) / 9
    out["check_total"] = {"ways_all_places": int(total), "first_mean_of_9_places_pct": pct(mean)[0]}

    rows = []
    for a, b in PAIRS:
        c = g.chances(a, b); v = np.array([c[put(i)] for _, i in SPOT]); s = np.sort(v[:, 0])[::-1]
        rows.append([f"先＝{JP[a]}・後＝{JP[b]}", *pct(v[:, 0]), order(v[:, 0]), pct(s[0] - s[1])[0], *pct(v[:, 1]), *pct(v[:, 2])])
    m = Game(misere=True).chances(); v = np.array([m[put(i)] for _, i in SPOT]); s = np.sort(v[:, 0])[::-1]
    rows.append(["3つ並べたら負け（2人ともでたらめ）", *pct(v[:, 0]), order(v[:, 0]), pct(s[0] - s[1])[0], *pct(v[:, 1]), *pct(v[:, 2])])
    head = ["players_or_rule", "first_center_pct", "first_corner_pct", "first_side_pct", "order_by_first", "top_minus_next_points",
            "second_center_pct", "second_corner_pct", "second_side_pct", "draw_center_pct", "draw_corner_pct", "draw_side_pct"]
    wcsv(RES / "players.csv", head, rows); out["players"] = [dict(zip(head, r)) for r in rows]

    # 3×4の盤（12か所は4種類に分かれる）
    b = Game(3, 4, 3); c, w = b.chances(), b.ways()
    kinds = (("角", (0, 3, 8, 11)), ("長い辺", (1, 2, 9, 10)), ("短い辺", (4, 7)), ("内側", (5, 6)))
    brow = []
    for nm, js in kinds:
        assert all(np.allclose(c[put(j)], c[put(js[0])], atol=1e-12) for j in js)
        x = w[put(js[0])]; brow.append([nm, len(js), pct(c[put(js[0])][0])[0], pct(x[0] / x.sum())[0]])
    wcsv(RES / "board_3x4.csv", ["place", "cells", "first_by_plays_pct", "first_by_ways_pct"], brow)
    out["board_3x4"] = [dict(zip(("place", "cells", "by_plays_pct", "by_ways_pct"), r)) for r in brow]

    out["played"] = {}
    for k, (nm, i) in enumerate(SPOT):
        r, _, _ = g.run("random", "random", GAMES, np.random.default_rng([3851, 1]), put(i)); q = np.bincount(r, minlength=3) / GAMES
        out["played"][nm] = {"pct": pct(q), "first_band_pct": pct(share_band(q[0], GAMES))}
    (RES / "a3851_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(DATA / "first_place.csv", ["place", "result", "ways_from_one_cell", "by_plays_pct", "by_ways_pct"],
         [[nm, s, int(N[k, j]), pct(P[k, j])[0], pct(Q[k, j])[0]] for k, (nm, _) in enumerate(SPOT) for j, s in enumerate(("先の人の勝ち", "後の人の勝ち", "引き分け"))])

    f2 = lambda v: f"{round_half_up(v, 2):.2f}"
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for k in range(3):
        for z, v in enumerate((100 * Q[k, 0], 100 * P[k, 0])):
            x = k + (z - .5) * .4
            ax.bar(x, v, .34, facecolor=BLUE if z else "white", edgecolor=BLUE, lw=2); ax.text(x, v + 1.5, f"{round_half_up(v):.4f}%", ha="center", fontsize=9.5)
    ax.plot([k + .2 for k in range(3)], [out["played"][nm]["pct"][0] for nm, _ in SPOT], "o", color=BROWN, ms=6)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{nm}（{len(SAME[i])}か所）" for nm, i in SPOT]); ax.set_xlabel("始めの1手を置く所")
    ax.set_ylim(0, 92); ax.set_ylabel("先の人の勝つ割合（%）"); ax.set_title("でたらめどうしなら、どちらで割っても真ん中・角・辺の順")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, lw=1.5, label="その所から始まる遊び方の数で割る"), Patch(facecolor=BLUE, label="その所から始めてでたらめに置いた回で割る"),
                       plt.Line2D([], [], color=BROWN, marker="o", ls="", label="200,000回ずつ遊んで数えた値")], frameon=False, fontsize=9.5, loc="upper right")
    save(fig, "a3851_two_shares.png", SRC)

    fig, axes = plt.subplots(1, 5, figsize=(14, 4.2), sharey=True)
    for ax, i in zip(axes, (0, 7, 3, 6, 8)):
        v = rows[i][1:4]; top = int(np.argmax(v))
        ax.bar(range(3), v, .62, color=BLUE)
        for k in range(3):
            ax.text(k, v[k] + 1.5, f2(v[k]), ha="center", fontsize=10, fontweight="bold" if k == top else "normal")
        ax.set_xticks(range(3)); ax.set_xticklabels([nm for nm, _ in SPOT]); ax.set_ylim(0, 80)
        ax.set_title({0: "2人とも\nでたらめ", 7: "2人とも\n見落とさない", 3: "後の人だけ\n見落とさない", 6: "2人とも\n止める手だけ見る", 8: "3つ並べたら負け\n（2人ともでたらめ）"}[i] + f"\nいちばん多いのは{SPOT[top][0]}", fontsize=11)
    axes[0].set_ylabel("先の人の勝つ割合（%、遊んだ回で割る）")
    fig.tight_layout(); save(fig, "a3851_order_changes.png", SRC + "。横軸は始めの1手を置く所")

    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for k in range(3):
        left = 0
        for j, col in enumerate((BLUE, GRAY, ORANGE)):
            v = 100 * P[k, (0, 2, 1)[j]]; ax.barh(2 - k, v, .6, left=left, color=col)
            ax.text(left + v / 2, 2 - k, f2(v) + "%", ha="center", va="center", fontsize=10, color="white" if j != 1 else INK); left += v
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([nm for nm, _ in SPOT]); ax.set_xlim(0, 100); ax.set_xlabel("でたらめに置いた回で割った割合（%）")
    ax.set_title("始めの1手を置く所ごとの、結果の内わけ", pad=30)
    ax.legend(handles=[Patch(facecolor=c, label=s) for c, s in ((BLUE, "先の人の勝ち"), (GRAY, "引き分け"), (ORANGE, "後の人の勝ち"))], frameon=False, ncol=3,
              loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=9.5)
    save(fig, "a3851_results.png", SRC, y=-.04)


if __name__ == "__main__":
    main()
