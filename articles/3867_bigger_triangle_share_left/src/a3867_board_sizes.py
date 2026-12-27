"""3867 盤の1辺を4・5・6・7・8と大きくすると、でたらめに動かして残る駒は、穴の数の何%ずつになるのか？（跳び越して抜く駒）

1辺4・5・6は全部の局面の数え上げ。1辺7・8はくり返し20,000回（種3867、作り直しは種386701〜386705）。
始めに空ける穴は、全部の穴から同じ割合で選ぶ。手の多い手を選ぶ人は、1辺4・5が数え上げ、6・7・8が10,000回（種3867と、遊び直しの種386701）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (triangle, FIELD_EXPECTED, field_check, rounded, table, pegs, count_jumps, play, random_starts, mean_band, q_inv, draw_board,
                    save, RES, DATA, BLUE, GRAY, INK, LIGHT, BROWN)

SRC = "出典：作成者が置いた架空の盤（記事3867）。"
SIDES, PLAYS, MOST_PLAYS = (4, 5, 6, 7, 8), 20_000, 10_000
REDO = [386700 + i for i in range(1, 6)]
MOST_REDO = 386701


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow(["" if r.get(k) is None else f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def played(b, plays, seed, rule="even"):
    return pegs(play(b, random_starts(b, plays, [seed, b_side(b), 0]), [seed, b_side(b), 1], rule))


def b_side(b):
    return max(r for r, c in b.holes) + 1


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    main_rows, most_rows, corner_rows, start_rows, runs = [], [], [], [], []
    for side in SIDES:
        b = triangle(side); n = b.n; st = np.array([b.start(h) for h in range(n)]); mv = count_jumps(b, st)
        x = played(b, PLAYS, 3867); runs.append(np.bincount(x, minlength=36)); m = mean_band(x); redo = [float(played(b, PLAYS, s).mean() / n * 100) for s in REDO]
        row = {"side": side, "holes": n, "jump_ways": b.jumps, "how": "数え上げ" if side < 7 else "20,000回", "left": m[0], "share_of_holes_pct": m[0] / n * 100,
               "share_low95_pct": None, "share_high95_pct": None, "share_of_start_pegs_pct": None, "one_left_pct": None, "starts_without_move": int((mv == 0).sum()),
               "left_without_stuck_start": None, "share_without_stuck_start_pct": None, "played_left": m[0], "played_left_low95": m[1], "played_left_high95": m[2],
               "redo_share_min_pct": min(redo), "redo_share_max_pct": max(redo), **{f"redo_share_{s}_pct": r for s, r in zip(REDO, redo)}}
        if side < 7:
            p = pegs(np.arange(1 << n)); v = table(b, np.c_[p, p == 1])[st]
            row |= {"left": float(v[:, 0].mean()), "one_left_pct": float(v[:, 1].mean() * 100), "left_without_stuck_start": float(v[mv > 0, 0].mean())}
            row["share_of_holes_pct"] = row["left"] / n * 100; row["share_without_stuck_start_pct"] = row["left_without_stuck_start"] / n * 100
            start_rows += [{"side": side, "empty_hole": h, "first_moves": int(mv[h]), "left": float(v[h, 0]), "share_of_holes_pct": float(v[h, 0] / n * 100)} for h in range(n)]
            corner = (float(v[0, 0]), None, None)
        else:
            row |= {"share_low95_pct": m[1] / n * 100, "share_high95_pct": m[2] / n * 100}
            corner = mean_band(pegs(play(b, np.full(PLAYS, st[0]), [3867, side, 2])))
        row["share_of_start_pegs_pct"] = row["left"] / (n - 1) * 100
        main_rows.append(row)
        corner_rows.append({"side": side, "left": corner[0], "share_of_holes_pct": corner[0] / n * 100, "share_low95_pct": None if corner[1] is None else corner[1] / n * 100,
                            "share_high95_pct": None if corner[2] is None else corner[2] / n * 100})
        # 手の多い手を選ぶ人
        if side < 6:
            v = table(b, pegs(np.arange(1 << n))[:, None], "most")[st, 0]
            most = {"how": "数え上げ", "left": float(v.mean()), "share_of_holes_pct": float(v.mean() / n * 100), "share_low95_pct": None, "share_high95_pct": None,
                    "share_without_stuck_start_pct": float(v[mv > 0].mean() / n * 100),
                    "redo_share_of_holes_pct": None, "redo_share_low95_pct": None, "redo_share_high95_pct": None}
        else:
            y = mean_band(played(b, MOST_PLAYS, 3867, "most")); z = mean_band(played(b, MOST_PLAYS, MOST_REDO, "most"))
            most = {"how": "10,000回", "left": y[0], "share_of_holes_pct": y[0] / n * 100, "share_low95_pct": y[1] / n * 100, "share_high95_pct": y[2] / n * 100, "share_without_stuck_start_pct": y[0] / n * 100,
                    "redo_share_of_holes_pct": z[0] / n * 100, "redo_share_low95_pct": z[1] / n * 100, "redo_share_high95_pct": z[2] / n * 100}
        piece = float(played(b, PLAYS, 3867, "piece").mean() / n * 100) if side > 6 else float(table(b, pegs(np.arange(1 << n))[:, None], "piece")[st, 0].mean() / n * 100)
        most_rows.append({"side": side, **most, "piece_share_of_holes_pct": piece})
        print(side, round(time.time() - t0, 1), flush=True)
    d = {s: r["share_of_holes_pct"] for s, r in zip(SIDES, main_rows)}
    out["main"] = main_rows; out["steps_pt"] = {f"{a}から{a + 1}": d[a + 1] - d[a] for a in SIDES[:-1]}
    out["side7_redo_all_above_side6"] = bool(main_rows[3]["redo_share_min_pct"] > d[6])
    out["start_corner"] = corner_rows; out["other_rules"] = most_rows
    json.dump(out, open(RES / "a3867_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "sizes.csv", main_rows); wcsv(RES / "start_corner.csv", corner_rows); wcsv(RES / "other_rules.csv", most_rows); wcsv(RES / "by_start_hole.csv", start_rows)
    wcsv(DATA / "left_counts_20000_plays.csv", [{"left": k, **{f"side{s}": int(r[k]) for s, r in zip(SIDES, runs)}} for k in range(1, 30)])

    # 図1：盤の大きさ
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4)); fig.subplots_adjust(top=0.82, bottom=0.02, left=0.01, right=0.99, wspace=0.05)
    for ax, side in zip(axes, SIDES):
        b = triangle(side); h = 4 if side == 4 else 0
        draw_board(ax, b, b.start(h), number=True, size={4: 230, 5: 190, 6: 150, 7: 125, 8: 105}[side])
        ax.set_title(f"1辺{side}（{b.n}の穴）" + ("\n真ん中を空けると、1手も動けない" if side == 4 else "\n角を空けた盤"), fontsize=10.5)
    save(fig, "a3867_boards.png", SRC + "黒い丸＝駒、白い丸＝空いた穴。数字は穴の番号")
    # 図2：割合
    x = np.arange(5); y = [r["share_of_holes_pct"] for r in main_rows]; fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(x, y, color=LIGHT, width=0.58, label="残る駒÷穴の数（1辺4〜6は数え上げ、7・8は20,000回）")
    for i, r in enumerate(main_rows):
        redo = [r[f"redo_share_{s}_pct"] for s in REDO]; ax.scatter(i + np.linspace(-0.16, 0.16, 5), redo, color=GRAY, s=16, zorder=3, label="遊び直した5通り（各20,000回）" if i == 0 else None)
        ax.text(i, y[i] + 1.0, f"{y[i]:.2f}%", ha="center", fontsize=10)
    q = main_rows[0]["share_without_stuck_start_pct"]
    ax.plot([-0.29, 0.29], [q, q], color=INK, ls=":", lw=1.8, label=f"1辺4で、動けない始め方1通りを除いた値（{q:.2f}%）")
    ax.set_xticks(x); ax.set_xticklabels([f"1辺{s}\n（{r['holes']}の穴）" for s, r in zip(SIDES, main_rows)]); ax.set_ylim(0, 42); ax.set_ylabel("残る駒が穴の数に占める割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("大きい盤ほど割合は小さめ。ただし1辺6から7では下がらない")
    save(fig, "a3867_share.png", SRC + "でたらめに動かす。始めに空ける穴は、全部の穴から同じ割合")
    # 図3：手の選び方
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); w = 0.36; z = [r["share_of_holes_pct"] for r in most_rows]
    ax.bar(x - w / 2, y, w, color=LIGHT, label="でたらめ"); ax.bar(x + w / 2, z, w, color=BROWN, label="手の多い手を選ぶ人（同点は同じ割合）")
    ax.scatter(x[2:] + w / 2, [r["redo_share_of_holes_pct"] for r in most_rows[2:]], color=GRAY, s=18, zorder=3, label="手の多い手を選ぶ人の、遊び直した値（種386701）")
    for i in range(5):
        ax.text(i - w / 2, y[i] + 0.5, f"{y[i]:.1f}", ha="center", fontsize=9); ax.text(i + w / 2, z[i] + 0.5, f"{z[i]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"1辺{s}" for s in SIDES]); ax.set_ylim(0, 38); ax.set_ylabel("残る駒が穴の数に占める割合（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("手の選び方を変えても、1辺6から7では下がらない")
    save(fig, "a3867_rules.png", SRC + "手の多い手を選ぶ人は、1辺4・5が数え上げ、6・7・8が10,000回ずつ")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
