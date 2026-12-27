"""3860 4手目・5手目・6手目のあとの途中の盤のうち、最善なら先の人の勝ちになる盤は何%ずつで、
その盤からでたらめに続けて先の人が勝つのは何%ずつなのか？（三つ並べの遊び）

途中の盤を全部数え、そこから先の全部の道の割合を足す。乱数は、確かめの20,000回だけに使う。
"""
import csv
import json
from common import *

NO = 3860
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
LATER = [("でたらめどうし", "random", "random"), ("先の人だけ見落とさない", "both", "random"), ("後の人だけ見落とさない", "random", "both"), ("見落とさない2人", "both", "both")]


def neat(v):
    """入れ子の値を小数4桁にそろえる（文字はそのまま）"""
    if isinstance(v, dict):
        return {k: neat(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [neat(x) for x in v]
    return v if v is None or isinstance(v, str) else rounded(v)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def slow(steps):
    """別の作り：1マスずつの組をたどり、手数ごとに（途中の盤、先の勝ちの盤、そこから先が勝つ割合の平均）を分数で出す"""
    from fractions import Fraction
    from functools import lru_cache
    L = make_lines(3, 3, 3)

    @lru_cache(None)
    def look(b, p):
        """最善の結果（1＝先の勝ち、0＝引き分け、-1＝後の勝ち）と、でたらめで先が勝つ割合"""
        best, s, n = [], Fraction(0), 0
        for i in range(9):
            if b[i]:
                continue
            c = b[:i] + (p,) + b[i + 1:]; n += 1
            if any(all(c[j] == p for j in l) for l in L):
                r = (1, Fraction(1)) if p == 1 else (-1, Fraction(0))
            else:
                r = (0, Fraction(0)) if 0 not in c else look(c, 3 - p)
            best.append(r[0]); s += r[1]
        return (max(best) if p == 1 else min(best)), s / n
    now, out = {(0,) * 9}, {}
    for t in range(8):
        p = 1 if t % 2 == 0 else 2
        if t in steps:
            v = [look(b, p) for b in now]; w = [x for r, x in v if r == 1]; out[t] = [len(v), len(w), float(100 * sum(w) / len(w))]
        now = {c for b in now for i in range(9) if b[i] == 0 for c in [b[:i] + (p,) + b[i + 1:]] if not any(all(c[j] == p for j in l) for l in L)}
    return out


def by_moves(g, steps, later=LATER):
    """手数ごとの盤の内わけと、最善なら先の人の勝ちの盤から先の人が勝つ割合"""
    V = g.best(); C = {n: g.chances(a, b) for n, a, b in later}; rows, lists = [], {}
    for t in steps:
        c = g.codes[t][g.going(t)]; v = V[c]; a, b = c[v == 1], c[v == -1]; e = V[g.codes[t]]; r = C["でたらめどうし"]
        row = {"moves": t, "going_boards": len(c), "first_boards": len(a), "draw_boards": int((v == 0).sum()), "second_boards": len(b),
               "first_boards_pct": 100 * float((v == 1).mean()), "draw_boards_pct": 100 * float((v == 0).mean()), "second_boards_pct": 100 * float((v == -1).mean()),
               "first_wins_pct": 100 * float(r[a, 0].mean()) if len(a) else None, "second_wins_instead_pct": 100 * float(r[a, 1].mean()) if len(a) else None, "draws_instead_pct": 100 * float(r[a, 2].mean()) if len(a) else None,
               "first_wins_min_pct": 100 * float(r[a, 0].min()) if len(a) else None, "first_wins_max_pct": 100 * float(r[a, 0].max()) if len(a) else None,
               "first_wins_in_all_boards_pct": 100 * float(r[c, 0].mean()), "second_wins_from_second_boards_pct": 100 * float(r[b, 1].mean()) if len(b) else None,
               "winner_side_wins_pct": 100 * float(np.r_[r[a, 0], r[b, 1]].mean()) if len(a) + len(b) else None,
               "all_boards_with_ended": len(e), "first_pct_with_ended": 100 * float((e == 1).mean()), "draw_pct_with_ended": 100 * float((e == 0).mean()), "second_pct_with_ended": 100 * float((e == -1).mean())}
        for n, _, _ in later[1:]:
            row[f"first_wins_pct_{n}"] = 100 * float(C[n][a, 0].mean()) if len(a) else None
        rows.append(row); lists[t] = (a, r[a, 0])
    return rows, lists


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    g = Game(); rows, lists = by_moves(g, range(9)); out["by_moves"] = rows = neat(rows)
    # 途中の盤は、同じ手数ならどれも同じ出やすさ
    P, _ = g.flow(); out["same_chance"] = {str(t): bool(np.ptp(P[g.codes[t][g.going(t)]]) < 1e-15) for t in range(9)}
    out["ended_boards"] = {str(t): {"first": int((g.end[g.codes[t]] == 1).sum()), "second": int((g.end[g.codes[t]] == 2).sum())} for t in (4, 5, 6)}
    # 散らばり
    out["spread"] = []
    for t in (4, 5, 6):
        x = 100 * lists[t][1]; q = np.sort(x)
        out["spread"].append(neat({"moves": t, "boards": len(x), "mean_pct": float(x.mean()), "middle_pct": float(q[(len(q) + 1) // 2 - 1]), "under_50_boards": int((x < 50 - 1e-9).sum()), "under_50_pct": 100 * float((x < 50 - 1e-9).mean()),
                                  "sure_boards": int((x > 100 - 1e-9).sum()), "sure_pct": 100 * float((x > 100 - 1e-9).mean())}))
    # ほかの決まり
    out["other_rules"] = []
    for name, h in (("3×4の盤", Game(3, 4, 3)), ("並べたら負け", Game(misere=True))):
        r, _ = by_moves(h, (4, 5, 6), LATER[:1]); out["other_rules"] += [{"rule": name, **{k: v for k, v in x.items() if k in ("moves", "going_boards", "first_boards", "first_boards_pct", "draw_boards_pct", "second_boards_pct", "first_wins_pct")}} for x in neat(r)]
    s = slow((4, 5, 6)); out["other_way"] = {str(t): neat(v) for t, v in s.items()}
    out["other_way_equal"] = all(neat(s[t]) == [rows[t]["going_boards"], rows[t]["first_boards"], rows[t]["first_wins_pct"]] for t in s)
    # 回して数える
    rng = np.random.default_rng([NO, 1]); out["played"] = []
    for t, s in ((4, 1), (5, 1), (6, 1), (5, 2), (5, 3), (5, 4)):        # 5手のあとは、別の種3つでも遊ぶ
        if s > 1:
            rng = np.random.default_rng([NO, s])
        a = lists[t][0]; k = rng.integers(len(a), size=20_000); win = 0
        for i, m in enumerate(np.bincount(k, minlength=len(a))):
            win += int((g.run("random", "random", int(m), rng, int(a[i]))[0] == 0).sum()) if m else 0
        p = win / 20_000; out["played"].append(neat({"moves": t, "seed": [NO, s], "games": 20_000, "first_wins_pct": 100 * p, "low_pct": 100 * share_band(p, 20_000)[0], "high_pct": 100 * share_band(p, 20_000)[1]}))
    # 4手のあとで、いちばん勝ちにくい盤
    a, x = lists[4]; low = a[x < x.min() + 1e-12]; code = int(low.min()); t = 4
    row = int(np.searchsorted(g.codes[4], code)); C = g.chances(); nxt = g.after(4)[row]; cells = g.cells[4][row]
    out["hard_board"] = neat({"boards_with_same_value": len(low), "cells": [int(v) for v in cells], "first_second_draw_pct": [100 * float(v) for v in C[code]], "safe_cells": [int(i) for i in np.nonzero(g.keep_best(4)[row])[0]],
                              "next": [{"cell": int(i), "best_result": int(g.best()[nxt[i]]), "first_wins_pct": 100 * float(C[nxt[i], 0])} for i in range(9) if cells[i] == 0]})
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=0).replace("\n", ""))
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_moves.csv", rows); write_csv(RES / "other_rules.csv", out["other_rules"])
    hist = []
    for t in (4, 5, 6):
        v, n = np.unique(np.array([round_half_up(100 * z) for z in lists[t][1]]), return_counts=True); hist += [{"moves": t, "first_wins_pct": float(u), "boards": int(m)} for u, m in zip(v, n)]
    write_csv(DATA / "first_wins_by_board.csv", hist)

    # ---- 図1：盤の内わけと、その盤から勝つ割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6)); ax = axes[0]; three = [rows[t] for t in (4, 5, 6)]; lab = ["4手のあと\n（次は先の人）", "5手のあと\n（次は後の人）", "6手のあと\n（次は先の人）"]; bot = np.zeros(3)
    for key, col, nm in (("first_boards_pct", BLUE, "先の人の勝ち"), ("draw_boards_pct", GRAY, "引き分け"), ("second_boards_pct", ORANGE, "後の人の勝ち")):
        v = np.array([r[key] for r in three]); ax.bar(range(3), v, .6, bottom=bot, color=col, label=nm)
        for i in range(3):
            ax.text(i, bot[i] + v[i] / 2, f"{round_half_up(v[i], 1)}", ha="center", va="center", color=INK if col == GRAY else "white", fontsize=10)
        bot += v
    ax.set_ylabel("途中の盤の割合（%、途中の盤で割る）"); ax.set_title("最善なら、どちらの勝ちになる盤か"); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.16), fontsize=9.5)
    ax = axes[1]; v = [r["first_wins_pct"] for r in three]; ax.bar(range(3), v, .6, color=BLUE, label="そこから先の人が勝つ割合"); ax.plot(range(3), [p["first_wins_pct"] for p in out["played"][:3]], "o", color=BROWN, ms=7, label="回して数えた値（20,000回ずつ）")
    ax.vlines(range(3), [r["first_wins_min_pct"] for r in three], [r["first_wins_max_pct"] for r in three], color=INK, lw=1.5, label="盤ごとのいちばん低い値〜高い値")
    for i in range(3):
        ax.text(i - .27, v[i] / 2, f"{round_half_up(v[i], 1)}", ha="left", va="center", color="white", fontsize=11)
    ax.set_ylabel("割合（%、でたらめに続けた回で割る）"); ax.set_title("左の青い盤から、でたらめに続けると"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), fontsize=9.5)
    for ax in axes:
        ax.set_ylim(0, 102); ax.set_xticks(range(3)); ax.set_xticklabels(lab)
    fig.tight_layout(w_pad=3); save(fig, f"a{NO}_boards_and_wins.png", SRC, y=-.09)
    # ---- 図2：盤ごとの散らばり ----
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.4), sharex=True)
    for ax, t in zip(axes, (4, 5, 6)):
        x = 100 * lists[t][1]; n, e = np.histogram(x + 1e-9, bins=np.r_[np.arange(30, 100, 5), 100.001]); ax.bar(e[:-1] + .2, 100 * n / len(x), 4.6, align="edge", color=BLUE)
        ax.axvline(x.mean(), color=INK, ls="--", lw=1.3); ax.text(.01, .95, f"{t}手のあと（{len(x):,}盤）、平均{round_half_up(x.mean(), 1)}%", transform=ax.transAxes, va="top", fontsize=10.5); ax.set_ylim(0, 52)
    axes[1].set_ylabel("盤の割合（%、最善なら先の人の勝ちになる盤で割る）", fontsize=10); axes[2].set_xlabel("その盤からでたらめに続けて、先の人が勝つ割合（%、5ポイントずつ。右端は100%を含む）"); axes[2].set_xlim(30, 100.5)
    fig.suptitle("最善なら先の人の勝ちの盤でも、でたらめなら勝つ割合は盤で大きく違う（点線は平均）", y=.95); save(fig, f"a{NO}_spread.png", SRC, y=.02)
    # ---- 図3：勝ちにくい盤 ----
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for i in range(4):
        ax.plot([i, i], [0, 3], color=INK, lw=1.5); ax.plot([0, 3], [i, i], color=INK, lw=1.5)
    for i in range(9):
        X, Y = i % 3 + .5, 2.5 - i // 3
        if cells[i]:
            ax.plot(X, Y, "o" if cells[i] == 1 else "s", ms=48, color=BLUE if cells[i] == 1 else ORANGE)
        else:
            q = next(z for z in out["hard_board"]["next"] if z["cell"] == i); word = {1: "先の勝ち", 0: "引き分け", -1: "後の勝ち"}[q["best_result"]]
            ax.text(X, Y, f"最善なら\n{word}\n\nでたらめなら\n先が勝つ {round_half_up(q['first_wins_pct'], 1)}%", ha="center", va="center", fontsize=9)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("4手のあとの盤の例：次に先の人が置くマスごとに", fontsize=12.5)
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=9), plt.Line2D([], [], marker="s", ls="", color=ORANGE, ms=9)]; ax.legend(h, ["先の人の印", "後の人の印"], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .04))
    save(fig, f"a{NO}_hard_board.png", SRC + "。最善なら先の人の勝ちだが、\nでたらめに続けると先の人が勝つのは36.7%の盤（同じ値の盤のうち、いちばん若い番号）", y=.0)


if __name__ == "__main__":
    main()
