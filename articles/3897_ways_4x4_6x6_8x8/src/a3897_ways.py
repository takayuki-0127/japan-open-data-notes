"""記事3897：正方形の枠を大きくすると、すき間なく敷く敷き方の数が何倍に増えるかを数える"""
import csv, json
from math import cos, pi, prod
from common import *

NO = 3897
SRC = "出典：作成者が置いた架空の枠と板（全部の敷き方の数え上げ）"


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def by_formula(h, w):
    """敷き方の数をかけ算でまとめて出す式（別の数え方として照らす。1に近い割合で返す）"""
    return prod(4 * cos(pi * a / (h + 1)) ** 2 + 4 * cos(pi * b / (w + 1)) ** 2 for a in range(1, (h + 1) // 2 + 1) for b in range(1, (w + 1) // 2 + 1))


def growth(sides, counts):
    """枠を1つ大きくするごとの、全体の倍率と、足した1マスあたりの倍率"""
    return [{"from": a, "to": b, "added_cells": b * b - a * a, "times": d / c if c else None, "times_per_added_cell": (d / c) ** (1 / (b * b - a * a)) if c else None}
            for a, b, c, d in zip(sides, sides[1:], counts, counts[1:])]


def kinds(k):
    """回す・裏返すと重なるものを同じと見た種類の数"""
    A = all_ways(k, k); codes = []
    turn = lambda K: np.array([TOP, BOTTOM, RIGHT, LEFT], np.uint8)[np.rot90(K, -1, (1, 2))]
    for Q in (A, np.array([RIGHT, LEFT, TOP, BOTTOM], np.uint8)[A[:, :, ::-1]]):
        for _ in range(4):
            codes.append([q.tobytes() for q in Q]); Q = turn(Q)
    whole = set(codes[0])
    return {"ways": len(A), "distinct": len(whole), "same_set_after_turns": all(set(c) == whole for c in codes), "kinds": len({min(c) for c in zip(*codes)})}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    sides = [2, 4, 6, 8, 10, 12]; c = [count(k, k) for k in sides]
    out["squares"] = [{"side": k, "cells": k * k, "ways": v, "per_cell": v ** (1 / k ** 2)} for k, v in zip(sides, c)]
    out["growth"] = growth(sides, c)
    out["other_count_same"] = all(count_long(k, k, 2) == v for k, v in zip(sides, c))
    out["formula_gap_max"] = max(abs(by_formula(k, k) / v - 1) for k, v in zip(sides, c)); out["formula_agrees"] = out["formula_gap_max"] < 1e-9
    row6 = [count(6, k) for k in range(1, 13)]; row4 = [count(4, k) for k in range(1, 13)]
    out["six_rows"] = {"ways": row6, "times": [b / a for a, b in zip(row6, row6[1:])]}
    out["odd"] = {"5x5": count(5, 5), "7x7": count(7, 7), "5x5_without_corner": count(5, 5, [(0, 0)]), "7x7_without_corner": count(7, 7, [(0, 0)])}
    out["kinds"] = {"4x4": kinds(4), "6x6": kinds(6)}; out["kinds"]["times"] = out["kinds"]["6x6"]["kinds"] / out["kinds"]["4x4"]["kinds"]
    longer = {}
    for L, s in ((3, [6, 9, 12]), (4, [4, 8, 12])):
        v = [count_long(k, k, L) for k in s]; longer[str(L)] = {"sides": s, "ways": v, "growth": growth(s, v)}
    out["longer_boards"] = longer
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    g = [None] + out["growth"]
    wcsv(RES / "squares.csv", ["1辺のマス", "マスの数", "敷き方の数", "前の枠からの倍率", "足したマス", "足した1マスあたりの倍率"],
         [[k, k * k, v] + (["", "", ""] if q is None else [q["times"], q["added_cells"], q["times_per_added_cell"]]) for k, v, q in zip(sides, c, g)])
    wcsv(DATA / "column_by_column.csv", ["列の数", "4行の枠の敷き方", "6行の枠の敷き方"], [[k + 1, a, b] for k, (a, b) in enumerate(zip(row4, row6))])
    wcsv(DATA / "longer_boards.csv", ["板の長さ", "1辺のマス", "敷き方の数"], [[L, k, v] for L, d in longer.items() for k, v in zip(d["sides"], d["ways"])] + [[2, k, v] for k, v in zip(sides, c)])

    # 図1：敷き方の例
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.4), width_ratios=[4, 6, 8])
    ex = [all_ways(4, 4)[17], all_ways(6, 6)[1000], pick_ways(8, 8, 1, np.random.default_rng([NO, 8, 8, 0]))[0]]
    for a, k, n, t in zip(ax, ex, (4, 6, 8), ("全部の並びの18通り目", "全部の並びの1,001通り目", "同じ割合で引いた1つ目")):
        draw_ways(a, k); a.set_title(f"{n}×{n}：{count(n, n):,}通り\n（絵は{t}）", fontsize=10)
    fig.tight_layout(); save(fig, f"a{NO}_examples.png", SRC + "。色つき＝横の板、白＝縦の板")

    # 図2：敷き方の数
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); ax.plot(sides, c, color=BLUE, marker="o", lw=2, label="1×2マスの板")
    for L, m, s in (("3", "s", "--"), ("4", "^", ":")):
        d = longer[L]; ax.plot(d["sides"], d["ways"], color=GRAY, marker=m, ls=s, lw=1.5, label=f"1×{L}マスの板（確かめ）")
    for k, v in zip(sides, c):
        ax.annotate(f"{v:,}", (k, v), xytext=(-8, 6), textcoords="offset points", ha="right" if k > 2 else "left", fontsize=9)
    ax.set_yscale("log"); ax.set(xlim=(1, 12.6), ylim=(1, 1e19), xlabel="正方形の枠の1辺（マス）", ylabel="敷き方の数（通り、1目盛りで10倍）")
    ax.set_yticks([10.0 ** i for i in range(0, 20)], ["1", "10", "100", "1,000", "1万", "", "", "", "1億", "", "", "", "1兆", "", "", "", "1京", "", "", ""]); ax.minorticks_off(); ax.set_xticks(sides)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5); ax.set_title("枠の1辺を2マスずつ伸ばしたときの敷き方の数")
    save(fig, f"a{NO}_ways_log.png", SRC)

    # 図3：全体の倍率と、足した1マスあたりの倍率
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3)); lab = [f"{q['from']}→{q['to']}\n（{q['added_cells']}マス足す）" for q in out["growth"]]
    a, b = [q["times"] for q in out["growth"]], [q["times_per_added_cell"] for q in out["growth"]]
    ax[0].bar(range(5), a, color=BLUE, width=.6); ax[0].set_yscale("log"); ax[0].set(ylim=(1, 1e6), ylabel="前の枠の何倍か（1目盛りで10倍）", title="枠ごとの倍率")
    ax[0].set_yticks([10.0 ** i for i in range(7)], ["1", "10", "100", "1,000", "1万", "10万", "100万"]); ax[0].minorticks_off()
    ax[1].bar(range(5), b, color=BLUE, width=.6); ax[1].set(ylim=(0, 1.6), ylabel="足した1マスあたりの倍率", title="足した1マスあたりにならすと")
    for i in range(5):
        ax[0].text(i, a[i] * 1.2, f"{round_half_up(a[i], 1):,}倍", ha="center", fontsize=9); ax[1].text(i, b[i] + .02, f"{round_half_up(b[i], 4):.4f}", ha="center", fontsize=9)
    for q in ax:
        q.set_xticks(range(5), lab, fontsize=8.5); q.set_xlabel("正方形の枠の1辺（マス）")
    fig.tight_layout(); save(fig, f"a{NO}_growth.png", SRC)
    out.pop("field_check"); print(json.dumps(out, ensure_ascii=False)); print("field", got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
