"""3596 丸印の札が2,000枚、四角印の札が2,500枚のとき、5枚ずつ見て最大の番号の大きいほうを「多い」とすると、正しく当たる回は何%で、9割当てるには何枚ずつ見るのか？（通し番号）

2つの種類の札は、それぞれ1番から番号を振る。何枚かずつ見て、最大の番号が大きいほうを「多い」とする。
見る枚数をそろえない場、最大から直した見込みや平均で比べる場、札の枚数の差を替えた場も数える。当たる割合は計算でも出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import (pick_cards, from_max, mean_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED, RUNS, RES, DATA,
                    BLUE, ORANGE, BROWN, GRAY, INK)

NO = 3596
CIRCLE, SQUARE = 2000, 2500     # 丸印・四角印の札の枚数
MOST = 40                       # 1回に用意する札（それぞれ）
SRC = "出典：作成者が置いた架空のデータ（記事3596。乱数の種 3596）"


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (bool, np.bool_)):
        return bool(z)
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def pct(v):
    """割合・外れを%にして、平均・幅の下・幅の上"""
    return [100 * t for t in mean_band(v)]


def flat(name, b):
    """3つ並んだ値を、csv の3つの列にする"""
    return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def wide(v):
    """作り直し5通りの値の、いちばん小さいものと大きいもの"""
    return [min(v), max(v)]


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def draw(k=0, a=CIRCLE, b=SQUARE):
    """丸印・四角印の見えた番号［回×40枚］。2つは別々の乱数"""
    return tuple(pick_cards(np.random.default_rng([NO, c + k]).random((RUNS, MOST)), t) for c, t in ((0, a), (1000, b)))


def largest(x):
    return x.max(1).astype(float)


def average(x):
    return x.mean(1)


def says_square(x, y, n, m, how=largest):
    """丸印を n 枚、四角印を m 枚見て、四角印のほうが大きく出た回（同じ値の回は入れない）"""
    return how(y[:, :m]) > how(x[:, :n]) + 1e-9


def exact(a, n, b, m, fixed=False):
    """計算：a 枚から n 枚、b 枚から m 枚見て、b のほうの最大が大きい割合（全部の番号を足す。同じ番号は入れない）。fixed なら、最大から直した見込みどうしで比べる"""
    def up_to(total, k):
        v = np.arange(0, total + 1, dtype=float); c = np.ones(total + 1)
        for i in range(k):
            c *= np.clip(v - i, 0, None) / (total - i)
        return c                                             # c[v]：最大が v 番以下になる割合
    if fixed:
        less = np.searchsorted(np.arange(1, a + 1) * (1 + 1 / n), np.arange(1, b + 1) * (1 + 1 / m) - 1e-9)      # b の見込みより小さくなる a の最大の、いちばん大きい番号
        return float(100 * (np.diff(up_to(b, m)) * up_to(a, n)[less]).sum())
    pa, pb = up_to(a, n), up_to(b, m); below = np.ones(b); w = min(a + 1, b); below[:w] = pa[:w]
    return float(100 * (np.diff(pb) * below).sum())          # b の最大が v+1 番で、a の最大が v 番以下


def need90(b, a=CIRCLE, goal=90.):
    n = next(n for n in range(1, 400) if exact(a, n, b, n) >= goal)
    return {"square": b, "need": n, "one_less": exact(a, n - 1, b, n - 1) if n > 1 else None, "at_need": exact(a, n, b, n), "five": exact(a, 5, b, 5)}


def main():
    out = {"field_check": check_field()}; x, y = draw()
    out["tie_pct"] = float(100 * (largest(x[:, :5]) == largest(y[:, :5])).mean())
    rows = []
    for n in (3, 5, 6, 7, 8, 9, 10, 20, 40):
        r = {"cards": n, "largest_formula": exact(CIRCLE, n, SQUARE, n)}; r.update(flat("largest", pct(says_square(x, y, n, n)))); r.update(flat("average", pct(says_square(x, y, n, n, average)))); rows.append(r)
    write_csv(RES / "by_cards.csv", rows); out["by_cards"] = rows
    out["fixed_same_as_largest"] = bool(all((says_square(x, y, n, n, from_max) == says_square(x, y, n, n)).all() for n in (3, 5, 8, 10, 20, 40)))

    un = []
    for n, m in ((5, 5), (8, 5), (10, 5), (20, 5), (40, 5), (5, 8), (5, 10), (5, 20), (5, 40)):
        r = {"circle_cards": n, "square_cards": m, "largest_formula": exact(CIRCLE, n, SQUARE, m), "fixed_formula": exact(CIRCLE, n, SQUARE, m, True)}
        r.update(flat("largest", pct(says_square(x, y, n, m)))); r.update(flat("fixed", pct(says_square(x, y, n, m, from_max)))); un.append(r)
    write_csv(RES / "uneven_cards.csv", un); out["uneven"] = un
    out["same_2000_circle10_square5"] = {"circle_larger": exact(2000, 5, 2000, 10), "square_larger": exact(2000, 10, 2000, 5)}

    need = [need90(b) for b in (2100, 2200, 2300, 2500, 3000, 4000)]; write_csv(RES / "need_for_90.csv", need); out["need_for_90"] = need
    out["ratio_same"] = {}
    for a, b in ((500, 625), (10000, 12500)):
        p, q = draw(0, a, b); out["ratio_same"]["%d_%d" % (a, b)] = {"five": pct(says_square(p, q, 5, 5)), "formula": need90(b, a)}
    p, q = draw(0, 2000, 2200); out["square_2200_five"] = pct(says_square(p, q, 5, 5))

    re = []
    for k in range(101, 106):
        p, q = draw(k); re.append({"column": k, "five": pct(says_square(p, q, 5, 5))[0], "seven": pct(says_square(p, q, 7, 7))[0], "eight": pct(says_square(p, q, 8, 8))[0], "circle10_square5": pct(says_square(p, q, 10, 5))[0],
                                   "circle10_square5_fixed": pct(says_square(p, q, 10, 5, from_max))[0], "average_five": pct(says_square(p, q, 5, 5, average))[0]})
    write_csv(RES / "remake.csv", re); out["remake"] = {c: wide([r[c] for r in re]) for c in re[0] if c != "column"}
    write_csv(DATA / "first_runs.csv", [{"run": i + 1, "circle_largest_5": x[i, :5].max(), "square_largest_5": y[i, :5].max(), "square_larger": int(y[i, :5].max() > x[i, :5].max())} for i in range(200)])
    out["run1"] = {"circle": x[0, :5], "square": y[0, :5]}
    curve = [{"cards": n, "square_2200": exact(2000, n, 2200, n), "square_2500": exact(2000, n, 2500, n), "square_3000": exact(2000, n, 3000, n)} for n in range(1, 41)]; write_csv(DATA / "formula_curve.csv", curve)
    with open(RES / "a3596_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)

    # 図1：そろえて見るときの、当たる割合
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); c = np.arange(1, 41); ns = [r["cards"] for r in rows]
    ax.plot(c, [r["square_2500"] for r in curve], ":", color=INK, lw=1.6, label="最大で比べる：計算の値"); ax.plot(ns, [r["largest"] for r in rows], "o", color=BLUE, ms=7, label="最大で比べる：数えた値"); ax.plot(ns, [r["average"] for r in rows], "-o", color=ORANGE, ms=6, label="平均で比べる：数えた値")
    ax.axhline(90, color=GRAY, lw=1, ls="--"); ax.text(40.6, 90.6, "9割", fontsize=9.5, ha="right", color=INK)
    ax.annotate("5枚ずつ %s%%" % show(rows[1]["largest"], 1), (5, rows[1]["largest"]), (6.7, 83.9), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.7)); ax.annotate("8枚ずつで9割を超える", (8, rows[4]["largest"]), (.6, 98), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.set_xlim(0, 41); ax.set_ylim(40, 104); ax.set_yticks(range(40, 101, 10)); ax.set_xlabel("それぞれの種類で見る札の枚数"); ax.set_ylabel("四角印が多いと正しく当たる回（%）"); ax.legend(frameon=False, loc="lower right", fontsize=10); ax.set_title("丸印2,000枚と四角印2,500枚を、同じ枚数ずつ見て比べる")
    save(fig, "a3596_same_number_of_cards.png", SRC + "。縦の軸は40%から")

    # 図2：見る枚数をそろえない
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7), sharey=True)
    for ax, pick, key, tt, lab in ((axes[0], [0, 2, 3, 4], "circle_cards", "少ない丸印だけを多く見る（四角印は5枚）", "丸印の見る枚数"), (axes[1], [0, 6, 7, 8], "square_cards", "多い四角印だけを多く見る（丸印は5枚）", "四角印の見る枚数")):
        for i, j in enumerate(pick):
            r = un[j]
            for dx, w, col in ((-.2, "largest", BROWN if i else BLUE), (.2, "fixed", BLUE)):
                ax.bar(i + dx, r[w], .37, color=col); ax.text(i + dx, r[w] + 1.2, show(r[w], 1), ha="center", fontsize=9.5)
        ax.axhline(un[0]["largest"], color=INK, lw=1, ls=":"); ax.set_xticks(range(4)); ax.set_xticklabels(["%d枚" % un[j][key] for j in pick]); ax.set_xlabel(lab); ax.set_title(tt, fontsize=12)
    axes[0].set_ylim(0, 128); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("四角印が多いと正しく当たる回（%）")
    axes[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BROWN), plt.Rectangle((0, 0), 1, 1, color=BLUE), Line2D([], [], color=INK, ls=":", lw=1)], labels=["最大の番号のまま比べる（枚数がそろわない）", "最大から直した見込みで比べる・枚数がそろう比べ", "5枚ずつのとき"], frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); save(fig, "a3596_uneven_cards.png", SRC)

    # 図3：札の枚数の差と、9割に要る枚数
    fig, ax = plt.subplots(figsize=(8, 4.3)); ax.bar(range(6), [r["need"] for r in need], .6, facecolor="white", edgecolor=INK, hatch="..", linewidth=1.2)
    for i, r in enumerate(need):
        ax.text(i, r["need"] + .7, "%d枚" % r["need"], ha="center", fontsize=11, fontweight="bold" if r["square"] == 2500 else None)
    ax.set_xticks(range(6)); ax.set_xticklabels(["%s枚" % format(r["square"], ",") for r in need]); ax.set_xlabel("四角印の札の枚数（丸印は2,000枚）"); ax.set_ylabel("9割当てるのに見る枚数（それぞれ）"); ax.set_ylim(0, 38); ax.set_title("差が小さいほど、9割当てるのに多くの札が要る（計算の値）")
    save(fig, "a3596_cards_for_90.png", "出典：作成者が置いた架空の枚数からの計算（記事3596）")


if __name__ == "__main__":
    main()
