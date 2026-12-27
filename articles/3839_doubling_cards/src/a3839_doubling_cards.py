"""3839 札を10組・20組・40組と倍々に増やすと、手数は、全部覚える人と6枚だけ覚える人とで、それぞれ何倍ずつになるのか？（札合わせ）

1人で遊ぶ手数を組の数ごとに数え、組が倍になるたびに何倍になるかを出す。
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (ALL, DATA, RES, save, exact_all, exact_none, mean_band, ratio_band, round_half_up,
                    BLUE, ORANGE, GRAY, INK, BROWN)
from tools import hands, points, field_part, low_high, name_of, write_csv, write_json, one_by_one

SEED = 3839
SRC = "出典：作成者が置いた架空の場（乱数の種 3839）"
SIZES = (10, 20, 40)
STEPS = ((10, 20), (20, 40))
r1 = lambda v, d=1: f"{round_half_up(v, d):,.{d}f}"
step = lambda a, b: f"{a}→{b}組"


def row_of(name, h):
    row = {"置き方": name, **{f"{n}組の手数": float(h[n].mean()) for n in SIZES}}
    for a, b in STEPS:
        t = ratio_band(h[b], h[a]); row[f"{step(a, b)}で何倍"] = t[0]; row[f"{step(a, b)}の幅の下"] = t[1]; row[f"{step(a, b)}の幅の上"] = t[2]
    print(row, flush=True)
    return row


def main():
    out = {"field_check": field_part()}
    fa, fn = ({n: g(n) for n in (5,) + SIZES + (80,)} for g in (lambda n: exact_all(n)[0], exact_none))
    out["formula"] = {"all_hands": fa, "none_hands": fn, "all_times": {step(a, b): fa[b] / fa[a] for a, b in STEPS}, "none_times": {step(a, b): fn[b] / fn[a] for a, b in STEPS}}

    H = {m: {n: hands(m, seed=SEED, pairs=n) for n in SIZES} for m in (ALL, 6)}
    out["main"] = {name_of(m): {"hands": {n: mean_band(H[m][n]) for n in SIZES}, "times": {step(a, b): ratio_band(H[m][b], H[m][a]) for a, b in STEPS},
                                "points_10_50_90": {n: points(H[m][n]) for n in SIZES}, "hands_per_pair": {n: float(H[m][n].mean() / n) for n in SIZES}} for m in H}
    print(out["main"], flush=True)

    # 作り直し5通り
    re = {m: [{n: hands(m, seed=SEED * 100 + j, pairs=n).mean() for n in SIZES} for j in range(1, 6)] for m in H}
    out["remake"] = {name_of(m): {"hands": {n: low_high([r[n] for r in re[m]], H[m][n].mean()) for n in SIZES},
                                  "times": {step(a, b): low_high([r[b] / r[a] for r in re[m]], H[m][b].mean() / H[m][a].mean()) for a, b in STEPS}} for m in H}
    print(out["remake"], flush=True)

    # 覚える枚数を変える（組の数の伸びとくらべる）
    by = []
    for m in (3, 4, 6, 8, 12, 24, ALL):
        by.append(row_of(name_of(m), H[m] if m in H else {n: hands(m, seed=SEED, pairs=n) for n in SIZES}))
    write_csv(DATA / "by_memory.csv", by); out["by_memory"] = by
    h = {n: hands(m, seed=SEED, pairs=n) for n, m in ((10, 3), (20, 6), (40, 12))}
    out["memory_doubled_too"] = row_of("覚える枚数も3・6・12枚", h)

    # 決まりを1つ変える（6枚の人）
    var = [row_of("主な場", H[6])]
    for name, k in (("割合で忘れる", dict(by_fade=True)), ("1枚目をすぐ覚える", dict(enter="at once")), ("分かった組を後回し", dict(hold=True)), ("2枚目に覚えている札", dict(second="seen"))):
        var.append(row_of(name, {n: hands(6, seed=SEED, pairs=n, **k) for n in SIZES}))
    write_csv(RES / "settings.csv", var); out["settings"] = var

    o = {n: one_by_one(6, n, ("new",), 20_000, SEED)[0] for n in SIZES}
    out["other_program"] = {"hands_6": {n: mean_band(o[n]) for n in SIZES}, "times": {step(a, b): ratio_band(o[b], o[a]) for a, b in STEPS}, "runs": 20_000}; print(out["other_program"])
    write_json("a3839_main.json", out)

    # 図1：手数
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(3)
    for j, (m, c, lab) in enumerate(((ALL, BLUE, "全部覚える人"), (6, ORANGE, "6枚と置いた人"))):
        y = [H[m][n].mean() for n in SIZES]; ax.bar(x + (j - .5) * .36, y, .34, color=c, label=lab)
        for p, v in zip(x + (j - .5) * .36, y): ax.text(p, v + 3, f"{r1(v)}手", ha="center", fontsize=9.5)
        for i in range(2): ax.text(i + .5, (150, 135)[j], f"{'全部' if m == ALL else '6枚'}：{r1(y[i + 1] / y[i], 2)}倍", ha="center", fontsize=9.5, color=c)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}組（{2 * n}枚）" for n in SIZES]); ax.set_ylim(0, 185); ax.set_ylabel("取り終える手数の平均（手）")
    ax.set_title("組の数を倍々にしたときの手数（1人）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3839_hands.png", SRC)

    # 図2：何倍になるか、覚える枚数ごと
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), sharey=True); lab = ["0枚\n（式）"] + [r["置き方"] for r in by if r["置き方"] != "24枚"]
    for ax, (a, b) in zip(axes, STEPS):
        y = [fn[b] / fn[a]] + [r[f"{step(a, b)}で何倍"] for r in by if r["置き方"] != "24枚"]
        ax.bar(range(len(y)), y, color=[BROWN] + [ORANGE] * 5 + [BLUE], width=.65)
        for i, v in enumerate(y): ax.text(i, v + .06, r1(v, 2), ha="center", fontsize=9.5)
        ax.set_xticks(range(len(y))); ax.set_xticklabels(lab, fontsize=9.5); ax.axhline(2, color=INK, ls=":", lw=1); ax.set_title(f"{a}組から{b}組へ", fontsize=12); ax.set_xlabel("覚える枚数")
    axes[0].set_ylim(0, 4.5); axes[0].set_ylabel("手数が何倍になるか（倍）"); fig.suptitle("組を2倍にしたときの手数の倍率（点線は2倍）", y=1.0, fontsize=13)
    save(fig, "a3839_times.png", SRC, y=-.06)

    # 図3：忘れ方の形
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for row, ls, mk, lab, dy in ((var[0], "-", "o", "見たのが古い札から忘れる（6枚）", 5), (var[1], "--", "s", "1手ごとに11.9%ずつ忘れる", -16)):
        y = [row[f"{n}組の手数"] for n in SIZES]; ax.plot(SIZES, y, ls=ls, marker=mk, color=ORANGE if mk == "o" else GRAY, label=lab)
        for n, v in zip(SIZES, y):
            if n == 10: ax.annotate(f"{r1(v)}手", (n, v), xytext=(-9, -10 if mk == "o" else 7), textcoords="offset points", fontsize=9.5, ha="right", color=ORANGE if mk == "o" else INK)
            elif n == 40 or mk == "o": ax.annotate(f"{r1(v)}手", (n, v), xytext=(-8, dy), textcoords="offset points", fontsize=9.5, ha="right" if mk == "o" else "left", color=ORANGE if mk == "o" else INK)
    ax.plot(SIZES, [H[ALL][n].mean() for n in SIZES], "-^", color=BLUE, label="全部覚える人")
    ax.set_xticks(SIZES); ax.set_xlim(5, 43); ax.set_ylim(0, 178); ax.set_xlabel("組の数"); ax.set_ylabel("取り終える手数の平均（手）")
    ax.set_title("20組でそろえた2通りの忘れ方が、40組では離れる"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3839_forget.png", SRC)


if __name__ == "__main__":
    main()
