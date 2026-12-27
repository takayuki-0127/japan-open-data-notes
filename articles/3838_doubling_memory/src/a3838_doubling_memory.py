"""3838 覚えられる枚数を3枚から6枚・12枚・24枚へ倍々に増やすと、取り終える手数は、それぞれ前の何%に減るのか？（札合わせ）

1人で遊ぶ手数を覚える枚数ごとに数え、倍にするたびに前の何%になるかを出す。
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (ALL, DATA, RES, save, exact_all, exact_none, mean_band, ratio_band, round_half_up, play,
                    BLUE, ORANGE, GRAY, INK)
from tools import hands, points, pct, field_part, low_high, name_of, write_csv, write_json, one_by_one

SEED = 3838
SRC = "出典：作成者が置いた架空の場（乱数の種 3838）"
MAIN = (3, 6, 12, 24)
STEPS = ((3, 6), (6, 12), (12, 24))
r1 = lambda v, d=1: f"{round_half_up(v, d):,.{d}f}"
step = lambda a, b: f"{a}→{b}枚"


def main():
    out = {"field_check": field_part(), "formula_all_hands": {n: exact_all(n)[0] for n in (10, 20, 40)}}

    # 覚える枚数を1枚ずつ
    H = {}; rows = []
    for m in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 24, ALL):
        H[m] = h = hands(m, seed=SEED); b = mean_band(h); q = points(h)
        rows.append({"覚える枚数": name_of(m), "手数の平均": b[0], "幅の下": b[1], "幅の上": b[2], "10%の所": q[0], "真ん中": q[1], "90%の所": q[2],
                     "全部覚える人の式の値との差": b[0] - out["formula_all_hands"][20]})
        print(rows[-1], flush=True)
    write_csv(DATA / "by_memory.csv", rows); out["by_memory"] = rows
    out["main"] = {"hands": {name_of(m): mean_band(H[m]) for m in MAIN}, "pct_of_before": {step(a, b): pct(ratio_band(H[b], H[a])) for a, b in STEPS},
                   "hands_less": {step(a, b): float(H[a].mean() - H[b].mean()) for a, b in STEPS}}
    out["same_24_and_all"] = bool(np.array_equal(H[24], H[ALL])); out["same_20_and_all"] = bool(np.array_equal(H[20], H[ALL]))
    print(out["main"], flush=True)

    # 作り直し5通り
    re = [{m: hands(m, seed=SEED * 100 + j).mean() for m in MAIN} for j in range(1, 6)]
    out["remake"] = {"hands": {name_of(m): low_high([r[m] for r in re], H[m].mean()) for m in MAIN},
                     "pct_of_before": {step(a, b): low_high([100 * r[b] / r[a] for r in re], 100 * H[b].mean() / H[a].mean()) for a, b in STEPS}}
    print(out["remake"], flush=True)

    # 決まりを1つ変える・組の数を変える（20,000回ずつ）
    var = []
    for name, k in (("主な場", {}), ("10組", dict(pairs=10)), ("40組", dict(pairs=40)), ("割合で忘れる", dict(by_fade=True)),
                    ("1枚目をすぐ覚える", dict(enter="at once")), ("分かった組を後回し", dict(hold=True)), ("2枚目に覚えている札", dict(second="seen"))):
        h = {m: H[m] if not k else hands(m, seed=SEED, **k) for m in MAIN}
        row = {"置き方": name, **{f"{name_of(m)}の手数": float(h[m].mean()) for m in MAIN}}
        for a, b in STEPS:
            t = pct(ratio_band(h[b], h[a])); row[f"{step(a, b)}で前の何%"] = t[0]; row[f"{step(a, b)}の幅の下"] = t[1]; row[f"{step(a, b)}の幅の上"] = t[2]
        var.append(row); print(row, flush=True)
    write_csv(RES / "settings.csv", var); out["settings"] = var

    # 割合で忘れる人を、倍々に忘れにくくする
    rate = (.2, .1, .05, .025)
    f = [play((ALL,), fade=v, seed=SEED)["hands"] for v in rate]
    fr = [{"1手ごとに忘れる割合（%）": 100 * v, "手数の平均": float(x.mean()), "前の何%": float(100 * x.mean() / f[i - 1].mean()) if i else ""} for i, (v, x) in enumerate(zip(rate, f))]
    write_csv(RES / "forget_by_rate.csv", fr); out["forget_by_rate"] = fr; print(fr, flush=True)

    a, b = (one_by_one(m, 20, ("new",), 6000, SEED)[0] for m in (3, 6))
    out["other_program"] = {"3枚": mean_band(a), "6枚": mean_band(b), "3→6枚で前の何%": pct(ratio_band(b, a)), "runs": 6000}; print(out["other_program"])
    write_json("a3838_main.json", out)

    # 図1：覚える枚数と手数
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ms = [m for m in H if m < ALL]; ax.plot(ms, [H[m].mean() for m in ms], "-", color=ORANGE, lw=1.6)
    ax.plot([m for m in ms if m not in MAIN], [H[m].mean() for m in ms if m not in MAIN], "o", color=ORANGE, ms=4)
    ax.plot(MAIN, [H[m].mean() for m in MAIN], "o", color=ORANGE, ms=9, label="M枚と置いた人（大きい点は3・6・12・24枚）")
    ax.axhline(out["formula_all_hands"][20], color=BLUE, ls=":", lw=1.6, label="全部覚える人（式の値 約31.8手）")
    for m in MAIN: ax.annotate(f"{r1(H[m].mean())}手", (m, H[m].mean()), xytext=(4, 9), textcoords="offset points", fontsize=10)
    for (a, b), x in zip(STEPS, (4.7, 9.2, 18)):
        ax.text(x, 12, f"{a}→{b}枚\n前の{r1(100 * H[b].mean() / H[a].mean())}%", ha="center", fontsize=9.5)
    ax.set_xlim(2, 25.5); ax.set_ylim(0, 98); ax.set_xticks([3, 6, 9, 12, 16, 20, 24])
    ax.set_xlabel("直前に見た札を覚える枚数 M（枚）"); ax.set_ylabel("取り終える手数の平均（手）")
    ax.set_title("覚える枚数を増やしたときの手数（20組、1人）"); ax.legend(frameon=False, fontsize=9)
    save(fig, "a3838_by_memory.png", SRC)

    # 図2：組の数ごとの、前の何%
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.9), sharey=True)
    for ax, name, tt in zip(axes, ("10組", "主な場", "40組"), ("10組（20枚）", "20組（40枚）", "40組（80枚）")):
        row = next(v for v in var if v["置き方"] == name); y = [row[f"{step(a, b)}で前の何%"] for a, b in STEPS]
        ax.bar(range(3), y, color=ORANGE, width=.72)
        for i, v in enumerate(y): ax.text(i, 25, f"{r1(v)}%", ha="center", va="center", fontsize=9.5, color="white")
        ax.axhline(50, color=INK, ls=":", lw=1); ax.set_xticks(range(3)); ax.set_xticklabels([step(a, b) for a, b in STEPS], fontsize=9.5); ax.set_title(tt, fontsize=12)
    axes[0].set_ylim(0, 112); axes[0].set_ylabel("手数が前の何%になるか（%）")
    fig.suptitle("覚える枚数を2倍にするたびの減り方（点線は半分）", y=1.02, fontsize=13)
    save(fig, "a3838_by_pairs.png", SRC)

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); names = ["主な場", "割合で忘れる", "1枚目をすぐ覚える", "分かった組を後回し", "2枚目に覚えている札"]
    for j, ((a, b), al) in enumerate(zip(STEPS, (1, .7, .4))):
        y = [next(v for v in var if v["置き方"] == n)[f"{step(a, b)}で前の何%"] for n in names]; x = np.arange(5) + (j - 1) * .27
        ax.bar(x, y, .25, color=ORANGE, alpha=al, label=step(a, b))
        for p, v in zip(x, y): ax.text(p, v + 1.2, r1(v), ha="center", fontsize=8.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(["主な場", "割合で\n忘れる", "1枚目を\nすぐ覚える", "分かった組を\n後回し", "2枚目に\n覚えている札"], fontsize=9.5)
    ax.set_ylim(0, 122); ax.set_ylabel("手数が前の何%になるか（%）"); ax.set_title("決まりを1つ変えたときの減り方（20組）"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    save(fig, "a3838_rules.png", SRC)


if __name__ == "__main__":
    main()
