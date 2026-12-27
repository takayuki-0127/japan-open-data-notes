"""3837 直前に見た札を5枚・10枚・全部覚えられる人が、20組40枚を1人で取り終える手数は、まったく覚えない人の何%ずつなのか？（札合わせ）

1人で遊ぶ手数を、覚える枚数を変えて数え、覚えない人の式の値（400手）と比べる。
"""
import numpy as np
import matplotlib.pyplot as plt
from common import (ALL, RUNS, DATA, RES, save, exact_all, exact_none, mean_band, share_band, round_half_up,
                    BLUE, ORANGE, GRAY, INK, BROWN)
from tools import hands, points, field_part, low_high, name_of, write_csv, write_json, one_by_one

SEED = 3837
SRC = "出典：作成者が置いた架空の場（乱数の種 3837）"
MAIN = (5, 10, ALL)
r1 = lambda v, d=1: f"{round_half_up(v, d):,.{d}f}"


def main():
    out = {"field_check": field_part()}
    none = exact_none(); out["formula"] = {"none_hands": {n: exact_none(n) for n in (10, 20, 40)},
                                           "all_hands": {n: exact_all(n)[0] for n in (10, 20, 40)}}

    # 覚える枚数ごと（20,000回ずつ）
    H = {}; rows = []
    for m in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, ALL):
        H[m] = h = hands(m, seed=SEED); b = mean_band(h); q = points(h)
        rows.append({"覚える枚数": name_of(m), "手数の平均": b[0], "幅の下": b[1], "幅の上": b[2], "覚えない人の式の値の何%": 100 * b[0] / none,
                     "10%の所": q[0], "真ん中": q[1], "90%の所": q[2], "いちばん少ない回": int(h.min()), "いちばん多い回": int(h.max())})
        print(rows[-1], flush=True)
    write_csv(DATA / "by_memory.csv", rows)
    out["by_memory"] = rows
    out["main"] = {name_of(m): {"hands": mean_band(H[m]), "pct_of_none": [100 * v / none for v in mean_band(H[m])], "points_10_50_90": points(H[m])} for m in MAIN}
    out["gap_10_minus_all"] = float(H[10].mean() - H[ALL].mean())
    out["gap_5_minus_10"] = float(H[5].mean() - H[10].mean())

    # 別々の並べ方どうしで比べたとき、少なく覚える人のほうが早く終わる回
    out["fewer_hands_pct"] = {f"{name_of(a)}の人が{name_of(b)}の人より少ない": share_band(H[a] < np.roll(H[b], 1000)) for a, b in ((5, 10), (10, ALL), (0, 5))}

    # 作り直し5通り
    re = {m: [float(hands(m, seed=SEED * 100 + j).mean()) for j in range(1, 6)] for m in MAIN}
    out["remake"] = {name_of(m): {**low_high(re[m], H[m].mean()), "pct_min": 100 * min(re[m]) / none, "pct_max": 100 * max(re[m]) / none} for m in MAIN}
    print(out["remake"], flush=True)

    # 決まりを1つ変える・組の数を変える（20,000回ずつ）
    var = []
    for name, k in (("主な場", {}), ("割合で忘れる", dict(by_fade=True)), ("1枚目をすぐ覚える", dict(enter="at once")),
                    ("分かった組を後回し", dict(hold=True)), ("2枚目に覚えている札", dict(second="seen")),
                    ("10組", dict(pairs=10)), ("40組", dict(pairs=40))):
        z = exact_none(k.get("pairs", 20))
        for m in MAIN:
            h = H[m] if not k else hands(m, seed=SEED, **k); b = mean_band(h)
            var.append({"置き方": name, "覚える枚数": name_of(m), "手数の平均": b[0], "幅の下": b[1], "幅の上": b[2], "覚えない人の式の値": z, "式の値の何%": 100 * b[0] / z})
            print(var[-1], flush=True)
    write_csv(RES / "settings.csv", var); out["settings"] = var
    out["same_for_any_order"] = all(np.array_equal(hands(m, seed=SEED, order=o), H[m]) for m in MAIN for o in ("new", "old"))

    # 札を1枚ずつ動かす別の作り
    out["other_program"] = {name_of(m): mean_band(one_by_one(m, 20, ("new",), 6000, SEED)[0]) for m in MAIN}
    out["other_program_runs"] = 6000
    print(out["same_for_any_order"], out["other_program"])
    write_json("a3837_main.json", out)

    # 図1：覚える枚数と手数
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ms = [m for m in H if 0 < m < ALL]; y = [H[m].mean() for m in ms]
    ax.plot(ms, y, "-o", color=ORANGE, ms=5, label="M枚と置いた人（数えた平均）")
    ax.plot([0], [none], "s", color=BROWN, ms=8, label="覚えない人（式の値 400手）", clip_on=False)
    ax.axhline(out["formula"]["all_hands"][20], color=BLUE, ls=":", lw=1.6, label="全部覚える人（式の値 約31.8手）")
    for m in (1, 2, 3, 5, 10):
        ax.annotate(f"{r1(H[m].mean())}手", (m, H[m].mean()), xytext=(7, 7), textcoords="offset points", fontsize=9)
    ax.set_xlim(-0.3, 20.5); ax.set_ylim(0, 430); ax.set_xticks([0, 1, 2, 3, 5, 10, 15, 20])
    ax.set_xlabel("直前に見た札を覚える枚数 M（枚）"); ax.set_ylabel("取り終える手数の平均（手）")
    ax.set_title("20組40枚を1人で取り終える手数"); ax.legend(frameon=False, fontsize=9)
    save(fig, "a3837_by_memory.png", SRC)

    # 図2：回ごとの散らばり
    fig, axes = plt.subplots(3, 1, figsize=(8, 5.6), sharex=True, sharey=True)
    top = int(H[5].max()) + 1; edge = np.arange(20, 101)
    for ax, m, c in zip(axes, MAIN, (ORANGE, ORANGE, BLUE)):
        ax.hist(H[m], bins=edge - .5, weights=np.full(RUNS, 100 / RUNS), color=c)
        ax.axvline(H[m].mean(), color=INK, ls="--", lw=1)
        ax.text(99, 14, f"{name_of(m)}覚える人　平均 {r1(H[m].mean())}手", ha="right", fontsize=10); ax.set_ylabel("回の割合（%）", fontsize=9)
    over = 100 * np.mean(H[5] >= 100)
    axes[0].text(99, 8, f"100手以上は{r1(over, 2)}%（図の外）", ha="right", fontsize=8.5, color=INK)
    axes[0].set_title("回ごとの手数（20組、20,000回。破線は平均）"); axes[2].set_xlabel("取り終えるまでの手数（手）"); axes[2].set_xlim(19, 100)
    save(fig, "a3837_spread.png", SRC)
    write_csv(DATA / "hands_counts.csv", [{"手数": t, **{f"{name_of(m)}の回の数": int((H[m] == t).sum()) for m in MAIN}} for t in range(20, top)])
    out["over_100_hands_pct_M5"] = float(over); write_json("a3837_main.json", out)

    # 図3：決まりを変える
    names = [v["置き方"] for v in var[::3]][:5]; fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for j, (m, c, a) in enumerate(zip(MAIN, (ORANGE, ORANGE, BLUE), (1, .5, 1))):
        v = [next(x["手数の平均"] for x in var if x["置き方"] == n and x["覚える枚数"] == name_of(m)) for n in names]
        x = np.arange(len(names)) + (j - 1) * .27
        ax.bar(x, v, .25, color=c, alpha=a, label=f"{name_of(m)}覚える人")
        for p, w in zip(x, v): ax.text(p, w + 1, r1(w), ha="center", fontsize=8.5)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(["主な場", "割合で\n忘れる", "1枚目を\nすぐ覚える", "分かった組を\n後回し", "2枚目に\n覚えている札"], fontsize=9.5)
    ax.set_ylim(0, 92); ax.set_ylabel("取り終える手数の平均（手）"); ax.set_title("決まりを1つ変えたときの手数（20組）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a3837_rules.png", SRC)


if __name__ == "__main__":
    main()
