"""2858 物を20から1,000に増やすと、前へ戻す並べ方の探す回数の平均は何倍になり、物の数に比例するのか？（前に戻す並べ方）

物の数を20・50・100・200・500・1,000にし、どれも上位1割で6割になるように偏りの傾きを決め直す。比べに、傾きを100のときのまま固定する。場の種2853。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

R = lambda x, n=4: c.round_half_up(x, n)


def B(v):
    """回ごとの値の平均と幅（平均、下、上）"""
    return [R(z) for z in c.mean_band(v)]


def ratio_band(a, b):
    """平均の比 a÷b と、回を束にして1,000回引き直した幅（2.5〜97.5%）。引き直しの種は1"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (1000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return [R(z) for z in (a.mean() / b.mean(), *np.quantile(r, [.025, .975]))]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2858、乱数の種 2853）"
NS = (20, 50, 100, 200, 500, 1000)


def settled(n, p):
    """落ち着いた後の、前へ戻す並べ方の探す回数の平均（回ごと）"""
    return c.run_rule(c.make_field(n=n, p=p), "front")[c.SETTLED:].mean(0)


def main():
    t0 = time.time(); out = start(); a0 = c.exponent(); K = {}; S = {}; out["fixed_exponent"] = R(a0)
    for n in NS:
        p, q, t = c.shares(n), c.shares(n, a=a0), c.shares_two_level(n); top = n // 10; K[n] = settled(n, p)
        S[n] = {"exponent": R(c.exponent(n)), "front": B(K[n]), "formula": R(c.front_mean(p)), "formula_per_item": R(c.front_mean(p) / n), "counted_per_item": R(K[n].mean() / n),
                "ratio_to_20": ratio_band(K[n], K[20]), "sorted_formula": R(c.sorted_mean(p)),
                "fixed_formula": R(c.front_mean(q)), "fixed_per_item": R(c.front_mean(q) / n), "fixed_top_tenth_pct": R(q[:top].sum() * 100), "fixed_top10_items_pct": R(q[:10].sum() * 100),
                "top10_items_pct": R(p[:10].sum() * 100), "two_level_formula": R(c.front_mean(t))}
        for k, r in (("formula_ratio", p), ("fixed_ratio", q), ("two_level_ratio", t)):
            b = {"formula_ratio": c.shares(20), "fixed_ratio": c.shares(20, a=a0), "two_level_ratio": c.shares_two_level(20)}[k]
            S[n][k] = R(c.front_mean(r) / c.front_mean(b))
        S[n]["sorted_ratio"] = R(c.sorted_mean(p) / c.sorted_mean(c.shares(20)))
    f20, f1000 = settled(20, c.shares(20, a=a0)), settled(1000, c.shares(1000, a=a0))
    out["fixed_counted"] = {"20": B(f20), "1000": B(f1000), "ratio": ratio_band(f1000, f20)}
    out["sizes"] = {str(n): v for n, v in S.items()}
    out["main"] = {"front_20": S[20]["front"], "front_1000": S[1000]["front"], "ratio": S[1000]["ratio_to_20"], "items_ratio": 50, "fixed_ratio_formula": S[1000]["fixed_ratio"], "fixed_ratio_counted": out["fixed_counted"]["ratio"]}
    dump(2858, out)
    keys = ["exponent", "formula", "formula_per_item", "formula_ratio", "fixed_formula", "fixed_per_item", "fixed_ratio", "fixed_top_tenth_pct", "two_level_formula", "two_level_ratio", "sorted_formula"]
    wcsv(RES / "by_items.csv", ["items", "front", "front_lo", "front_hi", "ratio_to_20", "ratio_lo", "ratio_hi"] + keys, [[n, *S[n]["front"], *S[n]["ratio_to_20"], *(S[n][k] for k in keys)] for n in NS])
    wcsv(DATA / "runs_mean.csv", ["run"] + [f"items{n}" for n in NS], [[i + 1, *(R(K[n][i]) for n in NS)] for i in range(c.RUNS)])

    x = np.arange(len(NS)); same = [S[n]["front"][0] for n in NS]; fx = [S[n]["fixed_formula"] for n in NS]
    # 図1：物の数と平均（どちらも等間隔の目盛り）
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot([20, 1000], [same[0], same[0] * 50], color=GRAY, ls="--", lw=1.3, label="20個のときから比例した場合")
    ax.plot(NS, same, "o-", color=BLUE, lw=2, label="上位1割の割合を6割にそろえる（数えた値）"); ax.plot(NS, fx, "s-", color=ORANGE, lw=2, label="偏りの傾きを固定する（式）")
    ax.annotate(f"{R(same[-1], 1):.1f}番目\n20個の{R(S[1000]['ratio_to_20'][0], 2):.2f}倍", (1000, same[-1]), (1015, same[-1]), va="center", fontsize=9, color=BLUE)
    ax.annotate(f"{R(fx[-1], 1):.1f}番目\n20個の{R(S[1000]['fixed_ratio'], 2):.2f}倍", (1000, fx[-1]), (1015, fx[-1]), va="center", fontsize=9, color=ORANGE)
    ax.set_xlim(0, 1160); ax.set_ylim(0, 270); ax.set_xticks([20, 100, 200, 500, 1000]); ax.set_xticklabels(["20", "100", "200", "500", "1,000"]); ax.set_xlabel("物の数（個）"); ax.set_ylabel("探す回数の平均（番目）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("上位1割の割合をそろえると比例に近く、傾きを固定すると離れる"); save(fig, "a2858_mean_by_items.png", SRC)

    # 図2：物の数で割った値
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for y, col, m, lb, dy in (([S[n]["front"][0] / n * 100 for n in NS], BLUE, "o-", "上位1割の割合を6割にそろえる（数えた値）", -2.6), ([S[n]["fixed_formula"] / n * 100 for n in NS], ORANGE, "s-", "偏りの傾きを固定する（式）", 1.2)):
        ax.plot(x, y, m, color=col, lw=2, label=lb)
        for i, v in enumerate(y):
            d = dy if i < 2 else (1.2 if col == BLUE else -2.6)
            ax.text(i, v + (0 if i == 2 and col == ORANGE else d), "" if i == 2 and col == ORANGE else f"{R(v, 1):.1f}%", ha="center", fontsize=9, color=col)
    ax.set_xticks(x); ax.set_xticklabels([f"{n:,}個" for n in NS]); ax.set_ylim(0, 42); ax.set_xlabel("物の数（目盛りは等間隔ではない）"); ax.set_ylabel("探す回数の平均 ÷ 物の数（%）"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("平均は一覧の何%の所か：比例するなら横ばいになる"); save(fig, "a2858_mean_per_item.png", SRC)

    # 図3：上位1割が占める割合
    fig, ax = plt.subplots(figsize=(8, 4.2)); y = [S[n]["fixed_top_tenth_pct"] for n in NS]
    ax.bar(x - .19, [60] * 6, .36, color=BLUE, label="そろえた置き方（作りどおり6割）"); ax.bar(x + .19, y, .36, color=ORANGE, label="傾きを固定した置き方")
    for i, v in enumerate(y):
        ax.text(i + .19, v + 1, f"{R(v, 1):.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{n:,}個" for n in NS]); ax.set_ylim(0, 95); ax.set_xlabel("物の数"); ax.set_ylabel("上位1割の物が使う回数に占める割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("傾きを固定すると、物が増えるほど上位1割に集まる（式）"); save(fig, "a2858_top_tenth_share.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
