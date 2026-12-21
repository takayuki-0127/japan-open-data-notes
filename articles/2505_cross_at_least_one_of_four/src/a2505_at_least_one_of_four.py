"""2505 弱く出る印を1つずつ隠し持つ親どうしでは、珍しい特徴の子は4匹に1匹なのに、1回に4匹生まれると少なくとも1匹出る割合は何%なのか？（掛け合わせ）

企画143の共通の場（場の種2505）の掛け合わせ（cross）で、色が（強・弱）の親どうしを10,000回掛け合わせ、1回4匹の子のうち
色の珍しい見た目（弱い印が2つ）が少なくとも1匹出た割合、子1匹あたりの割合、4匹のうち出た数の分かれ方を数える。
比べる式：1−(3/4)^4。足し算の見込み 4×1/4。
確かめ：1回に1・2・8・12匹。
乱数：np.random.default_rng(2505)。4匹 → 1匹 → 2匹 → 8匹 → 12匹 の順に（10,000, 匹, 4特徴, 2）を引く。
"""
import json
import time
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (cross, is_rare, make_freqs, p_at_least_one, field_check, FIELD_EXPECTED, N_TRAITS, KIDS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2505
N = 10000
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の箱庭の生き物、色が（強・弱）の親どうしを10,000回掛け合わせ（乱数 seed {NO}）"
FR = make_freqs()


def parent():
    g = np.zeros((N_TRAITS, 2), np.int8)
    g[0] = [0, 1]          # 色が（強・弱）、ほかの特徴は（強・強）
    return g


def cross_rare(rng, k):
    """10,000回、1回に k 匹。色の珍しい見た目か（10,000, k）"""
    P = np.broadcast_to(parent(), (N, k, N_TRAITS, 2))
    kid = cross(P, P, rng.random((N, k, N_TRAITS, 2)))
    return is_rare(kid, FR)[..., 0]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    rng = np.random.default_rng(NO)
    r4 = cross_rare(rng, KIDS)
    cnt = r4.sum(1)
    dist_sim = [float((cnt == c).mean()) for c in range(KIDS + 1)]
    dist_formula = [comb(KIDS, c) * 0.25 ** c * 0.75 ** (KIDS - c) for c in range(KIDS + 1)]
    main_ = {
        "kids": KIDS, "runs": N, "p_kid": 0.25,
        "formula_at_least_one": p_at_least_one(0.25, KIDS),
        "add_up": KIDS * 0.25,
        "sim_at_least_one": float(r4.any(1).mean()),
        "sim_kid_share": float(r4.mean()),
        "sim_mean_count": float(cnt.mean()),
        "dist_count_sim": dist_sim, "dist_count_formula": dist_formula,
        "sim_minus_formula_pt": 100 * (float(r4.any(1).mean()) - p_at_least_one(0.25, KIDS)),
        "add_up_minus_formula_pt": 100 * (KIDS * 0.25 - p_at_least_one(0.25, KIDS)),
    }
    by_k = []
    for k in (1, 2, 4, 8, 12):
        if k == KIDS:
            r = r4
        else:
            r = cross_rare(rng, k)
        by_k.append({"kids": k, "formula": p_at_least_one(0.25, k), "sim": float(r.any(1).mean()),
                     "add_up": min(k * 0.25, 1.0), "add_up_raw": k * 0.25, "sim_kid_share": float(r.mean())})
    out = {"field_check": fc, "main": main_, "by_kids": by_k}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_kids.csv", by_k)
    wcsv(RES / "count_dist.csv", [{"count": c, "sim": dist_sim[c], "formula": dist_formula[c]} for c in range(KIDS + 1)])
    curve = [{"kids": k, "formula": p_at_least_one(0.25, k), "add_up": min(k * 0.25, 1.0)} for k in range(1, 13)]
    wcsv(DATA / "curve_1_12.csv", curve)
    with open(DATA / "runs_count.csv", "w", encoding="utf-8") as f:
        f.write("run,rare_kids_of_4\n")
        for i, c in enumerate(cnt, 1):
            f.write(f"{i},{int(c)}\n")

    # 図1：子の数と少なくとも1匹出る割合
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ks = np.arange(1, 13)
    ax.plot(ks, [100 * p_at_least_one(0.25, k) for k in ks], color=BLUE, lw=2, marker="o", ms=4, label="式 1−(3/4)^匹数")
    ax.plot(ks, [100 * min(k * 0.25, 1) for k in ks], color=GRAY, lw=1.5, ls="--", label="足し算の見込み 匹数×1/4（100%で止める）")
    ax.scatter([r["kids"] for r in by_k], [100 * r["sim"] for r in by_k], color=ORANGE, zorder=5, s=36, label="10,000回の掛け合わせ")
    ax.annotate(f"4匹：{100 * main_['formula_at_least_one']:.2f}%（式）", (4, 100 * main_["formula_at_least_one"]),
                xytext=(5.2, 52), arrowprops=dict(arrowstyle="->", color=INK, lw=0.8), fontsize=10)
    ax.set_xlabel("1回に生まれる子の数（匹）")
    ax.set_ylabel("珍しい色の子が少なくとも1匹出る割合（%）")
    ax.set_ylim(0, 105); ax.set_xticks(ks)
    ax.set_title("1匹あたり1/4でも、少なくとも1匹出る割合は足し算より低い")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, f"a{NO}_at_least_one_by_kids.png", SRC + "。1・2・8・12匹は確かめ")

    # 図2：4匹のうち珍しい子の数
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(KIDS + 1)
    ax.bar(x - 0.2, [100 * v for v in dist_sim], 0.4, color=BLUE, label="10,000回の掛け合わせ")
    ax.bar(x + 0.2, [100 * v for v in dist_formula], 0.4, color=LIGHT, label="式（4匹がそれぞれ1/4）")
    for i, v in enumerate(dist_sim):
        ax.text(i - 0.2, 100 * v + 0.8, f"{100 * v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{c}匹" for c in x])
    ax.set_xlabel("4匹のうち珍しい色の子の数")
    ax.set_ylabel("回の割合（%）")
    ax.set_title("1回4匹の分かれ方：0匹の回が3割あまり、2匹以上の回も2割あまり")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_count_of_four.png", SRC)

    # 図3：3つの割合の並び
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    labels = ["子1匹あたり", "少なくとも1匹（4匹のうち）", "足し算の見込み（4×1/4）"]
    vals = [100 * main_["sim_kid_share"], 100 * main_["sim_at_least_one"], 100 * main_["add_up"]]
    cols = [LIGHT, BLUE, GRAY]
    ax.barh(labels[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 1, i, f"{v:.2f}%", va="center", fontsize=10)
    ax.set_xlim(0, 115)
    ax.set_xlabel("%")
    ax.set_title("同じ「4匹に1匹」でも、数える量で値が違う")
    save(fig, f"a{NO}_three_shares.png", SRC + "。上2本は数えた値、下1本は足し算")
    print(json.dumps({"all_equal": fc["all_equal"], "main": main_, "by_k": by_k}, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
