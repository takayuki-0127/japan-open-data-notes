"""2517 手持ちの20種から2枚を選んで作れる1段の比は何通りあり、約すと同じになって重なる比は何通りなのか？（歯車）

企画144の共通の場（場の種2517）の手持ち20種から、1段（回す側 a・回される側 b の2枚、別の歯車）の組のうち、
回される側が大きい190組（r＝b/a＞1）の比を約した分数で数える。
作れる比＝約した分数で違う値の数、重なる比＝190−違う値の数。
確かめ：手持ちを作り直す5通り（make_field(seed=251701〜251705)）、向きを区別した380組。
乱数は手持ちの選び方だけ（場面の乱数は使わない）。
"""
import csv
import json
import time
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stage_pairs, reduce_frac, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2517）"


def count_one_stage(hand, reduce_only=True):
    a, b = stage_pairs(hand)
    if reduce_only:
        k = b > a; a, b = a[k], b[k]
    rn, rd = reduce_frac(b, a)
    c = Counter(zip(rn.tolist(), rd.tolist()))
    multi = {k: v for k, v in c.items() if v > 1}
    g = np.gcd(a, b)
    return dict(a=a, b=b, rn=rn, rd=rd, counter=c, n_pairs=int(len(a)), n_distinct=int(len(c)),
                n_dup=int(len(a) - len(c)), n_values_multi=int(len(multi)), n_pairs_in_multi=int(sum(multi.values())),
                n_gcd_gt1=int((g > 1).sum()), multi=multi)


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    F = make_field()
    h = F["hand"]
    S = count_one_stage(h, True)
    D = count_one_stage(h, False)

    # 重なる値の内わけ（比の小さい順）
    groups = sorted(S["multi"].items(), key=lambda kv: kv[0][0] / kv[0][1])
    grp_rows = []
    for (n, d), v in groups:
        m = (S["rn"] == n) & (S["rd"] == d)
        members = [f"{int(x)}→{int(y)}" for x, y in zip(S["a"][m], S["b"][m])]
        grp_rows.append({"num": n, "den": d, "r": n / d, "n_pairs": v, "pairs": " ".join(members),
                         "reduced_in_hand": bool((d in h.tolist()) and (n in h.tolist()))})
    # 作りどおりの確かめ：同じ値の組の中で、歯の数どうしに公約数のない組（約した形そのもの）は高々1組
    max_coprime_in_group = 0
    for g in grp_rows:
        m = (S["rn"] == g["num"]) & (S["rd"] == g["den"])
        max_coprime_in_group = max(max_coprime_in_group, int((np.gcd(S["a"][m], S["b"][m]) == 1).sum()))
    # 重なりは公約数のある組からだけ起きる：重なって減った分 ≤ 公約数のある組の数
    dup_from_gcd = S["n_pairs_in_multi"] - len(grp_rows)

    # 手持ちを作り直す5通り
    robust = [{"seed": 2517, "n_pairs": S["n_pairs"], "n_distinct": S["n_distinct"], "n_dup": S["n_dup"],
               "n_values_multi": S["n_values_multi"], "n_pairs_in_multi": S["n_pairs_in_multi"], "n_gcd_gt1": S["n_gcd_gt1"],
               "hand": " ".join(map(str, h.tolist()))}]
    for k in range(1, 6):
        sd = 2517 * 100 + k
        Fx = make_field(seed=sd); Sx = count_one_stage(Fx["hand"], True)
        robust.append({"seed": sd, "n_pairs": Sx["n_pairs"], "n_distinct": Sx["n_distinct"], "n_dup": Sx["n_dup"],
                       "n_values_multi": Sx["n_values_multi"], "n_pairs_in_multi": Sx["n_pairs_in_multi"],
                       "n_gcd_gt1": Sx["n_gcd_gt1"], "hand": " ".join(map(str, Fx["hand"].tolist()))})
    # 公約数のある組の数と重なりの数の相関（6通り）
    gx = np.array([r["n_gcd_gt1"] for r in robust], float); dx = np.array([r["n_dup"] for r in robust], float)
    corr = float(np.corrcoef(gx, dx)[0, 1])

    main_res = {
        "one_stage_reduce": {"n_pairs": S["n_pairs"], "n_distinct": S["n_distinct"], "n_dup": S["n_dup"],
                             "n_values_multi": S["n_values_multi"], "n_pairs_in_multi": S["n_pairs_in_multi"],
                             "n_gcd_gt1": S["n_gcd_gt1"], "n_gcd_1": S["n_pairs"] - S["n_gcd_gt1"],
                             "dup_share_pct": 100 * S["n_dup"] / S["n_pairs"],
                             "max_coprime_pairs_in_one_value": max_coprime_in_group,
                             "dup_le_gcd_pairs": bool(S["n_dup"] <= S["n_gcd_gt1"]),
                             "dup_check_from_groups": dup_from_gcd},
        "n_values_reduced_in_hand": int(sum(g["reduced_in_hand"] for g in grp_rows)),
        "dup_groups": grp_rows,
        "both_directions_380": {"n_pairs": D["n_pairs"], "n_distinct": D["n_distinct"], "n_dup": D["n_dup"],
                                "n_values_multi": D["n_values_multi"], "n_pairs_in_multi": D["n_pairs_in_multi"],
                                "distinct_ratio_to_reduce": D["n_distinct"] / S["n_distinct"],
                                "dup_ratio_to_reduce": D["n_dup"] / S["n_dup"]},
        "robust_seeds": robust,
        "robust_dup_range": [min(r["n_dup"] for r in robust[1:]), max(r["n_dup"] for r in robust[1:])],
        "robust_corr_gcd_pairs_vs_dup": corr,
    }
    out = {"field_check": fc, "main": main_res}

    # results
    with open(RES / "a2517_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "dup_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grp_rows[0].keys())); w.writeheader(); w.writerows(grp_rows)
    with open(RES / "robust_seeds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(robust[0].keys())); w.writeheader(); w.writerows(robust)
    # data：190組それぞれ
    rows = []
    for x, y, n, d in zip(S["a"], S["b"], S["rn"], S["rd"]):
        rows.append({"drive": int(x), "driven": int(y), "r": float(y / x), "num_reduced": int(n), "den_reduced": int(d),
                     "gcd": int(np.gcd(x, y)), "same_value_pairs": S["counter"][(int(n), int(d))]})
    with open(DATA / "pairs_190.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # 図1：重なる値ごとの組の数
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    labels = [f"{g['num']}/{g['den']}\n({g['r']:.3f})" for g in grp_rows]
    vals = [g["n_pairs"] for g in grp_rows]
    cols = [ORANGE if v >= 5 else BLUE for v in vals]
    ax.bar(range(len(vals)), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.08, str(v), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, max(vals) + 1); ax.set_yticks(range(0, max(vals) + 2))
    ax.set_ylabel("同じ比になる組の数")
    ax.set_xlabel("約した比 r（回される側÷回す側）")
    ax.set_title(f"190組のうち2組以上が同じ比になる値は{S['n_values_multi']}個、そこに{S['n_pairs_in_multi']}組が入る")
    save(fig, "a2517_dup_groups.png", SRC, y=-0.04)

    # 図2：回す側×回される側の表（同じ比の組の数で色分け）
    idx = {t: i for i, t in enumerate(h.tolist())}
    M = np.full((len(h), len(h)), np.nan)
    for r in rows:
        M[idx[r["driven"]], idx[r["drive"]]] = r["same_value_pairs"]
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap([LIGHT, BLUE, ORANGE, "#b03a10"])
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 5.5], cmap.N)
    im = ax.imshow(M, cmap=cmap, norm=norm, origin="lower")
    ax.set_xticks(range(len(h))); ax.set_xticklabels(h.tolist(), fontsize=8)
    ax.set_yticks(range(len(h))); ax.set_yticklabels(h.tolist(), fontsize=8)
    ax.set_xlabel("回す側の歯の数"); ax.set_ylabel("回される側の歯の数")
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
    cb = fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4.5], shrink=0.8)
    cb.ax.set_yticklabels(["ほかと重ならない", "2組で同じ", "3組で同じ", "5組で同じ"])
    ax.set_title("1段の190組：同じ比になる組の数（白は使わない組）")
    save(fig, "a2517_pair_map.png", SRC, y=0.0)

    # 図3：手持ちを作り直した6通りの重なり
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    names = ["共通の場\n2517"] + [f"作り直し\n{r['seed']}" for r in robust[1:]]
    dv = [r["n_dup"] for r in robust]
    ax.bar(range(6), dv, color=[BLUE] + [GRAY] * 5)
    for i, (v, r) in enumerate(zip(dv, robust)):
        ax.text(i, v + 0.5, f"{v}（違う比{r['n_distinct']}）", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(6)); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, max(dv) + 6)
    ax.set_ylabel("重なる比の数（190−違う比の数）")
    lo, hi = main_res["robust_dup_range"]
    ax.set_title(f"手持ちを作り直した5通りでは、重なる比の数は{lo}〜{hi}")
    save(fig, "a2517_robust_seeds.png", SRC, y=-0.04)

    print(json.dumps({k: v for k, v in main_res["one_stage_reduce"].items()}, ensure_ascii=False))
    print("380:", main_res["both_directions_380"])
    print("robust dup", [r["n_dup"] for r in robust], "gcd>1", [r["n_gcd_gt1"] for r in robust], "corr", corr)
    print("groups", [(g["num"], g["den"], g["n_pairs"]) for g in grp_rows])
    print("all_equal", fc["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
