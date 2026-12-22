"""2674 上限を16から32・64と倍々にすると、戦いの場面（1秒に80）で消える音は半分ずつ減るのか？（同時に鳴る音）

企画157の共通の場（場の種2673）を1秒に80 に縮めた場（make_field(rate=80)）で、上限16・32・64・128 を
新しい音を鳴らさない決まりで流し、消える割合と1場面の消えた音の数を数える。比べる式は席がないと帰る待ちの式（a＝80×長さの平均）。
確かめ：静かな場面（1秒に5）、上限を1つずつ（8〜128）、場を作り直す（種 267401〜267403）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, loss_formula, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2674
SRC = f"出典：作成者が置いた架空のゲームの効果音のデータ（記事{NO}、企画157の共通の場、乱数 seed 2673）"
KS = (16, 32, 64, 128)


def counted(F):
    return np.isfinite(F["t"]) & (F["t"] >= 0)


def run(F, rate, ks):
    d = float(F["dur"][counted(F)].mean())
    rows = []
    for K in ks:
        o = simulate(F["t"], F["dur"], K, "drop")
        rows.append({"rate": rate, "limit": K, "loss_pct": loss_pct(o), "formula_pct": loss_formula(K, rate * d) * 100,
                     "lost_per_scene": float(o["lost"].mean()), "n_per_scene": float(o["n"].mean()), "dur_mean_s": d})
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field(rate=80)
    grid = sorted(set(range(8, 129, 8)) | set(KS))
    rows = run(F, 80, grid)
    del F
    by = {r["limit"]: r for r in rows}
    main_ = {"rate_per_s": 80, "dur_mean_s": by[32]["dur_mean_s"], "offered_mean_a": 80 * by[32]["dur_mean_s"],
             "limits": {str(K): by[K] for K in KS}}
    main_["ratio_loss_32_over_16"] = by[32]["loss_pct"] / by[16]["loss_pct"]
    main_["ratio_loss_64_over_32"] = by[64]["loss_pct"] / by[32]["loss_pct"]
    main_["ratio_lost_count_32_over_16"] = by[32]["lost_per_scene"] / by[16]["lost_per_scene"]
    main_["ratio_lost_count_64_over_32"] = by[64]["lost_per_scene"] / by[32]["lost_per_scene"]
    main_["ratio_formula_32_over_16"] = by[32]["formula_pct"] / by[16]["formula_pct"]
    main_["ratio_formula_64_over_32"] = by[64]["formula_pct"] / by[32]["formula_pct"]
    main_["halving_path_pct"] = [by[16]["loss_pct"], by[16]["loss_pct"] / 2, by[16]["loss_pct"] / 4]
    out["main"] = main_
    out["by_limit_rate80"] = rows
    with open(RES / "by_limit_rate80.csv", "w") as f:
        f.write("limit,loss_pct,formula_pct,lost_per_scene,n_per_scene\n")
        for r in rows:
            f.write(f"{r['limit']},{r['loss_pct']:.6f},{r['formula_pct']:.6f},{r['lost_per_scene']:.4f},{r['n_per_scene']:.4f}\n")

    Q = make_field(rate=5)
    quiet = run(Q, 5, KS)
    del Q
    out["quiet_rate5"] = quiet

    rob = []
    for k in (1, 2, 3):
        G = make_field(seed=NO * 100 + k, rate=80)
        for r in run(G, 80, (16, 32, 64)):
            r["seed"] = NO * 100 + k
            rob.append(r)
        del G
    out["refield"] = rob
    with open(RES / "robust.csv", "w") as f:
        f.write("case,rate,limit,loss_pct,formula_pct,lost_per_scene\n")
        for r in [dict(x, case="base") for x in rows if x["limit"] in KS] + [dict(x, case="quiet") for x in quiet] + \
                 [dict(x, case=f"refield_{x['seed']}") for x in rob]:
            f.write(f"{r['case']},{r['rate']},{r['limit']},{r['loss_pct']:.6f},{r['formula_pct']:.6f},{r['lost_per_scene']:.4f}\n")
    with open(DATA / "doubling_main.csv", "w") as f:
        f.write("limit,loss_pct,halving_path_pct,lost_per_scene\n")
        for i, K in enumerate((16, 32, 64)):
            f.write(f"{K},{by[K]['loss_pct']:.6f},{by[16]['loss_pct'] / 2 ** i:.6f},{by[K]['lost_per_scene']:.4f}\n")

    # 図1：上限を倍々にしたときの消える割合と「半分ずつ」の線
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(3)
    v = [by[K]["loss_pct"] for K in (16, 32, 64)]
    h = main_["halving_path_pct"]
    ax.bar(x - 0.2, v, 0.4, color=BLUE, label="数えた値（1秒に80）")
    ax.bar(x + 0.2, h, 0.4, color=LIGHT, edgecolor=BLUE, hatch="//", label="半分ずつ減ったとしたら")
    for i in range(3):
        ax.text(i - 0.2, v[i] + 1, f"{v[i]:.3f}%", ha="center", fontsize=9)
        ax.text(i + 0.2, h[i] + 1, f"{h[i]:.3f}%", ha="center", fontsize=8.5, color=GRAY)
    ax.text(0.5, 85, f"×{main_['ratio_loss_32_over_16']:.3f}", ha="center", color=INK, fontsize=10)
    ax.text(1.5, 85, f"×{main_['ratio_loss_64_over_32']:.3f}", ha="center", color=INK, fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["上限16", "上限32", "上限64"])
    ax.set_ylabel("鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, 95)
    ax.set_title("最初の倍では3割ほどしか減らず、次の倍で大きく減る")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    save(fig, "a2674_doubling.png", SRC + "を1秒に80 に縮めた場。新しい音を鳴らさない決まり", y=-0.03)

    # 図2：上限8〜128 の曲線と式
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(grid, [by[K]["loss_pct"] for K in grid], "o-", color=BLUE, ms=4, label="数えた値（1秒に80）")
    ax.plot(grid, [by[K]["formula_pct"] for K in grid], "--", color=ORANGE, label="席がないと帰る待ちの式")
    a = main_["offered_mean_a"]
    ax.axvline(a, color=GRAY, lw=1, ls=":")
    ax.text(a + 2, 40, f"同時に鳴る数の平均の見込み\n{a:.3f}（80×長さの平均）", fontsize=8.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 64, 128])
    ax.set_xticklabels(["8", "16", "32", "64", "128"])
    ax.set_xlabel("同時に鳴らせる数の上限（目盛りは倍ごと）")
    ax.set_ylabel("鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("上限が平均の見込み（約64）を超えたあたりで0に近づく")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a2674_by_limit.png", SRC + "を1秒に80 に縮めた場", y=-0.03)

    # 図3：1場面の消えた音の数（戦いの場面と静かな場面）
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    qb = {r["limit"]: r for r in quiet}
    x = np.arange(4)
    b80 = [by[K]["lost_per_scene"] for K in KS]
    b5 = [qb[K]["lost_per_scene"] for K in KS]
    ax.bar(x - 0.2, b80, 0.4, color=BLUE, label="戦いの場面（1秒に80）")
    ax.bar(x + 0.2, b5, 0.4, color=GREEN, label="静かな場面（1秒に5）")
    for i in range(4):
        ax.text(i - 0.2, b80[i] + 8, f"{b80[i]:.3f}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, b5[i] + 8, f"{b5[i]:.4f}", ha="center", fontsize=8.5, color=GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels([f"上限{K}" for K in KS])
    ax.set_ylabel("1場面の鳴らずに消えた音の数")
    ax.set_ylim(0, 700)
    ax.set_title("消えた音の数も割合と同じ比で減る（来た音の数はどの上限でも同じ）", fontsize=12)
    ax.legend(frameon=False)
    save(fig, "a2674_lost_count.png", SRC + "を1秒に80・1秒に5 に縮めた場。1場面＝10秒", y=-0.03)

    out_run = round(time.time() - t0, 1)
    with open(RES / "a2674_main.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(json.dumps(quiet, ensure_ascii=False))
    print("field all_equal", out["field_check"]["all_equal"], "sec", out_run)


if __name__ == "__main__":
    main()
