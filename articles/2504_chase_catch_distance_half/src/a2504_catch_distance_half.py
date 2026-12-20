"""2504 追いついたとする距離を1から0.5に縮めると、まっすぐ逃げる相手を後ろから追う敵の追いつく時間は何%延びるのか？（追いかける敵）

企画142の共通の場（場の種2493）の決まりで、印は (10, 0) から敵と反対の向き（one_path(psi=0)）にまっすぐ逃げる。
敵は原点から速さ1.5、相手の方を向く・曲がり放題。追いついたとする距離1 と0.5 を比べる。
比べる式：真後ろから追うとき (D−r)/(n−1)。
確かめ：1,000通りで距離1 と0.5、始めの距離5・20、速さの比1.2・2、距離を0.1〜2 に並べる。
場面の乱数は使わない（共通の場の決まりと1,000通りに置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, one_path, chase, field_check, t_tail, q_inv, FIELD_EXPECTED, KINDS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2504）。企画142の共通の場（乱数 seed 2493）の決まり"


def tail_pair(D=10.0, v=1.5):
    P = one_path(D=D, psi=0.0)
    a = float(chase(P, v=v)["T"][0]); b = float(chase(P, v=v, catch_r=0.5)["T"][0])
    fa, fb = t_tail(D, v, 1.0), t_tail(D, v, 0.5)
    return {"D": D, "v": v, "T_r1": a, "T_r05": b, "pct": 100 * (b / a - 1), "diff_s": b - a,
            "formula_r1": fa, "formula_r05": fb, "formula_pct": 100 * (fb / fa - 1), "formula_diff_s": fb - fa}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    m = tail_pair()
    out["main"] = m
    # ---- 確かめ：始めの距離・速さの比 ----
    rob = [dict(variant="主な比べ（始めの距離10・速さの比1.5）", **m)]
    for name, D, v in [("始めの距離5", 5.0, 1.5), ("始めの距離20", 20.0, 1.5), ("速さの比1.2", 10.0, 1.2), ("速さの比2", 10.0, 2.0)]:
        rob.append(dict(variant=name, **tail_pair(D, v)))
    out["robust_tail"] = rob
    # ---- 確かめ：追いついたとする距離を並べる（真後ろ） ----
    P = one_path(psi=0.0)
    rs = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    curve = [{"catch_r": r, "T": float(chase(P, catch_r=r)["T"][0]), "formula": t_tail(10.0, 1.5, r)} for r in rs]
    out["curve_tail"] = curve
    print("tail", round(time.time() - t0, 1))

    # ---- 確かめ：1,000通り ----
    F = make_field()
    T1 = chase(F)["T"]; T05 = chase(F, catch_r=0.5)["T"]
    d = T05 - T1
    pp = 100 * (T05 / T1 - 1)
    out["field"] = {"n": int(len(T1)), "not_caught_r1": int(np.isnan(T1).sum()), "not_caught_r05": int(np.isnan(T05).sum()),
                    "mean_r1": float(T1.mean()), "mean_r05": float(T05.mean()),
                    "pct_of_means": 100 * float(T05.mean() / T1.mean() - 1),
                    "mean_diff_s": float(d.mean()), "diff_q10": float(q_inv(d, 0.1)), "diff_q50": float(q_inv(d, 0.5)),
                    "diff_q90": float(q_inv(d, 0.9)), "diff_min": float(d.min()), "diff_max": float(d.max()),
                    "share_diff_below_0995_pct": 100 * float(np.mean(d < 0.995)),
                    "by_kind_share_diff_below_0995_pct": [100 * float(np.mean(d[F["kind"] == k] < 0.995)) for k in range(3)],
                    "mean_of_path_pct": float(pp.mean()), "path_pct_q50": float(q_inv(pp, 0.5)),
                    "by_kind_pct_of_means": [100 * float(T05[F["kind"] == k].mean() / T1[F["kind"] == k].mean() - 1) for k in range(3)],
                    "by_kind_mean_diff_s": [float(d[F["kind"] == k].mean()) for k in range(3)]}
    print("field", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2504_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust_tail.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "curve_tail.csv", "w", encoding="utf-8") as f:
        f.write("catch_r,T_sim,T_formula\n")
        for c in curve:
            f.write(f"{c['catch_r']},{c['T']:.2f},{c['formula']:.6f}\n")
    with open(DATA / "field_paths.csv", "w", encoding="utf-8") as f:
        f.write("path,kind,D,T_r1,T_r05,diff_s\n")
        for i in range(len(T1)):
            f.write(f"{i + 1},{int(F['kind'][i])},{F['D'][i]:.6f},{T1[i]:.2f},{T05[i]:.2f},{d[i]:.2f}\n")

    # ---- 図1：真後ろから追うときの時間（距離を並べる） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    rr = np.linspace(0, 2.1, 50)
    ax.plot(rr, t_tail(10.0, 1.5, rr), color=GRAY, lw=1.2, label="式：（10−距離）÷（1.5−1）")
    ax.plot([c["catch_r"] for c in curve], [c["T"] for c in curve], "o", color=BLUE, ms=6, label="シミュレーション（刻み0.01秒）")
    for c in curve:
        if c["catch_r"] in (0.5, 1.0):
            ax.annotate(f"距離{c['catch_r']:g}：{c['T']:.2f}秒", (c["catch_r"], c["T"]), xytext=(12, 8),
                        textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlim(0, 2.1); ax.set_ylim(15, 20.5)
    ax.set_xlabel("追いついたとする距離"); ax.set_ylabel("追いついた時刻（秒）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("真後ろから追うと、距離を0.5縮めた分だけ1秒延びる（式どおり）")
    save(fig, "a2504_tail_by_distance.png", SRC + "。印は (10, 0) から敵と反対の向きへまっすぐ、敵は速さ1.5。縦軸は15から")

    # ---- 図2：置き方を変えた何%延びるか ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["主な比べ\n距離10・1.5", "始めの距離5", "始めの距離20", "速さの比1.2", "速さの比2", "1,000通り\n（平均どうし）"]
    vals = [x["pct"] for x in rob] + [out["field"]["pct_of_means"]]
    cols = [BLUE, LIGHT, LIGHT, LIGHT, LIGHT, ORANGE]
    ax.bar(np.arange(6), vals, color=cols, width=0.58)
    for i, vv in enumerate(vals):
        ax.text(i, vv + 0.25, f"{vv:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(np.arange(6)); ax.set_xticklabels(labs, fontsize=8.8)
    ax.set_ylim(0, max(vals) * 1.18); ax.set_ylabel("距離1→0.5 で延びる割合（%）")
    ax.set_title("延びる割合は、始めの距離が短いほど大きい")
    save(fig, "a2504_pct_variants.png", SRC + "。左の5本は真後ろから追う1本の道、右は共通の場の1,000通り")

    # ---- 図3：1,000通りの延びた秒数 ----
    fig, ax = plt.subplots(figsize=(8, 4.0))
    bins = np.arange(-0.025, 1.076, 0.05)
    ax.hist([d[F["kind"] == k] for k in range(3)], bins=bins, stacked=True, color=[BLUE, ORANGE, GREEN],
            label=list(KINDS), edgecolor="white", linewidth=0.5)
    ax.axvline(m["diff_s"], color=INK, lw=1.2, ls="--")
    ax.text(m["diff_s"] - 0.05, ax.get_ylim()[1] * 0.75, f"真後ろから追う道\n{m['diff_s']:.2f}秒", fontsize=8.5,
            ha="right", va="top")
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("距離1→0.5 で延びた秒数（道ごと）"); ax.set_ylabel("道の数（1,000本のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1,000通りでは、延びた秒数が真後ろの1秒より短い道が多い")
    save(fig, "a2504_field_diff_hist.png", SRC + "。速さの比1.5・曲がり放題・相手の方を向く")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
