"""2293 誤りと思う確からしさが7割を超えたときだけ求めると、覆る割合と直る判定の数はどう入れかわるのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン＝90,000試合）に、見直しを求める線 q≥θ を当てる。
既定 θ=0.5 と θ=0.7 を比べ、θ を0.30〜0.90 で0.05刻みに並べる（記事では0.1刻みを表にする）。
ほかの決まりは既定のまま（1試合1チーム2回まで・当たっても外れても1減る・見直す人1人）。
確かめ：上限1回・3回、場の種 229301〜229305（200シーズンずつ）。この場面は場面の乱数を使わない。
"""
import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, field_check, FIELD_EXPECTED, BELIEF_B0, BELIEF_SD, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2293
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画125の共通の場（場の種2289、1,000シーズン）"
THETAS = [round(0.30 + 0.05 * i, 2) for i in range(13)]   # 0.30〜0.90
KEYS = ("games", "err", "chal", "over", "fixed", "bad", "chal_wrong", "not_wanted", "no_left", "misread",
        "correct_calls", "correct_q_hi")


def counts(F, R, theta):
    W = F["wrong"]; hi = F["q"] >= theta
    return dict(games=W.shape[0], err=int(W.sum()), chal=int(R["chal"].sum()), over=int(R["over"].sum()),
                fixed=int((R["over"] & W).sum()), bad=int((R["over"] & ~W).sum()),
                chal_wrong=int((R["chal"] & W).sum()), not_wanted=int((W & ~hi).sum()),
                no_left=int((W & hi & ~R["chal"]).sum()), misread=int((R["chal"] & W & ~R["over"]).sum()),
                correct_calls=int((~W).sum()), correct_q_hi=int((~W & hi).sum()))


def add(acc, c):
    for k in KEYS:
        acc[k] = acc.get(k, 0) + c[k]


def finish(acc):
    n = acc["games"]
    d = {k: acc[k] for k in KEYS}
    d.update(mean_err=acc["err"] / n, mean_chal=acc["chal"] / n, mean_over=acc["over"] / n,
             mean_fixed=acc["fixed"] / n, mean_bad=acc["bad"] / n, mean_chal_wrong=acc["chal_wrong"] / n,
             mean_not_wanted=acc["not_wanted"] / n, mean_no_left=acc["no_left"] / n, mean_misread=acc["misread"] / n,
             over_rate=acc["over"] / acc["chal"], chal_wrong_rate=acc["chal_wrong"] / acc["chal"],
             fixed_share=acc["fixed"] / acc["err"], correct_q_hi_rate=acc["correct_q_hi"] / acc["correct_calls"])
    return d


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def formula_correct_q_hi(theta):
    """正しい判定（W=0）に q≥θ が出る割合（式）：1−Φ((logit θ − b0)/sd)"""
    return 1.0 - phi((math.log(theta / (1 - theta)) - BELIEF_B0) / BELIEF_SD)


def run(seed, seasons, rules):
    acc = {name: {} for name in rules}
    for F in iter_field(seed=seed, seasons=seasons):
        for name, kw in rules.items():
            R = review(F, **kw)
            add(acc[name], counts(F, R, kw.get("threshold", 0.5)))
        del F
    return {name: finish(a) for name, a in acc.items()}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rules = {f"th{th:.2f}": dict(threshold=th) for th in THETAS}
    for lim in (1, 3):
        for th in (0.5, 0.7):
            rules[f"lim{lim}_th{th:.2f}"] = dict(limit=lim, threshold=th)
    res = run(2289, 1000, rules)
    grid = [dict(theta=th, **res[f"th{th:.2f}"], formula_correct_q_hi_rate=formula_correct_q_hi(th)) for th in THETAS]
    best = max(grid, key=lambda r: r["mean_fixed"])
    m5, m7 = res["th0.50"], res["th0.70"]
    out["main"] = {
        "unit": "1試合あたり（両チーム合わせて）。割合は数の合計÷数の合計",
        "theta_0.5": m5, "theta_0.7": m7,
        "diff_0.7_minus_0.5": {k: m7[k] - m5[k] for k in ("over_rate", "mean_fixed", "mean_chal", "mean_bad",
                                                          "mean_not_wanted", "mean_no_left", "mean_misread")},
        "formula_correct_q_hi_rate": {"0.5": formula_correct_q_hi(0.5), "0.7": formula_correct_q_hi(0.7)},
        "best_theta_by_fixed": {"theta": best["theta"], "mean_fixed": best["mean_fixed"], "over_rate": best["over_rate"]},
        "grid": grid,
    }
    out["robust_limit"] = {k: res[k] for k in rules if k.startswith("lim")}

    seeds = []
    srules = {f"th{th:.2f}": dict(threshold=th) for th in THETAS}
    for k in range(1, 6):
        sd = NO * 100 + k
        r = run(sd, 200, srules)
        b = max(THETAS, key=lambda th: r[f"th{th:.2f}"]["mean_fixed"])
        seeds.append({"seed": sd, "seasons": 200,
                      "over_rate_0.5": r["th0.50"]["over_rate"], "over_rate_0.7": r["th0.70"]["over_rate"],
                      "mean_fixed_0.5": r["th0.50"]["mean_fixed"], "mean_fixed_0.7": r["th0.70"]["mean_fixed"],
                      "mean_chal_0.5": r["th0.50"]["mean_chal"], "mean_chal_0.7": r["th0.70"]["mean_chal"],
                      "best_theta": b, "best_mean_fixed": r[f"th{b:.2f}"]["mean_fixed"],
                      "mean_fixed_0.8": r["th0.80"]["mean_fixed"]})
    out["robust_seeds"] = seeds

    # ---- csv ----
    cols = ["theta", "mean_err", "mean_chal", "mean_over", "over_rate", "chal_wrong_rate", "mean_fixed", "mean_bad",
            "mean_not_wanted", "mean_no_left", "mean_misread", "correct_q_hi_rate", "formula_correct_q_hi_rate"]
    with open(DATA / "threshold_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in grid:
            w.writerow([r[c] for c in cols])
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["case", "theta", "over_rate", "mean_fixed", "mean_chal", "mean_bad"])
        for lim in (1, 3):
            for th in (0.5, 0.7):
                r = res[f"lim{lim}_th{th:.2f}"]
                w.writerow([f"limit{lim}", th, r["over_rate"], r["mean_fixed"], r["mean_chal"], r["mean_bad"]])
        for s in seeds:
            for th in ("0.5", "0.7"):
                w.writerow([f"seed{s['seed']}", th, s[f"over_rate_{th}"], s[f"mean_fixed_{th}"], s[f"mean_chal_{th}"], ""])

    # ---- 図1：線と覆る割合・直った誤り ----
    th = np.array(THETAS)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(th, [100 * r["over_rate"] for r in grid], "o-", color=BLUE)
    for x in (0.5, 0.7):
        r = res[f"th{x:.2f}"]
        ax[0].annotate(f"{100 * r['over_rate']:.2f}%", (x, 100 * r["over_rate"]), textcoords="offset points",
                       xytext=(8, -14), fontsize=9, color=INK)
    ax[0].set_ylim(0, 100); ax[0].set_xlabel("求める線（誤りと思う確からしさ q がこの値以上で求める）")
    ax[0].set_ylabel("求めたうち覆った割合（%）"); ax[0].set_title("覆る割合は線を上げるほど上がる")
    ax[1].plot(th, [r["mean_fixed"] for r in grid], "o-", color=ORANGE, label="正しく直った誤り")
    ax[1].plot(th, [r["mean_chal"] for r in grid], "s--", color=GRAY, label="求めた数")
    ax[1].axvline(best["theta"], color=LIGHT, lw=1)
    ax[1].annotate(f"最多 {best['mean_fixed']:.4f}回（線{best['theta']:.2f}）", (best["theta"], best["mean_fixed"]),
                   textcoords="offset points", xytext=(6, 10), fontsize=9, color=INK)
    ax[1].set_ylim(0, None); ax[1].set_xlabel("求める線")
    ax[1].set_ylabel("1試合あたり（両チーム合わせて）の回数"); ax[1].set_title("直る数は途中で頭打ちになり減る")
    ax[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, f"a{NO}_threshold_rate_and_fixed.png", SRC)

    # ---- 図2：誤りの行き先の内わけ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    parts = [("mean_fixed", "正しく直った", ORANGE), ("mean_misread", "求めたが読み違えた", GREEN),
             ("mean_no_left", "求めたかったが回数切れ", BLUE), ("mean_not_wanted", "q が線より下で求めず", LIGHT)]
    bottom = np.zeros(len(th))
    for key, lab, col in parts:
        val = np.array([r[key] for r in grid])
        ax.bar(th, val, width=0.04, bottom=bottom, color=col, label=lab)
        bottom += val
    ax.set_xlabel("求める線"); ax.set_ylabel("1試合あたりの審判の誤り（回）")
    ax.set_title("審判の誤り（1試合約4.8回）がどこへ行ったか")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2); ax.set_ylim(0, 6.2)
    fig.tight_layout()
    save(fig, f"a{NO}_error_breakdown.png", SRC)

    # ---- 図3：正しい判定を覆した数と、正しい判定に q≥線 が出る割合 ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(th, [r["mean_bad"] for r in grid], "o-", color=GREEN)
    ax[0].set_ylim(0, None); ax[0].set_xlabel("求める線"); ax[0].set_ylabel("1試合あたりの回数")
    ax[0].set_title("正しい判定を覆した数")
    ax[1].plot(th, [100 * r["correct_q_hi_rate"] for r in grid], "o", color=BLUE, label="数えた値")
    ax[1].plot(th, [100 * r["formula_correct_q_hi_rate"] for r in grid], "-", color=GRAY, label="式")
    ax[1].set_ylim(0, None); ax[1].set_xlabel("求める線"); ax[1].set_ylabel("正しい判定のうち q≥線 の割合（%）")
    ax[1].set_title("正しい判定でも誤りと思う割合"); ax[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, f"a{NO}_bad_and_false_belief.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["main"]["diff_0.7_minus_0.5"], ensure_ascii=False))
    print(f"{time.time() - t0:.1f}秒")


if __name__ == "__main__":
    main()
