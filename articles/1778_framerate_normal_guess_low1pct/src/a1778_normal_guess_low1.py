"""1778 描く時間の平均と標準偏差から正規分布と見て下位1%のコマ数を見込むと、本当の下位1%をどれだけ高く見るのか？
（画面のコマ数）

企画82の共通の場（場の種1773）の1,000回の乱数（z・u・s）を使い、待たずに出す設定で60秒に描いた全コマの
描く時間の平均 μ と標準偏差 σ（n−1）から、長い1%の平均を μ＋2.6652σ と見込む。
この場面は場面の乱数を使わない（場面の種1778は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, frames_nowait, low1_fps, field_check, q_inv, FIELD_EXPECTED, MEDIANS, HEAVY_P,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN)

SRC = "出典：作成者が置いた架空のゲームの場面（企画82の共通の場、乱数 seed 1773）"
C = 2.6652            # 標準正規で上1%の平均：φ(2.3263)÷0.01（共通の場の値）

# 確かめの置き方：(名前, 区間ごとの中央値, 重い処理の割合)
VARIANTS = [("共通の場（6区間・重い処理0.5%）", MEDIANS, 0.005),
            ("6区間・重い処理なし", MEDIANS, 0.0),
            ("60秒とも13ms・重い処理0.5%", (13.0,) * 6, 0.005),
            ("60秒とも13ms・重い処理なし", (13.0,) * 6, 0.0),
            ("6区間・重い処理0.25%", MEDIANS, 0.0025),
            ("6区間・重い処理1%", MEDIANS, 0.01)]


def one(z, u, s, med, hp):
    st, en, d, sec, idx = frames_nowait(z, u, s, medians=med, heavy_p=hp)
    x = d / 1000.0                                  # ms
    mu, sd = x.mean(), x.std(ddof=1)
    guess = 1000.0 / (mu + C * sd)
    true = low1_fps(d)
    k = -(-len(d) // 100)
    order = np.argsort(-d, kind="stable")[:k]       # 同じ時間は描いた順に前
    heavy_share = float(np.mean(u[idx[order]] < hp)) if hp > 0 else 0.0
    return {"n": len(d), "mu_ms": mu, "sd_ms": sd, "guess": guess, "true": true, "top_mean_ms": x[order].mean(),
            "guess_top_ms": mu + C * sd, "heavy_share_top": heavy_share, "k": k}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    res = {v[0]: [] for v in VARIANTS}
    for z, u, s in iter_field():
        for name, med, hp in VARIANTS:
            res[name].append(one(z, u, s, med, hp))
    rows = []
    for name, med, hp in VARIANTS:
        g = np.array([r["guess"] for r in res[name]]); t = np.array([r["true"] for r in res[name]])
        ratio = g / t
        rows.append({"variant": name, "heavy_p": hp,
                     "mu_ms_mean": float(np.mean([r["mu_ms"] for r in res[name]])),
                     "sd_ms_mean": float(np.mean([r["sd_ms"] for r in res[name]])),
                     "guess_top_ms_mean": float(np.mean([r["guess_top_ms"] for r in res[name]])),
                     "true_top_ms_mean": float(np.mean([r["top_mean_ms"] for r in res[name]])),
                     "guess_low1_mean": float(g.mean()), "true_low1_mean": float(t.mean()),
                     "ratio_mean": float(ratio.mean()), "ratio_of_means": float(g.mean() / t.mean()),
                     "over_pct_mean": float(100 * (ratio - 1).mean()),
                     "ratio_q10": float(q_inv(ratio, 0.1)), "ratio_q50": float(q_inv(ratio, 0.5)), "ratio_q90": float(q_inv(ratio, 0.9)),
                     "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
                     "runs_guess_higher": int((g > t).sum()),
                     "heavy_share_top_pct": float(100 * np.mean([r["heavy_share_top"] for r in res[name]]))})
    out["by_variant"] = rows
    main_name = VARIANTS[0][0]
    m = res[main_name]
    g = np.array([r["guess"] for r in m]); t = np.array([r["true"] for r in m])
    out["main"] = {"guess_q10": float(q_inv(g, 0.1)), "guess_q50": float(q_inv(g, 0.5)), "guess_q90": float(q_inv(g, 0.9)),
                   "true_q10": float(q_inv(t, 0.1)), "true_q50": float(q_inv(t, 0.5)), "true_q90": float(q_inv(t, 0.9)),
                   "guess_mean_first100": float(g[:100].mean()), "true_mean_first100": float(t[:100].mean())}
    out["main"]["k_mean"] = float(np.mean([r["k"] for r in m]))

    keys = list(rows[0].keys())
    with open(RES / "by_variant.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    with open(DATA / "runs_1000.csv", "w", encoding="utf-8") as f:
        f.write("run,n_frames,mu_ms,sd_ms,guess_low1,true_low1,guess_top_ms,true_top_ms,heavy_share_top\n")
        for i, r in enumerate(m):
            f.write(f"{i + 1},{r['n']},{r['mu_ms']:.6f},{r['sd_ms']:.6f},{r['guess']:.6f},{r['true']:.6f},"
                    f"{r['guess_top_ms']:.6f},{r['top_mean_ms']:.6f},{r['heavy_share_top']:.6f}\n")
    with open(RES / "a1778_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：見込みと本当（1,000回の平均）
    r0 = rows[0]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    v = [r0["guess_low1_mean"], r0["true_low1_mean"]]
    bars = ax.bar([0, 1], v, 0.55, color=[GRAY, BLUE])
    for b, x in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, x + 0.5, f"{x:.3f}", ha="center", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["平均と標準偏差からの見込み\n（正規分布と見る）", "本当の下位1%\n（長い1%のコマから数える）"])
    ax.set_ylabel("下位1%のコマ数（1,000回の平均）"); ax.set_ylim(0, max(v) * 1.2)
    ax.set_title("正規分布と見た見込みは、下位1%を高く見た")
    save(fig, "a1778_guess_vs_true.png", SRC)

    # 図2：1回ごとの見込みと本当
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.scatter(t, g, s=6, color=BLUE, alpha=0.5)
    lo = 0; hi = max(g.max(), t.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--")
    ax.text(hi * 0.62, hi * 0.55, "見込み＝本当", color=GRAY, fontsize=9)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel("本当の下位1%のコマ数"); ax.set_ylabel("正規分布と見た見込み")
    ax.set_title("1,000回の1回ずつ（どの回も見込みが上）" if r0["runs_guess_higher"] == 1000 else "1,000回の1回ずつ")
    save(fig, "a1778_scatter_runs.png", SRC)

    # 図3：置き方を変えた確かめ（見込み÷本当）
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ys = np.arange(len(rows))[::-1]
    vals = [x["ratio_mean"] for x in rows]
    bars = ax.barh(ys, vals, 0.6, color=[BLUE if x["heavy_p"] > 0 else GRAY for x in rows])
    for y, x in zip(ys, vals):
        ax.text(x + 0.02, y, f"{x:.3f}倍", va="center", fontsize=9)
    ax.axvline(1, color=ORANGE, lw=1, ls=":")
    ax.set_yticks(ys); ax.set_yticklabels([x["variant"] for x in rows], fontsize=9)
    ax.set_xlim(0, max(vals) * 1.2); ax.set_xlabel("見込み÷本当（1,000回の平均）")
    ax.set_title("重い処理が多いほど見込みは高く外れ、入らないと1倍に近い")
    save(fig, "a1778_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
