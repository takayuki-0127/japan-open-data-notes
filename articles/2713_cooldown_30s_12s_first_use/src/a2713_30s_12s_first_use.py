"""2713 戦いの長さ30秒で待ち時間12秒の技は、最初にすぐ使えると何回使え、「30÷12＝2.5回」の見込みとどれだけずれるのか？（技の待ち時間）

企画160の共通の場（場の種2709）。この場面だけの技（待ち時間12秒、動き1秒）を1つだけ見る（uses_alone）。
0秒に1回目、以後12秒ごとに使い、使った時刻が戦いの長さより前（t＜L）なら数える → ceil(L÷12秒)。
見込みは L÷12秒（小数のまま）。長さ30.0〜300.0秒の0.1秒刻み（2,701通り）と、共通の場の100,000回の長さで、回数−見込みを数える。
場面のくり返しの乱数は使わない（場面の種2713は使わない）。場の作り直しは seed 271301〜271305。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, uses_alone, naive_uses, field_check, FIELD_EXPECTED, round_half_up, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2713
CD = 12000                                   # この場面だけの技の待ち時間（ms）
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画160の共通の場（乱数 seed 2709）、待ち時間12秒の技を1つだけ見る"
GRID = np.arange(300, 3001, dtype=np.int64) * 100      # 30.0〜300.0秒の0.1秒刻み（ms）
R4 = lambda x: round_half_up(x, 4)


def rule_counts(L, cd=CD):
    """3つの数え方：すぐ使う・t＜L（主）、すぐ使う・t≦L、待ってから使う（最初の1回を数えない）"""
    L = np.asarray(L, dtype=np.int64)
    return {"first_lt": uses_alone(L, cd), "first_le": L // cd + 1, "wait": L // cd}


def gap_summary(L, cd=CD):
    L = np.asarray(L, dtype=np.int64)
    out = {}
    nv = naive_uses(L, cd)
    for k, c in rule_counts(L, cd).items():
        g = c - nv
        out[k] = {"uses_mean": R4(c.mean()), "gap_mean": R4(g.mean()), "gap_min": R4(g.min()), "gap_max": R4(g.max()),
                  "gap_pct_mean": R4((g / nv).mean() * 100), "gap_pct_max": R4((g / nv).max() * 100), "ratio_of_means_pct": R4((c.mean() / nv.mean() - 1) * 100),
                  "share_gap_zero_pct": R4((g == 0).mean() * 100)}
    out["naive_mean"] = R4(nv.mean())
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    L = F["L_ms"]

    # ---- 主：30秒の戦い ----
    L30 = np.array([30000])
    rc = rule_counts(L30)
    times = [int(t) for t in np.arange(0, 30000, CD)]
    out["main"] = {"L_s": 30.0, "cd_s": 12.0, "use_times_s": [t / 1000 for t in times],
                   "uses_first_lt": int(rc["first_lt"][0]), "uses_first_le": int(rc["first_le"][0]), "uses_wait": int(rc["wait"][0]),
                   "naive": 2.5, "gap_uses": R4(rc["first_lt"][0] - 2.5), "gap_pct_vs_naive": R4((rc["first_lt"][0] / 2.5 - 1) * 100),
                   "gap_wait_pct_vs_naive": R4((rc["wait"][0] / 2.5 - 1) * 100)}

    # ---- 0.1秒刻みの長さ（2,701通り） ----
    g = uses_alone(GRID, CD) - GRID / CD
    zero_L = GRID[g == 0]
    le_plus = GRID[rule_counts(GRID)["first_le"] != rule_counts(GRID)["first_lt"]]
    out["grid"] = gap_summary(GRID)
    out["grid"]["n_lengths"] = int(len(GRID))
    out["grid"]["L_gap_zero_s"] = [int(x // 1000) for x in zero_L]
    out["grid"]["L_le_differs_s"] = [int(x // 1000) for x in le_plus]
    out["grid"]["L_gap_max_s"] = [round_half_up(x / 1000, 1) for x in GRID[np.isclose(g, g.max())]]
    out["grid"]["L_gap_pct_max_s"] = round_half_up(GRID[np.argmax(g / (GRID / CD))] / 1000, 1)
    out["grid"]["n_gap_zero"] = int(len(zero_L))

    # ---- 共通の場の長さ（100,000回） ----
    gf = uses_alone(L, CD) - L / CD
    out["field"] = gap_summary(L)
    out["field"]["gap_q10_q50_q90"] = [R4(q_inv(gf, q)) for q in (0.1, 0.5, 0.9)]
    gp = gf / (L / CD) * 100
    out["field"]["gap_pct_q10_q50_q90"] = [R4(q_inv(gp, q)) for q in (0.1, 0.5, 0.9)]
    out["field"]["gap_pct_mean_L_under_60s"] = R4(gp[L < 60000].mean())
    out["field"]["gap_pct_mean_L_over_180s"] = R4(gp[L > 180000].mean())
    out["field"]["share_L_under_60s_pct"] = R4((L < 60000).mean() * 100)

    # ---- 確かめ：場の作り直し（seed 271301〜271305） ----
    rob = [{"variant": "共通の場（seed 2709）", "seed": 2709, "uses_mean": out["field"]["first_lt"]["uses_mean"],
            "naive_mean": out["field"]["naive_mean"], "gap_mean": out["field"]["first_lt"]["gap_mean"],
            "gap_pct_mean": out["field"]["first_lt"]["gap_pct_mean"], "ratio_of_means_pct": out["field"]["first_lt"]["ratio_of_means_pct"]}]
    for k in range(1, 6):
        s = NO * 100 + k
        Lk = make_field(seed=s)["L_ms"]
        gs = gap_summary(Lk)
        rob.append({"variant": f"作り直し seed {s}", "seed": s, "uses_mean": gs["first_lt"]["uses_mean"], "naive_mean": gs["naive_mean"],
                    "gap_mean": gs["first_lt"]["gap_mean"], "gap_pct_mean": gs["first_lt"]["gap_pct_mean"],
                    "ratio_of_means_pct": gs["first_lt"]["ratio_of_means_pct"]})
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rules = [("first_lt", "すぐ使う・t＜L（主）"), ("first_le", "すぐ使う・t≦L"), ("wait", "待ってから使う")]
    with open(RES / "rules.csv", "w", encoding="utf-8") as f:
        f.write("rule,lengths,uses_mean,naive_mean,gap_mean,gap_min,gap_max,gap_pct_mean,ratio_of_means_pct,share_gap_zero_pct\n")
        for where, src in [("grid_30_300_0.1s", out["grid"]), ("field_100000", out["field"])]:
            for k, name in rules:
                x = src[k]
                f.write(f"{name},{where},{x['uses_mean']},{src['naive_mean']},{x['gap_mean']},{x['gap_min']},{x['gap_max']},"
                        f"{x['gap_pct_mean']},{x['ratio_of_means_pct']},{x['share_gap_zero_pct']}\n")
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(str(x[k]) for k in ks) + "\n")
    rcg = rule_counts(GRID)
    with open(DATA / "grid_gap.csv", "w", encoding="utf-8") as f:
        f.write("L_s,uses,uses_le,uses_wait,naive,gap,gap_pct\n")
        for i, Lm in enumerate(GRID):
            nv = Lm / CD
            f.write(f"{Lm / 1000:.1f},{rcg['first_lt'][i]},{rcg['first_le'][i]},{rcg['wait'][i]},{nv:.6f},{g[i]:.6f},{g[i] / nv * 100:.6f}\n")
    edges = np.arange(0, 1.0001, 0.1)
    h, _ = np.histogram(gf, bins=edges)
    with open(DATA / "field_gap_hist.csv", "w", encoding="utf-8") as f:
        f.write("gap_from,gap_to,battles\n")
        for a, b, c in zip(edges[:-1], edges[1:], h):
            f.write(f"{a:.1f},{b:.1f},{c}\n")

    # ---- 図1：30〜120秒の回数と見込み ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    sub = GRID[GRID <= 120000]
    ax.step(sub / 1000, uses_alone(sub, CD), where="post", color=BLUE, lw=2, label="すぐ使う（0秒に1回目、t＜L）")
    ax.step(sub / 1000, sub // CD, where="post", color=GRAY, lw=1.4, ls="--", label="待ってから使う（最初の1回を数えない）")
    ax.plot(sub / 1000, sub / CD, color=ORANGE, lw=1.6, label="見込み：長さ÷12秒")
    ax.plot([30], [3], "o", color=BLUE, ms=7); ax.plot([30], [2.5], "o", color=ORANGE, ms=7)
    ax.annotate("30秒：3回（0・12・24秒）", (30, 3), (36, 6.3), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.annotate("見込み2.5回", (30, 2.5), (40, 1.2), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_xlim(28, 121); ax.set_ylim(0, 11)
    ax.set_xlabel("戦いの長さ（秒）"); ax.set_ylabel("使える回数")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("待ち時間12秒の技：最初にすぐ使えると、回数は見込みの線より上に出る")
    save(fig, f"a{NO}_uses_vs_length.png", SRC)

    # ---- 図2：0.1秒刻みの長さでのずれ ----
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True)
    axes[0].plot(GRID / 1000, g, color=BLUE, lw=0.8)
    axes[0].axhline(out["grid"]["first_lt"]["gap_mean"], color=ORANGE, lw=1.2, ls="--")
    axes[0].text(302, out["grid"]["first_lt"]["gap_mean"], f"平均{out['grid']['first_lt']['gap_mean']:.4f}回", fontsize=8.5, va="center", color=ORANGE)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("回数−見込み（回）")
    axes[0].set_title("ずれは0〜1回の間を行き来し、12秒の倍数の長さでだけ0になる")
    axes[1].plot(GRID / 1000, g / (GRID / CD) * 100, color=GREEN, lw=0.8)
    axes[1].set_ylim(0, None); axes[1].set_ylabel("見込みより多い割合（%）")
    axes[1].set_xlabel("戦いの長さ（秒、0.1秒刻み）")
    axes[1].set_xlim(30, 300)
    fig.tight_layout()
    save(fig, f"a{NO}_gap_grid.png", SRC + "。長さ30.0〜300.0秒の2,701通り")

    # ---- 図3：共通の場の100,000回でのずれの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.0))
    ax.bar(edges[:-1] + 0.05, h, width=0.085, color=LIGHT, edgecolor=BLUE)
    ax.axvline(out["field"]["first_lt"]["gap_mean"], color=ORANGE, ls="--", lw=1.3)
    ax.text(out["field"]["first_lt"]["gap_mean"] + 0.01, h.max() * 1.05, f"平均{out['field']['first_lt']['gap_mean']:.4f}回", color=ORANGE, fontsize=9)
    ax.set_xticks(edges); ax.set_xlim(0, 1); ax.set_ylim(0, h.max() * 1.15)
    ax.set_xlabel("回数−見込み（回、0.1回刻み）"); ax.set_ylabel("戦いの数（100,000回のうち）")
    ax.set_title("共通の場の長さ（30秒〜5分）では、ずれは0〜1回にほぼ平らに散る")
    save(fig, f"a{NO}_field_gap_hist.png", SRC)
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
