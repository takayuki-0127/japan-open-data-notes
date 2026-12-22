"""2709 待ち時間20秒の技で待ち時間を50%縮めると、使える回数は1.5倍なのか、2倍なのか？（技の待ち時間）

企画160の共通の場（場の種2709）の100,000回の戦いの長さを使う。技3（待ち時間20秒）を1つだけ見て、
待ち時間を50%縮めた（20秒→10秒）ときの使える回数の比を、戦いごとと100,000回の平均どうしで数える。
この場面は新しい乱数を使わない。場の作り直しの種は 270901〜270905。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, uses_alone, reduced_ms, field_check, FIELD_EXPECTED, CD_MS, SKILLS, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2709
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の技に待ち時間があるゲーム、共通の場の乱数 seed 2709"
CD3 = 20000
HALF = 0.5                                   # 残る割合（50% 縮める）
GRID = np.arange(300, 3001, dtype=np.int64) * 100   # 30.0〜300.0秒の0.1秒刻み（2,701通り、同じ重み）
L_FIX_S = [30, 45, 60, 90, 120, 180, 240, 300]


def compare(L, cd):
    """待ち時間 cd を50%縮める前と後の、1つの技だけの使える回数"""
    a0 = uses_alone(L, cd)
    a1 = uses_alone(L, reduced_ms(cd, HALF))
    rat = a1 / a0
    return a0, a1, rat


def summ(L, cd):
    a0, a1, rat = compare(L, cd)
    return {"cd_ms": int(cd), "cd_half_ms": int(reduced_ms(cd, HALF)),
            "formula_ratio_per_sec": float(cd / reduced_ms(cd, HALF)),
            "mean_before": float(a0.mean()), "mean_after": float(a1.mean()),
            "ratio_of_means": float(a1.mean() / a0.mean()),
            "ratio_mean": float(rat.mean()), "ratio_min": float(rat.min()), "ratio_max": float(rat.max()),
            "ratio_q10": float(q_inv(rat, 0.1)), "ratio_q50": float(q_inv(rat, 0.5)), "ratio_q90": float(q_inv(rat, 0.9)),
            "share_ratio2_pct": float((rat == 2).mean() * 100), "share_le15_pct": float((rat <= 1.5).mean() * 100),
            "share_lt19_pct": float((rat < 1.9).mean() * 100)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    L = F["L_ms"]

    # ---- 主な値：技3（20秒→10秒） ----
    main_ = summ(L, CD3)
    a0, a1, rat = compare(L, CD3)
    fixed = []
    for s in L_FIX_S:
        n0 = int(uses_alone(s * 1000, CD3)); n1 = int(uses_alone(s * 1000, reduced_ms(CD3, HALF)))
        fixed.append({"L_s": s, "uses_before": n0, "uses_after": n1, "ratio": n1 / n0})
    main_["fixed_L"] = fixed
    # 回数の比ごとの戦いの割合（図3のもと）
    vals, cnts = np.unique(np.round(rat, 6), return_counts=True)
    main_["ratio_dist"] = [{"ratio": float(v), "share_pct": float(c / len(rat) * 100)} for v, c in zip(vals, cnts)]
    # 縮める前の回数ごとの比の平均（短い戦いほど1.5倍に寄る）
    by_n0 = []
    for n in np.unique(a0):
        m = a0 == n
        by_n0.append({"uses_before": int(n), "L_from_s": float(L[m].min() / 1000), "L_to_s": float(L[m].max() / 1000),
                      "share_pct": float(m.mean() * 100), "ratio_mean": float(rat[m].mean()),
                      "share_ratio2_pct": float((rat[m] == 2).mean() * 100)})
    main_["by_uses_before"] = by_n0
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：技1〜技4 ----
    by_skill = []
    for name, c in zip(SKILLS, CD_MS):
        s = summ(L, int(c)); s["skill"] = name
        by_skill.append(s)
    out["by_skill"] = by_skill

    # ---- 確かめ2：長さを一様30〜300秒（0.1秒刻みの2,701通りを同じ重み） ----
    uni = []
    for name, c in zip(SKILLS, CD_MS):
        s = summ(GRID, int(c)); s["skill"] = name
        uni.append(s)
    out["uniform_length"] = uni

    # ---- 確かめ3：場の作り直し（技3） ----
    ref = []
    for k in range(1, 6):
        Lk = make_field(seed=NO * 100 + k)["L_ms"]
        s = summ(Lk, CD3); s["seed"] = NO * 100 + k; s["L_mean_s"] = float(Lk.mean() / 1000)
        ref.append(s)
    out["refield"] = ref
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["skill", "cd_ms", "cd_half_ms", "formula_ratio_per_sec", "mean_before", "mean_after", "ratio_of_means",
            "ratio_mean", "ratio_min", "ratio_max", "share_ratio2_pct", "share_le15_pct"]
    wcsv(RES / "by_skill.csv", [{k: s[k] for k in keys} for s in by_skill])
    wcsv(RES / "uniform_length.csv", [{k: s[k] for k in keys} for s in uni])
    wcsv(RES / "refield.csv", [{k: s[k] for k in ["seed", "L_mean_s", "mean_before", "mean_after", "ratio_of_means",
                                                    "ratio_mean", "share_ratio2_pct", "share_le15_pct"]} for s in ref])
    wcsv(RES / "by_uses_before.csv", by_n0)
    g0 = uses_alone(GRID, CD3); g1 = uses_alone(GRID, reduced_ms(CD3, HALF))
    with open(DATA / "ratio_by_length.csv", "w", encoding="utf-8") as f:
        f.write("L_s,uses_before,uses_after,ratio\n")
        for x, p, q in zip(GRID, g0, g1):
            f.write(f"{x / 1000:.1f},{p},{q},{q / p:.6f}\n")

    # ---- 図1：戦いの長さごとの回数の比 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.plot(GRID / 1000, g1 / g0, color=BLUE, lw=1.2, drawstyle="steps-post", label="戦いの回数の比（縮めた後÷前）")
    ax.axhline(2.0, color=ORANGE, lw=1.4, ls="--", label="1秒あたりの比 2倍（式どおり）")
    ax.axhline(1.5, color=GRAY, lw=1.0, ls=":", label="1.5倍")
    ax.set_xlim(30, 300); ax.set_ylim(1.3, 2.1)
    ax.set_xlabel("戦いの長さ（秒）"); ax.set_ylabel("使える回数の比（倍）")
    ax.set_title("技3（待ち時間20秒→10秒）：戦いの長さごとの回数の比")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    save(fig, f"a{NO}_ratio_by_length.png", SRC + "。0.1秒刻みの長さ")

    # ---- 図2：技ごとの平均どうしの比 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x = np.arange(4)
    v1 = [s["ratio_of_means"] for s in by_skill]; v2 = [s["ratio_mean"] for s in by_skill]
    ax.bar(x - 0.18, v1, width=0.36, color=BLUE, label="100,000回の平均どうしの比")
    ax.bar(x + 0.18, v2, width=0.36, color=LIGHT, label="戦いごとの比の平均")
    for i in range(4):
        ax.text(x[i] - 0.18, v1[i] - 0.12, f"{v1[i]:.3f}", ha="center", fontsize=8.5, color="white")
        ax.text(x[i] + 0.18, v2[i] - 0.12, f"{v2[i]:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(2.0, color=ORANGE, lw=1.2, ls="--", label="2倍（式どおり）")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}\n（{int(c) // 1000}秒→{int(c) // 2000 if c % 2000 == 0 else c / 2000}秒）" for n, c in zip(SKILLS, CD_MS)], fontsize=9)
    ax.set_ylim(0, 2.4); ax.set_ylabel("使える回数の比（倍）")
    ax.set_title("待ち時間を50%縮めたときの回数の比（技ごと）")
    ax.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, f"a{NO}_ratio_by_skill.png", SRC)

    # ---- 図3：回数の比ごとの戦いの割合 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    dist = main_["ratio_dist"]
    xs = np.arange(len(dist)); ys = [r["share_pct"] for r in dist]
    labs = []
    for r in dist:
        v = r["ratio"]
        k = int(round(1 / (2 - v))) if v < 2 else None
        labs.append(f"{v:.3f}\n({k}→{2 * k - 1})" if k else "2.000")
    ax.bar(xs, ys, color=[ORANGE if r["ratio"] == 2 else BLUE for r in dist], width=0.7)
    for x_, y_ in zip(xs, ys):
        ax.text(x_, y_ + 0.8, f"{y_:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=7.2)
    ax.set_ylim(0, max(ys) * 1.15)
    ax.set_xlabel("戦いごとの回数の比（下は縮める前→後の回数）"); ax.set_ylabel("戦いの割合（%）")
    ax.set_title("技3（20秒→10秒）：100,000回の戦いの回数の比の分かれ方")
    save(fig, f"a{NO}_ratio_dist.png", SRC)
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
