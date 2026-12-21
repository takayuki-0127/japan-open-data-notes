"""2559 試験5本の平均とばらつきから10mの糸の切れる力の下限を見込むと、本当の下から1%の値より何%高く見込むのか？（糸の強さ）

企画147の共通の場（場の種2553）。10cm の100万片から5本を復元抽出で選ぶ（default_rng(2559)、2,000回）。
下限の見込み＝5本の平均−2.326×標準偏差（ddof=1。左右対称の山の形なら下から1%にあたる倍率）。
本当＝10m の糸10,000本の切れる力の下から1%（q_inv）。「何%高いか」＝見込み÷本当−1 の、2,000回の中央値。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, q_inv, FIELD_EXPECTED, USE_LENGTH,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2559）。企画147の共通の場、乱数 seed 2553、試験の片を選ぶ乱数 seed 2559"
R = 2000
K = 2.326


def lows(x, k=K):
    return x.mean(axis=1) - k * x.std(axis=1, ddof=1)


def summ(low, true):
    r = (low / true - 1) * 100
    return {"low_median": float(np.median(low)), "low_mean": float(low.mean()),
            "low_q10": float(q_inv(low, 0.1)), "low_q90": float(q_inv(low, 0.9)),
            "pct_high_median": float(np.median(r)), "pct_high_mean": float(r.mean()),
            "pct_high_q10": float(q_inv(r, 0.1)), "pct_high_q90": float(q_inv(r, 0.9)),
            "share_above_true_pct": float((low > true).mean() * 100),
            "share_below_zero_pct": float((low < 0).mean() * 100)}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = F["S"]
    flat10 = pieces(S, 10).ravel().copy()
    flat1m = pieces(S, 100).ravel().copy()
    t10m = pieces(S, USE_LENGTH)[:, 0].copy()
    del F, S
    q01 = float(q_inv(t10m, 0.01))

    # ---- 主な比べ：5本（続けて同じ rng で30本） ----
    rng = np.random.default_rng(2559)
    x5 = flat10[rng.integers(0, flat10.size, (R, 5))]
    x30 = flat10[rng.integers(0, flat10.size, (R, 30))]
    l5, l30 = lows(x5), lows(x30)
    ref = {"true_10m_q01": q01, "true_10m_mean": float(t10m.mean()),
           "pieces_10cm_q01": float(q_inv(flat10, 0.01)), "pieces_10cm_mean": float(flat10.mean()),
           "pieces_10cm_sd": float(flat10.std()),
           "pieces_10cm_mean_minus_k_sd": float(flat10.mean() - K * flat10.std()),
           "pieces_10cm_q01_above_10m_q01_pct": float((q_inv(flat10, 0.01) / q01 - 1) * 100),
           "pieces_10cm_below_10m_q01_pct": float((flat10 <= q01).mean() * 100)}
    out["reference"] = ref
    out["main"] = {"n5": summ(l5, q01), "n30": summ(l30, q01)}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：倍率3（同じ選んだ片）、試験の長さ1m（default_rng(2559) を引き直す）、場を作り直す ----
    rob = [{"variant": "10cm・倍率2.326・5本（主な比べ）", **_row(out["main"]["n5"])},
           {"variant": "10cm・倍率2.326・30本", **_row(out["main"]["n30"])},
           {"variant": "10cm・倍率3・5本", **_row(summ(lows(x5, 3.0), q01))},
           {"variant": "10cm・倍率3・30本", **_row(summ(lows(x30, 3.0), q01))}]
    rng = np.random.default_rng(2559)
    y5 = flat1m[rng.integers(0, flat1m.size, (R, 5))]
    y30 = flat1m[rng.integers(0, flat1m.size, (R, 30))]
    out["robust_1m"] = {"n5": summ(lows(y5), q01), "n30": summ(lows(y30), q01),
                        "pieces_1m_q01": float(q_inv(flat1m, 0.01)), "pieces_1m_mean": float(flat1m.mean())}
    rob.append({"variant": "1m・倍率2.326・5本", **_row(out["robust_1m"]["n5"])})
    rob.append({"variant": "1m・倍率2.326・30本", **_row(out["robust_1m"]["n30"])})
    for k in range(1, 6):
        G = make_field(seed=2559 * 100 + k)
        f10 = pieces(G["S"], 10).ravel().copy(); gq = float(q_inv(pieces(G["S"], USE_LENGTH)[:, 0], 0.01))
        del G
        rng = np.random.default_rng(2559)
        z5 = f10[rng.integers(0, f10.size, (R, 5))]
        rob.append({"variant": f"場を作り直す seed {2559 * 100 + k}・10cm・5本", **_row(summ(lows(z5), gq))})
        del f10
        print("seed", k, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a2559_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "runs_lower_10cm.csv", "w", encoding="utf-8") as f:
        f.write("run,mean5,sd5,low5,low30\n")
        m5, s5 = x5.mean(axis=1), x5.std(axis=1, ddof=1)
        for i in range(R):
            f.write(f"{i + 1},{m5[i]:.6f},{s5[i]:.6f},{l5[i]:.6f},{l30[i]:.6f}\n")
    bins = np.arange(0, 131, 2.0)
    h10, _ = np.histogram(flat10, bins=bins); hm, _ = np.histogram(t10m, bins=bins)
    with open(DATA / "hist_10cm_10m.csv", "w", encoding="utf-8") as f:
        f.write("bin_from,bin_to,pieces_10cm_share_pct,threads_10m_share_pct\n")
        for i in range(len(h10)):
            f.write(f"{bins[i]:g},{bins[i + 1]:g},{h10[i] / flat10.size * 100:.6f},{hm[i] / t10m.size * 100:.6f}\n")

    # ---- 図1：2,000回の下限の見込み ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    b = np.arange(-120, 111, 2.0)
    ax.hist(l5, bins=b, color=LIGHT, label="5本で見込んだ下限")
    ax.hist(l30, bins=b, color=BLUE, alpha=0.85, label="30本で見込んだ下限")
    yl = ax.get_ylim()[1]
    ax.axvline(q01, color=ORANGE, lw=2)
    ax.text(q01 - 2, yl * 0.92, f"10m の本当の\n下から1% {q01:.3f}", color=ORANGE, fontsize=9, va="top", ha="right")
    ax.set_xlim(-120, 110)
    ax.set_xlabel("下限の見込み（平均−2.326×標準偏差、10cm の片）"); ax.set_ylabel("回の数（2,000回のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.75))
    ax.set_title("見込みの多くは、本当の下から1%より大きい")
    save(fig, "a2559_hist_lower.png", SRC + "。5本・30本とも10cm の100万片から復元抽出")

    # ---- 図2：10cm の片と10m の糸の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.bar(bins[:-1], h10 / flat10.size * 100, width=2, align="edge", color=BLUE, alpha=0.8, label="10cm の片（100万片）")
    ax.bar(bins[:-1], hm / t10m.size * 100, width=2, align="edge", color=ORANGE, alpha=0.75, label="10m の糸（10,000本）")
    ax.axvline(q01, color=ORANGE, lw=1.2, ls="--")
    ax.axvline(ref["pieces_10cm_q01"], color=BLUE, lw=1.2, ls="--")
    top = max(h10.max() / flat10.size, hm.max() / t10m.size) * 100 * 1.12
    ax.text(q01 - 1, top * 0.95, f"10m の下から1%\n{q01:.3f}", color=ORANGE, fontsize=8.5, va="top", ha="right")
    ax.text(ref["pieces_10cm_q01"] + 1, top * 0.75, f"10cm の下から1%\n{ref['pieces_10cm_q01']:.3f}", color=BLUE, fontsize=8.5, va="top")
    ax.set_xlim(0, 130); ax.set_ylim(0, top)
    ax.set_xlabel("切れる力"); ax.set_ylabel("割合（%、2刻み）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(0.72, 1.0))
    ax.set_title("試験した10cm と使う10m では、下の端の位置が違う")
    save(fig, "a2559_hist_10cm_10m.png", SRC)

    # ---- 図3：置き方ごとの何%高いか（中央値） ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    rows = rob[:6]
    labs = ["10cm\n5本", "10cm\n30本", "10cm・倍率3\n5本", "10cm・倍率3\n30本", "1m\n5本", "1m\n30本"]
    v = [r["pct_high_median"] for r in rows]
    cols = [BLUE, BLUE, LIGHT, LIGHT, GREEN, GREEN]
    ax.bar(np.arange(6), v, color=cols, width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 4 if vv >= 0 else vv - 4, f"{vv:.2f}%\n（{rows[i]['share_above_true_pct']:.2f}%）", ha="center",
                va="bottom" if vv >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(6)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(-75, max(v) * 1.25); ax.set_ylabel("本当の下から1%より何%高く見込むか（中央値）")
    ax.set_title("10cm の試験では高く、1m の試験では低く見込む（中央値）")
    save(fig, "a2559_variants.png", SRC + "。（）内は本当の値より高く見込んだ回の割合")
    print("done", round(time.time() - t0, 1))


def _row(s):
    return {"low_median": s["low_median"], "pct_high_median": s["pct_high_median"], "pct_high_mean": s["pct_high_mean"],
            "share_above_true_pct": s["share_above_true_pct"], "share_below_zero_pct": s["share_below_zero_pct"]}


if __name__ == "__main__":
    main()
