"""2416 通路の幅と物の寸法の許容差をそのまま足した最悪の余裕で決めると、本当に通る物を何%通らないと見るのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。基準の角（1.0m→1.4m、直角）、平らに回す。許容差1cm。
最悪の決め方＝L＋0.01 ≤ lmax(a−0.01, b−0.01, w＋0.01) なら通る。本当に通る＝共通の場の判定（L ≤ lmax(a, b, w)）。
数える量＝本当に通る物のうち、最悪の決め方で通らないとする物の割合。
確かめ：許容差0.5・2・3cm、通路だけ・物だけに許容差を取る、
場面7と同じ形の測り違い（−e〜＋e の一様を a・b・L・w に足す。種2416、各50回）で通らないとする割合との比べ。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, measure, field_check, FIELD_EXPECTED, A_IN, B_OUT, ERR,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2416
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画135の共通の場（乱数 seed 2409）"
R_SIM = 50


def worst(L, w, e, corr=True, obj=True):
    ec = e if corr else 0.0; eo = e if obj else 0.0
    return (L + eo) <= lmax(A_IN - ec, B_OUT - ec, w + eo)


def sim_false_fail(L, w, pf, e, R=R_SIM):
    """−e〜＋e の一様な測り違い（a→b→L→w の順、種2416）で、本当に通る物を通らないとする割合（R 回を合わせた割合）"""
    rng = np.random.default_rng(NO)
    # 軽くする書き方：±e の中でどう測り違えても判定の変わらない物は lmax を計算しない（境に 1e-6m の余裕。判定は全部を計算した場合と同じ）
    lo_b = lmax(A_IN - e, B_OUT - e, w + e); hi_b = lmax(A_IN + e, B_OUT + e, np.maximum(w - e, 0.0))
    sure_pass = (L + e) <= lo_b - 1e-6
    mid = ~(sure_pass | ((L - e) > hi_b + 1e-6))
    fn = 0; fp = 0; jp = 0
    for _ in range(R):
        a_ = measure(A_IN, rng, e); b_ = measure(B_OUT, rng, e)
        L_ = measure(L, rng, e); w_ = measure(w, rng, e)
        j = sure_pass.copy()
        j[mid] = L_[mid] <= lmax(a_, b_, w_[mid])
        fn += int((~j & pf).sum()); fp += int((j & ~pf).sum()); jp += int(j.sum())
    n = int(pf.sum())
    return {"R": R, "false_fail_mean": fn / R, "false_fail_pct_of_true_pass": fn / (n * R) * 100,
            "false_pass_mean": fp / R, "false_pass_pct_of_judged_pass": fp / jp * 100}


def check_full(L, w, pf, e=ERR, R=3):
    """全部の lmax を計算した書き方で、最初の R 回の本当に通る物を通らないとする数"""
    rng = np.random.default_rng(NO)
    out = []
    for _ in range(R):
        a_ = measure(A_IN, rng, e); b_ = measure(B_OUT, rng, e)
        L_ = measure(L, rng, e); w_ = measure(w, rng, e)
        out.append(int((~(L_ <= lmax(a_, b_, w_)) & pf).sum()))
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L, w, t = make_field()
    lm = lmax(A_IN, B_OUT, w)
    pf = L <= lm
    e = ERR
    jw = worst(L, w, e)
    rej = pf & ~jw
    lw = lmax(A_IN - e, B_OUT - e, w + e)
    margin = lm - (lw - e)          # 最悪の決め方が、本当の上限から差し引く長さ（物の幅で決まる）
    gap = lm - L                    # 本当の上限との差（本当に通る物は0以上）
    m = {"tol_m": e, "true_pass": int(pf.sum()), "worst_pass": int(jw.sum()), "rejected": int(rej.sum()),
         "rejected_pct": float(rej.sum() / pf.sum() * 100),
         "worst_pass_true_fail": int((jw & ~pf).sum()),
         "margin_cm_mean_true_pass_fit": float(margin[pf & (w + e <= min(A_IN, B_OUT) - e)].mean() * 100),
         "rejected_too_wide_n": int((rej & (w + e > min(A_IN, B_OUT) - e)).sum()),
         "true_pass_too_wide_n": int((pf & (w + e > min(A_IN, B_OUT) - e)).sum()),
         "margin_cm_q50_true_pass_fit": float(np.quantile(margin[pf & (w + e <= min(A_IN, B_OUT) - e)] * 100, 0.5, method="inverted_cdf")),
         "margin_cm_min_fit": float(margin[w + e <= min(A_IN, B_OUT) - e].min() * 100),
         "margin_cm_max_fit": float(margin[w + e <= min(A_IN, B_OUT) - e].max() * 100),
         "rejected_gap_cm_max": float(gap[rej].max() * 100),
         "rejected_gap_cm_max_fit": float(gap[rej & (w + e <= min(A_IN, B_OUT) - e)].max() * 100),
         "too_wide_w_min": float(w[w + e > min(A_IN, B_OUT) - e].min()), "rejected_gap_cm_mean": float(gap[rej].mean() * 100),
         "true_pass_gap_cm_q10": float(np.quantile(gap[pf] * 100, 0.1, method="inverted_cdf"))}
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # 確かめ：許容差と、取る所
    rob = []
    for tol in [0.005, 0.01, 0.02, 0.03]:
        row = {"tol_cm": tol * 100}
        for key, kw in [("both", {}), ("corr_only", {"obj": False}), ("obj_only", {"corr": False})]:
            j = worst(L, w, tol, **kw)
            row[f"rejected_{key}"] = int((pf & ~j).sum())
            row[f"rejected_pct_{key}"] = float((pf & ~j).sum() / pf.sum() * 100)
            row[f"wrong_pass_{key}"] = int((j & ~pf).sum())
        s = sim_false_fail(L, w, pf, tol)
        row["sim_R"] = s["R"]
        row["sim_false_fail_mean"] = s["false_fail_mean"]
        row["sim_false_fail_pct_of_true_pass"] = s["false_fail_pct_of_true_pass"]
        row["sim_false_pass_mean"] = s["false_pass_mean"]
        row["ratio_worst_over_sim"] = row["rejected_pct_both"] / s["false_fail_pct_of_true_pass"]
        rob.append(row)
        print("tol", tol, round(time.time() - t0, 1))
    out["by_tolerance"] = rob
    full3 = check_full(L, w, pf)
    fast3 = sim_false_fail(L, w, pf, ERR, R=1)["false_fail_mean"], sim_false_fail(L, w, pf, ERR, R=2)["false_fail_mean"] * 2, sim_false_fail(L, w, pf, ERR, R=3)["false_fail_mean"] * 3
    out["check_full_first3_false_fail_cum"] = {"full": list(np.cumsum(full3).tolist()), "fast": [float(x) for x in fast3],
                                              "equal": [float(x) for x in np.cumsum(full3)] == [float(x) for x in fast3]}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_tolerance.csv", rob)
    with open(DATA / "true_pass_gap.csv", "w", encoding="utf-8") as f:
        f.write("id,L,w,lmax,gap_cm,margin_cm,worst_rejected\n")
        for i in np.where(pf)[0]:
            f.write(f"B{i + 1:04d},{L[i]:.2f},{w[i]:.2f},{lm[i]:.6f},{gap[i] * 100:.4f},{margin[i] * 100:.4f},{int(rej[i])}\n")

    # 図1：本当に通る物の、上限までの余り
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins = np.arange(0, 41, 1.0)
    g = gap[pf] * 100
    ax.hist([g[rej[pf]], g[~rej[pf]]], bins=bins, stacked=True, color=[ORANGE, LIGHT],
            label=[f"最悪の決め方で通らないとする（{m['rejected']}個）", f"最悪の決め方でも通る（{m['worst_pass']:,}個）"])
    ax.set_xlim(0, 40); ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.set_xlabel("本当に通る物の、通れる長さの上限までの余り（cm、40cm まで表示）"); ax.set_ylabel("物の数（個、積み上げ）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title(f"余りが{m['margin_cm_min_fit']:.1f}〜{m['margin_cm_max_fit']:.1f}cm 未満の物と、幅{m['too_wide_w_min']:.2f}m 以上の{m['rejected_too_wide_n']}個を止める", fontsize=12)
    save(fig, f"a{NO}_gap_hist.png", SRC + "。基準の角（1.0m→1.4m、直角）、平らに回す。本当に通る1,760個。許容差1cm", y=-0.03)

    # 図2：許容差と、取る所
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = [r["tol_cm"] for r in rob]
    for key, lab, col, mk in [("both", "通路と物の両方", BLUE, "o"), ("corr_only", "通路だけ", GREEN, "s"), ("obj_only", "物だけ", ORANGE, "^")]:
        v = [r[f"rejected_pct_{key}"] for r in rob]
        ax.plot(x, v, marker=mk, color=col, label=lab)
        dy, va = {"both": (0, "center"), "corr_only": (-0.35, "top"), "obj_only": (0.35, "bottom")}[key]
        for xi, vi in zip(x, v):
            ax.text(xi + (0.06 if key == "both" else 0), vi + dy, f"{vi:.2f}%", fontsize=8, color=col, va=va,
                    ha="left" if key == "both" else "center")
    ax.set_xticks(x); ax.set_xlabel("許容差（cm）"); ax.set_ylabel("本当に通る物のうち通らないとする割合（%）")
    ax.set_ylim(0, None); ax.set_xlim(0, 3.6)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("許容差をどこに取るかで、通らないとする物の数が変わる", fontsize=12)
    save(fig, f"a{NO}_by_tolerance.png", SRC)

    # 図3：最悪の決め方と、一様な測り違いで実際に起きる割合
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xx = np.arange(len(rob))
    v1 = [r["rejected_pct_both"] for r in rob]; v2 = [r["sim_false_fail_pct_of_true_pass"] for r in rob]
    ax.bar(xx - 0.18, v1, 0.34, color=BLUE, label="最悪の決め方で通らないとする")
    ax.bar(xx + 0.18, v2, 0.34, color=GRAY, label=f"一様な測り違いで通らないとする（{R_SIM}回を合わせた割合）")
    for xi, a, b in zip(xx, v1, v2):
        ax.text(xi - 0.18, a + 0.3, f"{a:.2f}%", ha="center", fontsize=8.5)
        ax.text(xi + 0.18, b + 0.3, f"{b:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([f"±{r['tol_cm']:g}cm" for r in rob])
    ax.set_xlabel("許容差（測り違いの幅）"); ax.set_ylabel("本当に通る物のうちの割合（%）")
    ax.set_ylim(0, max(v1) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("最悪を足し合わせた決め方は、一様な測り違いで起きる数より多く止める", fontsize=12)
    save(fig, f"a{NO}_worst_vs_sim.png", SRC + f"、測り違いの乱数 seed {NO}")
    print("done", round(time.time() - t0, 1))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


if __name__ == "__main__":
    main()
