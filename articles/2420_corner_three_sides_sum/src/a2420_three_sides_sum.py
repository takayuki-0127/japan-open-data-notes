"""2420 運べる箱の上限を長さ・幅・厚さの合計で決めると、本当に通る箱と通らない箱は何%入れかわるのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。基準の角（1.0m → 1.4m、直角）、平らに回す。本当に通る＝共通の場の判定（L ≤ lmax(1, 1.4, w)）。
合計の決め方＝L＋w＋t ≤ S なら通す。S は「合計の決め方で通す数が、本当に通る数（1,760個）にいちばん近い1cm 刻みの値」
（同じ近さなら小さい方）。数える量＝（合計で通すが本当は通らない数＋合計で止めるが本当は通る数）÷5,000。
確かめに、入れかわりが最も少ない S、傾けてよい場合を本当とする、長さと幅だけの合計。
合計は cm に丸めた寸法の和なので、cm の整数で数える。この場面は場面の乱数を使わない（場面の種2420は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, pass_tilt, field_check, FIELD_EXPECTED, A_IN, B_OUT,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2420）。企画135の共通の場、乱数 seed 2409"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def sweep(scm, truth):
    """1cm 刻みの S（cm）ごとに、通す数と入れかわりを数える"""
    grid = np.arange(scm.min() - 1, scm.max() + 1)
    order = np.sort(scm)
    n_pass = np.searchsorted(order, grid, side="right")
    tp_sorted = np.sort(scm[truth])
    n_tp = np.searchsorted(tp_sorted, grid, side="right")       # 通す かつ 本当に通る
    fp = n_pass - n_tp                                          # 通すが本当は通らない
    fn = truth.sum() - n_tp                                     # 止めるが本当は通る
    return grid, n_pass, fp, fn


def evaluate(scm, truth, name):
    n = len(scm)
    k = int(truth.sum())
    grid, n_pass, fp, fn = sweep(scm, truth)
    d = np.abs(n_pass - k)
    i = int(np.argmin(d))                                       # 同じ近さなら小さい S（argmin は最初）
    sw = fp + fn
    j = int(np.argmin(sw))
    return {
        "variant": name, "true_pass": k,
        "S_match_m": float(grid[i] / 100), "rule_pass": int(n_pass[i]), "false_pass": int(fp[i]), "false_stop": int(fn[i]),
        "swap_n": int(sw[i]), "swap_pct": float(100 * sw[i] / n),
        "false_pass_pct_of_rule_pass": float(100 * fp[i] / n_pass[i]), "false_stop_pct_of_true_pass": float(100 * fn[i] / k),
        "S_min_swap_m": float(grid[j] / 100), "min_swap_rule_pass": int(n_pass[j]), "min_swap_false_pass": int(fp[j]),
        "min_swap_false_stop": int(fn[j]), "min_swap_n": int(sw[j]), "min_swap_pct": float(100 * sw[j] / n),
    }, (grid, n_pass, fp, fn)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L, w, t = make_field()
    Lc, wc, tc = (np.rint(x * 100).astype(int) for x in (L, w, t))
    s3 = Lc + wc + tc
    s2 = Lc + wc
    pf = L <= lmax(A_IN, B_OUT, w)
    pt = pass_tilt(L, w, t)

    main, cur = evaluate(s3, pf, "長さ・幅・厚さの合計（本当＝平らに回す）")
    # 入れかわった箱の中身（主な S で）
    S = int(round(main["S_match_m"] * 100))
    rp = s3 <= S
    fpm = rp & ~pf; fnm = ~rp & pf
    main["mean_t_false_pass"] = float(t[fpm].mean()); main["mean_t_false_stop"] = float(t[fnm].mean())
    main["mean_t_all"] = float(t.mean())
    main["mean_w_false_pass"] = float(w[fpm].mean()); main["mean_w_false_stop"] = float(w[fnm].mean())
    main["mean_L_false_pass"] = float(L[fpm].mean()); main["mean_L_false_stop"] = float(L[fnm].mean())
    main["corr_t_with_pass"] = float(np.corrcoef(t, pf.astype(float))[0, 1])
    out["main"] = main
    print("main", round(time.time() - t0, 2))

    rob = [main]
    r2, cur_tilt = evaluate(s3, pt, "長さ・幅・厚さの合計（本当＝傾けてよい）")
    rob.append(r2)
    r3, cur_lw = evaluate(s2, pf, "長さと幅だけの合計（本当＝平らに回す）")
    rob.append(r3)
    out["robust"] = rob
    sec = round(time.time() - t0, 2)

    # ---- 書き出し ----
    with open(RES / "a2420_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", [{k: r[k] for k in rob[1]} for r in rob])
    g, npass, fp, fn = cur
    sel = (g >= 200) & (g <= 500)
    wcsv(RES / "sweep_S.csv", [{"S_m": float(a / 100), "rule_pass": int(b), "false_pass": int(c), "false_stop": int(d),
                                "swap": int(c + d)} for a, b, c, d in zip(g[sel], npass[sel], fp[sel], fn[sel])])
    with open(DATA / "objects_sum.csv", "w", encoding="utf-8") as f:
        f.write("id,L,w,t,sum_cm,true_pass_flat,rule_pass_S311\n")
        for i in range(len(L)):
            f.write(f"B{i + 1:04d},{L[i]:.2f},{w[i]:.2f},{t[i]:.2f},{s3[i]},{int(pf[i])},{int(rp[i])}\n")

    # ---- 図1：合計と本当の判定 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    jit = ((np.arange(len(L)) * 0.6180339887) % 1.0 - 0.5) * 0.7  # 点を重ねないための縦のずらし（決まった並び、乱数ではない）
    yv = np.where(pf, 1.0, 0.0) + jit
    cols = np.where(fpm, ORANGE, np.where(fnm, BLUE, GRAY))
    ax.scatter(s3 / 100, yv, s=3, c=cols, alpha=0.7)
    ax.axvline(S / 100, color=INK, lw=1, ls="--")
    ax.text(S / 100 + 0.03, 1.55, f"S＝{S / 100:.2f}m", fontsize=9)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["本当は\n通らない", "本当に\n通る"])
    ax.set_ylim(-0.6, 1.75)
    ax.set_xlabel("長さ・幅・厚さの合計（m）")
    ax.scatter([], [], s=12, color=ORANGE, label=f"合計で通すが本当は通らない（{main['false_pass']}個）")
    ax.scatter([], [], s=12, color=BLUE, label=f"合計で止めるが本当は通る（{main['false_stop']}個）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("合計で線を引くと、線の両側に本当の判定とずれる箱が出る")
    save(fig, "a2420_sum_vs_true.png", SRC + "。縦の位置は点を重ねないためにずらしただけで、意味はない")

    # ---- 図2：S ごとの入れかわり ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    gs = g[sel] / 100
    ax.plot(gs, fp[sel], color=ORANGE, lw=1.6, label="通すが本当は通らない")
    ax.plot(gs, fn[sel], color=BLUE, lw=1.6, label="止めるが本当は通る")
    ax.plot(gs, (fp + fn)[sel], color=INK, lw=2, label="入れかわりの合計")
    for xv, lab, xy in [(main["S_match_m"], f"{main['S_match_m']:.2f}m：{main['swap_n']}個（通す数を本当に合わせた S）", (2.05, 120)),
                        (main["S_min_swap_m"], f"{main['S_min_swap_m']:.2f}m：{main['min_swap_n']}個（最少）", (3.7, 150))]:
        yy = (fp + fn)[g == int(round(xv * 100))][0]
        ax.plot([xv], [yy], "o", color=INK, ms=4)
        ax.annotate(lab, (xv, yy), xy, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_ylim(0, None); ax.set_xlim(2.0, 4.6)
    ax.set_xlabel("合計の上限 S（m）"); ax.set_ylabel("箱の数（5,000個のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title(f"どの S を選んでも、入れかわりは最も少なくて{main['min_swap_n']}個")
    save(fig, "a2420_swap_by_S.png", SRC + "。平らに回して通るかを本当とした")

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(rob))
    ax.bar(x - 0.18, [r["swap_pct"] for r in rob], width=0.34, color=ORANGE, label="通す数を本当に合わせた S")
    ax.bar(x + 0.18, [r["min_swap_pct"] for r in rob], width=0.34, color=BLUE, label="入れかわりが最も少ない S")
    for xi, r in zip(x, rob):
        ax.text(xi - 0.18, r["swap_pct"] + 0.3, f"{r['swap_pct']:.2f}%\nS＝{r['S_match_m']:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.18, r["min_swap_pct"] + 0.3, f"{r['min_swap_pct']:.2f}%\nS＝{r['S_min_swap_m']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([r["variant"].replace("（", "\n（") for r in rob], fontsize=8.5)
    ax.set_ylim(0, max(max(r["swap_pct"], r["min_swap_pct"]) for r in rob) * 1.35)
    ax.set_ylabel("入れかわる箱の割合（5,000個のうち、%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("決め方と「本当」の置き方を変えた確かめ")
    save(fig, "a2420_variants.png", SRC)
    print("done", sec)


if __name__ == "__main__":
    main()
