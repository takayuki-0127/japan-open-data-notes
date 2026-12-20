"""2370 1本ずつのずれは、5,000本の合計で打ち消し合うのか、同じ向きにたまるのか？（丸太の体積）

企画131の共通の場（場の種2361）の丸太5,000本に、5つの測り方を当てる。
 ①細い方の端 ②真ん中を楕円の向き phi の物差しで1方向 ③両端の太さの平均 ④細い方の端を2cm刻みで切り捨て ⑤真ん中（楕円なし）
1本ごとのずれの絶対値の平均と、5,000本の合計どうしのずれを並べ、打ち消しの度合い＝|合計のずれ|÷1本ごとの絶対値の平均を数える。
確かめ：②の物差しの向きを1,000回引き直す（場面の種2370、5,000個ずつ一様0〜180度）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, diam, true_volume, cyl_m3, caliper_width, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SCENE_SEED = 2370
N_REDRAW = 1000
SRC = "出典：作成者が置いた架空のデータ（記事2370）。丸太5,000本（企画131の共通の場、乱数 seed 2361）"
NAMES = ["①細い方の端", "②真ん中を1方向（楕円）", "③両端の平均", "④細い方の端を2cm切り捨て", "⑤真ん中"]
KEYS = ["small_end", "middle_one_dir_ellipse", "two_ends_mean", "small_end_floor2", "middle"]


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q05": float(q_inv(x, 0.05)), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "q95": float(q_inv(x, 0.95)), "min": float(x.min()), "max": float(x.max())}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}

    f = make_field()
    L, D0, t, r, e, phi = f["L"], f["D0"], f["t"], f["r"], f["e"], f["phi"]
    v = true_volume(D0, t, r, L)
    ds = D0 - t * L
    dm = diam(D0, t, r, L, L / 2.0)
    est = {
        "small_end": cyl_m3(ds, L),
        "middle_one_dir_ellipse": cyl_m3(caliper_width(dm, e, phi), L),
        "two_ends_mean": cyl_m3((D0 + ds) / 2.0, L),
        "small_end_floor2": cyl_m3(np.floor(ds / 2.0) * 2.0, L),
        "middle": cyl_m3(dm, L),
    }
    rows, devs = [], {}
    for k, nm in zip(KEYS, NAMES):
        d = (est[k] / v - 1) * 100
        devs[k] = d
        tot = (est[k].sum() / v.sum() - 1) * 100
        mabs = float(np.abs(d).mean())
        rows.append({"method": nm, "key": k, "per_log_abs_mean_pct": mabs, "per_log_mean_pct": float(d.mean()),
                     "per_log_q10_pct": float(q_inv(d, 0.1)), "per_log_q90_pct": float(q_inv(d, 0.9)),
                     "total_dev_pct": float(tot), "share_over_pct": float(100 * np.mean(d > 0)),
                     "cancel_ratio": float(abs(tot) / mabs)})
    out["main"] = {"methods": rows, "sum_true_m3": float(v.sum())}
    print("main", round(time.time() - t0, 1))

    # ②の中身：楕円の向きのぶれと、真ん中で測る分を分ける
    w_ratio = (caliper_width(dm, e, phi) / dm) ** 2
    out["main"]["middle_one_dir_parts"] = {
        "ellipse_factor_mean_pct": float((w_ratio.mean() - 1) * 100),
        "ellipse_factor_formula_mean_pct": float((((e + 1 / e) / 2).mean() - 1) * 100),
        "middle_total_dev_pct": rows[4]["total_dev_pct"],
    }

    # ---- 確かめ：②の向きを1,000回引き直す（場面の種2370） ----
    rng = np.random.default_rng(SCENE_SEED)
    tot_re, abs_re, over_re = np.empty(N_REDRAW), np.empty(N_REDRAW), np.empty(N_REDRAW)
    for i in range(N_REDRAW):
        ph = rng.uniform(0.0, 180.0, len(L))
        es = cyl_m3(caliper_width(dm, e, ph), L)
        d = (es / v - 1) * 100
        tot_re[i] = (es.sum() / v.sum() - 1) * 100
        abs_re[i] = np.abs(d).mean()
        over_re[i] = 100 * np.mean(d > 0)
    out["redraw_middle_one_dir"] = {"seed": SCENE_SEED, "n": N_REDRAW, "total_dev_pct": summ(tot_re),
                                    "per_log_abs_mean_pct": summ(abs_re), "share_over_pct": summ(over_re),
                                    "runs_total_positive_pct": float(100 * np.mean(tot_re > 0))}
    print("redraw", round(time.time() - t0, 1))

    # 1本ずつ足していった合計のずれの道のり（場の並び順）
    path = {}
    cv = np.cumsum(v)
    for k in KEYS:
        path[k] = (np.cumsum(est[k]) / cv - 1) * 100
    checkpoints = []
    for n in [10, 50, 100, 500, 1000, 5000]:
        checkpoints.append({"n_logs": n, **{k: float(path[k][n - 1]) for k in KEYS}})
    out["path_checkpoints"] = checkpoints

    # ---- 書き出し ----
    with open(RES / "a2370_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path_, rows_):
        with open(path_, "w", encoding="utf-8") as fo:
            ks = list(rows_[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows_:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "methods.csv", rows)
    wcsv(RES / "path_checkpoints.csv", checkpoints)
    with open(DATA / "logs_dev.csv", "w", encoding="utf-8") as fo:
        fo.write("log," + ",".join(f"dev_{k}_pct" for k in KEYS) + "," + ",".join(f"cum_{k}_pct" for k in KEYS) + "\n")
        for i in range(len(L)):
            fo.write(f"{i + 1}," + ",".join(f"{devs[k][i]:.6f}" for k in KEYS) + "," +
                     ",".join(f"{path[k][i]:.6f}" for k in KEYS) + "\n")
    with open(DATA / "redraw_middle_one_dir.csv", "w", encoding="utf-8") as fo:
        fo.write("redraw,total_dev_pct,per_log_abs_mean_pct,share_over_pct\n")
        for i in range(N_REDRAW):
            fo.write(f"{i + 1},{tot_re[i]:.6f},{abs_re[i]:.6f},{over_re[i]:.6f}\n")

    # ---- 図1：1本ごとの絶対値の平均と、合計どうしのずれ ----
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(5)
    a = [rw["per_log_abs_mean_pct"] for rw in rows]
    tt = [rw["total_dev_pct"] for rw in rows]
    ax.bar(x - 0.2, a, width=0.38, color=LIGHT, label="1本ごとのずれの絶対値の平均")
    ax.bar(x + 0.2, tt, width=0.38, color=[ORANGE if vv < 0 else BLUE for vv in tt], label="5,000本の合計のずれ（向きつき）")
    for xi, aa, vv in zip(x, a, tt):
        ax.text(xi - 0.2, aa + 0.3, f"{aa:.2f}", ha="center", fontsize=8.5)
        ax.text(xi + 0.2, vv - 0.3 if vv < 0 else vv + 0.3, f"{vv:+.2f}", ha="center", va="top" if vv < 0 else "bottom", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["①細い方の端", "②真ん中を\n1方向（楕円）", "③両端の平均", "④細い方の端を\n2cm切り捨て", "⑤真ん中"], fontsize=9)
    ax.set_ylabel("ずれ（%）"); ax.set_ylim(-17.5, 25)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("いつも同じ向きのずれは合計でも残り、向きがばらばらの②は合計で小さくなる")
    save(fig, "a2370_abs_vs_total.png", SRC + "。ずれ＝見込み÷本当の体積−1")

    # ---- 図2：1本ずつ足していった合計のずれの道のり ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    nn = np.arange(1, len(L) + 1)
    cols = [ORANGE, BLUE, GREEN, INK, GRAY]
    for k, nm, c in zip(KEYS, NAMES, cols):
        ax.plot(nn, path[k], color=c, lw=1.3, label=nm)
    ax.axhline(0, color=GRAY, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_xlim(1, len(L))
    lo_ = min(float(path[k].min()) for k in KEYS)
    ax.set_ylim(np.floor(lo_ / 5) * 5 - 1, 16)
    ax.set_xlabel("足した丸太の本数（場の並び順、目盛りは対数）"); ax.set_ylabel("それまでの合計のずれ（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax.set_title("本数を増やしても、①と④は戻らない")
    save(fig, "a2370_cumulative_path.png", SRC)

    # ---- 図3：②の向きを1,000回引き直した合計のずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(tot_re, bins=40, color=BLUE, alpha=0.85)
    ax.axvline(0, color=INK, lw=1.0)
    ax.axvline(rows[1]["total_dev_pct"], color=ORANGE, lw=1.4, label=f"場の向き（{rows[1]['total_dev_pct']:+.4f}%）")
    ax.set_xlabel("②真ん中を1方向で測ったときの5,000本の合計のずれ（%）"); ax.set_ylabel("回の数（1,000回のうち）")
    ax.set_xlim(min(-0.1, tot_re.min() - 0.05), tot_re.max() + 0.1)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("向きを引き直しても、合計のずれは0をまたがない")
    save(fig, "a2370_redraw_hist.png", SRC + f"。物差しの向きを1,000回引き直した（乱数 seed {SCENE_SEED}）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
