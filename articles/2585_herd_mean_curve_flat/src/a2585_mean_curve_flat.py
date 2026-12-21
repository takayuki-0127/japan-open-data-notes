"""2585 1,000回くり返した数の平均の動きは波がならされて平らに見えるのに、1回ごとの山と谷の開きは何倍あるのか？（箱庭の生き物）

企画149の共通の場（場の種2577）のまま。1匹ずつ1,000回の食べられる側の数を、
・平均の動き：1,000回の平均を日ごとに出し、後半500日（501〜1,000日目）のいちばん大きい値÷いちばん小さい値
・1回ごとの開き：食べられる側が1,000日いた回の、後半500日の wave() の開き（山の平均÷谷の平均）の中央値
で比べる。平らに見える理由の確かめに、回ごとの k 番目の山の日のばらつきを数える。
種を変える確かめは 258501〜258505。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, wave, peaks, gone_day, field_check, q_inv, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2585
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画149の共通の場（架空の箱庭のゲーム、乱数 seed 2577）"
A, B = 501, 1000            # 後半500日


def curve_ratio(m, a=A, b=B):
    seg = m[a:b + 1]
    return float(seg.max() / seg.min()), float(seg.max()), float(seg.min()), int(a + np.argmax(seg)), int(a + np.argmin(seg))


def summ(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9))}


def per_run(N, alive, a=A, b=B):
    rat, per, mm = [], [], []
    for r in np.nonzero(alive)[0]:
        w = wave(N[:, r], start=a, end=b)
        rat.append(w["ratio"]); per.append(w["period"])
        seg = N[a:b + 1, r]
        mm.append(seg.max() / seg.min() if seg.min() > 0 else np.inf)
    return np.array(rat), np.array(per), np.array(mm)


def measure(s):
    N = s["N"]
    alive = gone_day(N) < 0
    m_all = N.mean(axis=1)
    m_alive = N[:, alive].mean(axis=1)
    rat, per, mm = per_run(N, alive)
    ok = np.isfinite(rat)
    cr = curve_ratio(m_all)
    return {"runs_alive": int(alive.sum()), "curve_ratio": cr[0], "curve_max": cr[1], "curve_min": cr[2],
            "curve_max_day": cr[3], "curve_min_day": cr[4],
            "curve_alive_ratio": curve_ratio(m_alive)[0],
            "run_ratio": summ(rat[ok]), "run_ratio_nan": int((~ok).sum()), "run_period": summ(per[ok]),
            "run_maxmin": summ(mm[np.isfinite(mm)]),
            "run_over_curve_median": float(q_inv(rat[ok], 0.5) / cr[0]),
            "runs_ratio_below_curve": int((rat[ok] < cr[0]).sum()),
            "run_ratio_median_interp": float(np.median(rat[ok])), "run_maxmin_median_interp": float(np.median(mm[np.isfinite(mm)])),
            "run_maxmin_over_curve_median": float(q_inv(mm[np.isfinite(mm)], 0.5) / cr[0])}, m_all, m_alive, rat[ok], alive, np.nonzero(alive)[0][ok]


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    s = simulate()                         # 共通の場（種2577）の1匹ずつ1,000回
    N, P = s["N"], s["P"]
    main_v, m_all, m_alive, rat, alive, ridx = measure(s)
    out["main"] = main_v
    out["main"]["curve_P_ratio"] = curve_ratio(P.mean(axis=1))[0]

    # 区間を変えた平均の動き
    segs = []
    for a, b in [(201, 400), (401, 600), (601, 800), (801, 1000), (501, 1000)]:
        r = curve_ratio(m_all, a, b)
        ra, _, _ = per_run(N, alive, a, b)
        okr = np.isfinite(ra)
        segs.append({"start": a, "end": b, "curve_ratio": r[0], "curve_max": r[1], "curve_min": r[2],
                     "curve_alive_ratio": curve_ratio(m_alive, a, b)[0],
                     "run_ratio_median": float(q_inv(ra[okr], 0.5)), "runs_with_2peaks": int(okr.sum())})
    out["by_segment"] = segs
    print("segments", round(time.time() - t0, 1))

    # 平らに見える理由の確かめ：回ごとの k 番目の山の日のばらつき（1,000日いた回、1,000日全体で見つけた山）
    pk_list = [peaks(N[:, r]) for r in np.nonzero(alive)[0]]
    spread = []
    from common import simulate as _sim
    det = _sim(det=True)["N"][:, 0]
    det_pk = peaks(det)
    for k in range(10):
        days = np.array([p[k] for p in pk_list if len(p) > k], float)
        if len(days) < 0.9 * len(pk_list):     # 9割以上の回に k 番目の山がある所まで
            break
        spread.append({"k": k + 1, "runs": int(len(days)), "mean_day": float(days.mean()), "sd_day": float(days.std()),
                       "q10": float(q_inv(days, 0.1)), "q50": float(q_inv(days, 0.5)), "q90": float(q_inv(days, 0.9)),
                       "det_day": int(det_pk[k]) if k < len(det_pk) else -1})
    out["peak_day_spread"] = spread
    # 後半500日に入る山の日を周期で折った位置（0〜1）が、回どうしでどれだけそろっているか
    period_det = float(np.diff(det_pk).mean())
    ph = []
    for p in pk_list:
        q = p[(p >= A) & (p <= B)]
        ph.extend(list(((q - det_pk[0]) / period_det) % 1.0))
    ph = np.array(ph)
    R = float(np.abs(np.exp(2j * np.pi * ph).mean()))     # 1 なら山の位置がそろう、0 ならばらばら
    out["phase_late"] = {"n_peaks": int(len(ph)), "resultant_length": R, "period_det": period_det}
    print("spread", round(time.time() - t0, 1))

    # 種を変える（258501〜258505）
    rs = []
    for k in range(1, 6):
        v = measure(simulate(seed=NO * 100 + k))[0]
        rs.append({"seed": NO * 100 + k, "runs_alive": v["runs_alive"], "curve_ratio": v["curve_ratio"],
                   "run_ratio_median": v["run_ratio"]["q50"], "run_over_curve_median": v["run_over_curve_median"]})
        print("seed", k, round(time.time() - t0, 1))
    out["reseed"] = rs
    out["run_sec_inner"] = round(time.time() - t0, 1)

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    out_json = dict(out); out_json.pop("run_sec_inner")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_segment.csv", segs)
    wcsv(RES / "peak_day_spread.csv", spread)
    wcsv(RES / "reseed.csv", rs)
    days = np.arange(N.shape[0])
    with open(DATA / "mean_curve.csv", "w", encoding="utf-8") as f:
        f.write("day,mean_N_all_runs,mean_N_alive_runs,mean_P_all_runs,run1_N,run2_N,run3_N\n")
        idx = np.nonzero(alive)[0][:3]
        for t in days:
            f.write(f"{t},{m_all[t]:.6f},{m_alive[t]:.6f},{P[t].mean():.6f},{int(N[t, idx[0]])},{int(N[t, idx[1]])},{int(N[t, idx[2]])}\n")
    with open(DATA / "run_ratio_late500.csv", "w", encoding="utf-8") as f:
        f.write("run,ratio_late500\n")
        for r, v in zip(ridx, rat):
            f.write(f"{r + 1},{v:.6f}\n")

    # ---- 図1：平均の動きと1回ごとの動き ----
    idx = np.nonzero(alive)[0][:3]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, c in zip(idx, [LIGHT, "#f4b393", "#b6dcc9"]):
        ax.plot(days, N[:, i], color=c, lw=0.9)
    ax.plot([], [], color=LIGHT, lw=1.2, label="1回ごと（1,000日いた回の最初の3回）")
    ax.plot(days, m_all, color=INK, lw=1.8, label="1,000回の平均")
    ax.axvspan(A, B, color=GRAY, alpha=0.12, lw=0)
    ax.text((A + B) / 2, ax.get_ylim()[1] * 0.96, "数える区間（501〜1,000日目）", ha="center", va="top", fontsize=9, color=INK)
    ax.set_xlabel("日"); ax.set_ylabel("食べられる側の数（匹）")
    ax.set_xlim(0, 1000); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.9))
    ax.set_title("平均の動きは波がならされ、1回ごとの動きは大きく波打つ")
    save(fig, f"a{NO}_mean_vs_runs.png", SRC)

    # ---- 図2：1回ごとの開きの分布と、平均の動きの開き ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bins = np.logspace(0, np.log10(max(rat.max(), 10) * 1.05), 40)
    ax.hist(rat, bins=bins, color=BLUE, alpha=0.85, label=f"1回ごとの開き（{len(rat)}回）")
    ax.set_xscale("log")
    med = main_v["run_ratio"]["q50"]
    ax.axvline(main_v["curve_ratio"], color=ORANGE, lw=2, label=f"平均の動きの最大÷最小 {main_v['curve_ratio']:.3f}倍")
    ax.axvline(med, color=INK, lw=1.5, ls="--", label=f"1回ごとの開きの中央値 {med:.3f}倍")
    ax.set_xlabel("開き（山の平均÷谷の平均、501〜1,000日目。横軸は対数）"); ax.set_ylabel("回の数")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("1回ごとの開きは、平均の動きの開きよりずっと大きい")
    save(fig, f"a{NO}_ratio_hist.png", SRC)

    # ---- 図3：k 番目の山の日のばらつき ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ks = [x["k"] for x in spread]
    sd = [x["sd_day"] for x in spread]
    ax.bar(ks, sd, color=GREEN, width=0.6)
    for k, v in zip(ks, sd):
        ax.text(k, v + 1, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.axhline(period_det / 2, color=GRAY, lw=1, ls="--")
    ax.text(ks[0] - 0.4, period_det / 2 + 1.5, f"式の周期の半分（{period_det / 2:.1f}日）", fontsize=8.5, color=INK, va="bottom")
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}番目" for k in ks], fontsize=9)
    ax.set_ylabel("山の日の標準偏差（日）"); ax.set_ylim(0, max(max(sd), period_det / 2) * 1.2)
    ax.set_xlabel("回ごとの山の順番（1,000日いた回）")
    ax.set_title("後の山ほど、回ごとに山の日がばらつく")
    save(fig, f"a{NO}_peak_day_spread.png", SRC)
    print("done", round(time.time() - t0, 1))
    print(json.dumps({k: out[k] for k in ("main", "by_segment", "peak_day_spread", "phase_late", "reseed")}, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
