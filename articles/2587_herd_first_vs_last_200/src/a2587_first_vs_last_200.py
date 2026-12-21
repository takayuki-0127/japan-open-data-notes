"""2587 波の周期と開きを、最初の200日だけで数えるのと終わりの200日で数えるのとで、見込みはどれだけ違うのか？（箱庭の生き物）

企画149の共通の場（場の種2577）のまま。食べられる側の数の波を wave(x, start, end) で
0〜200日目と800〜1,000日目に分けて数える（山は1,000日全体で見つけ、区間に入る山だけ使う）。
式の1本と、1匹ずつ（食べられる側が1,000日いた回のうち、区間に山が2つ以上ある回）。
確かめ：区間300日（0〜300・700〜1,000日目）、1,000日全体、山の見つけ方の前後10・30日、種を変える（258701〜258705）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, wave, gone_day, field_check, q_inv, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2587
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画149の共通の場（架空の箱庭のゲーム、乱数 seed 2577）"
FIRST, LAST = (0, 200), (800, 1000)


def summ(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "q10": float("nan"), "q50": float("nan"), "q90": float("nan"), "median_interp": float("nan")}
    return {"n": int(len(x)), "mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "median_interp": float(np.median(x))}


def runs_in(N, alive, a, b, w=20):
    per, rat, npk, idx = [], [], [], []
    for r in np.nonzero(alive)[0]:
        v = wave(N[:, r], w=w, start=a, end=b)
        npk.append(v["n_peaks"])
        if v["n_peaks"] >= 2 and np.isfinite(v["ratio"]):
            per.append(v["period"]); rat.append(v["ratio"]); idx.append(r)
    return np.array(per), np.array(rat), np.array(npk), np.array(idx)


def one(det, N, alive, a, b, w=20):
    d = wave(det, w=w, start=a, end=b)
    per, rat, npk, _ = runs_in(N, alive, a, b, w)
    return {"start": a, "end": b, "w": w, "det_peak_days": [int(x) for x in d["peak_days"]], "det_period": d["period"],
            "det_ratio": d["ratio"], "det_peak_mean": d["peak_mean"], "det_trough_mean": d["trough_mean"],
            "runs_alive": int(alive.sum()), "runs_2peaks": int(len(per)),
            "runs_lt2peaks": int((npk < 2).sum()), "runs_1peak": int((npk == 1).sum()), "runs_0peak": int((npk == 0).sum()),
            "run_period": summ(per), "run_ratio": summ(rat)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    det = simulate(det=True)["N"][:, 0]
    s = simulate()
    N = s["N"]
    alive = gone_day(N) < 0
    f = one(det, N, alive, *FIRST)
    l = one(det, N, alive, *LAST)
    # 回ごとに両方の区間で数えられた回の、最初÷終わり
    p1, r1, _, i1 = runs_in(N, alive, *FIRST)
    p2, r2, _, i2 = runs_in(N, alive, *LAST)
    common_idx, a1, a2 = np.intersect1d(i1, i2, return_indices=True)
    paired = {"runs": int(len(common_idx)), "ratio_first_over_last": summ(r1[a1] / r2[a2]),
              "period_first_minus_last": summ(p1[a1] - p2[a2]),
              "share_first_ratio_larger_pct": float(100 * np.mean(r1[a1] > r2[a2]))}
    out["main"] = {"first200": f, "last200": l, "det_ratio_first_over_last": f["det_ratio"] / l["det_ratio"],
                   "det_period_first_minus_last": f["det_period"] - l["det_period"],
                   "run_ratio_median_first_over_last": f["run_ratio"]["q50"] / l["run_ratio"]["q50"],
                   "paired": paired}
    print("main", round(time.time() - t0, 1))

    rob = []
    for name, a, b, w in [("最初の200日（主な比べ）", 0, 200, 20), ("終わりの200日（主な比べ）", 800, 1000, 20),
                          ("最初の300日", 0, 300, 20), ("終わりの300日", 700, 1000, 20), ("1,000日全体", 0, 1000, 20),
                          ("最初の200日・前後10日", 0, 200, 10), ("終わりの200日・前後10日", 800, 1000, 10),
                          ("最初の200日・前後30日", 0, 200, 30), ("終わりの200日・前後30日", 800, 1000, 30)]:
        v = f if (a, b, w) == (0, 200, 20) else (l if (a, b, w) == (800, 1000, 20) else one(det, N, alive, a, b, w))
        rob.append({"variant": name, "start": a, "end": b, "w": w, "det_period": v["det_period"], "det_ratio": v["det_ratio"],
                    "det_n_peaks": len(v["det_peak_days"]), "runs_2peaks": v["runs_2peaks"],
                    "run_period_mean": v["run_period"]["mean"], "run_ratio_median": v["run_ratio"]["q50"]})
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    rs = []
    for k in range(1, 6):
        ss = simulate(seed=NO * 100 + k)
        al = gone_day(ss["N"]) < 0
        a_ = one(det, ss["N"], al, *FIRST); b_ = one(det, ss["N"], al, *LAST)
        rs.append({"seed": NO * 100 + k, "runs_alive": int(al.sum()),
                   "first_runs_2peaks": a_["runs_2peaks"], "first_period_mean": a_["run_period"]["mean"], "first_ratio_median": a_["run_ratio"]["q50"],
                   "last_runs_2peaks": b_["runs_2peaks"], "last_period_mean": b_["run_period"]["mean"], "last_ratio_median": b_["run_ratio"]["q50"]})
        print("seed", k, round(time.time() - t0, 1))
    out["reseed"] = rs

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fh:
            ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
            for x in rows:
                fh.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    def clean(o):                                   # nan（山が2つない）は null にする
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fh:
        json.dump(clean(out), fh, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "reseed.csv", rs)
    with open(DATA / "runs_first_last.csv", "w", encoding="utf-8") as fh:
        fh.write("run,interval,period,ratio\n")
        for idx, pp, rr, lab in [(i1, p1, r1, "first200"), (i2, p2, r2, "last200")]:
            for r, a, b in zip(idx, pp, rr):
                fh.write(f"{r + 1},{lab},{a:.6f},{b:.6f}\n")
    with open(DATA / "det_curve.csv", "w", encoding="utf-8") as fh:
        fh.write("day,det_N\n")
        for t, v in enumerate(det):
            fh.write(f"{t},{v:.6f}\n")

    # ---- 図1：式の1本と2つの区間 ----
    days = np.arange(len(det))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(days, det, color=INK, lw=1.2, label="式の1本（食べられる側）")
    for (a, b), c, v, lab in [(FIRST, BLUE, f, "最初の200日"), (LAST, ORANGE, l, "終わりの200日")]:
        ax.axvspan(a, b, color=c, alpha=0.12, lw=0)
        pk = v["det_peak_days"]
        ax.plot(pk, det[pk], "o", color=c, ms=6)
        ax.text((a + b) / 2, 880, f"{lab}\n周期{v['det_period']:.1f}日・開き{v['det_ratio']:.3f}倍", ha="center", va="top", fontsize=9, color=INK)
    ax.set_xlim(0, 1000); ax.set_ylim(0, 900)
    ax.set_xlabel("日"); ax.set_ylabel("食べられる側の数（匹）")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("同じ1本の波でも、最初の山は高く、数える区間で開きが変わる")
    save(fig, f"a{NO}_det_intervals.png", SRC + "。丸は区間に入る山")

    # ---- 図2：1匹ずつの開き ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    hi = max(r1.max(), r2.max())
    bins = np.logspace(0, np.log10(hi * 1.05), 40)
    ax.hist(r1, bins=bins, color=BLUE, alpha=0.6, label=f"最初の200日（{len(r1)}回）")
    ax.hist(r2, bins=bins, color=ORANGE, alpha=0.6, label=f"終わりの200日（{len(r2)}回）")
    ax.axvline(f["run_ratio"]["q50"], color=BLUE, lw=1.6, ls="--", label=f"中央値 {f['run_ratio']['q50']:.3f}倍")
    ax.axvline(l["run_ratio"]["q50"], color=ORANGE, lw=1.6, ls="--", label=f"中央値 {l['run_ratio']['q50']:.3f}倍")
    ax.set_xscale("log")
    ax.set_xlabel("開き（山の平均÷谷の平均。横軸は対数）"); ax.set_ylabel("回の数")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1匹ずつでも、最初の200日の開きは終わりの200日より大きい")
    save(fig, f"a{NO}_ratio_hist.png", SRC + "。1,000日いた回のうち区間に山が2つ以上ある回")

    # ---- 図3：区間に入る山の数 ----
    _, _, n1, _ = runs_in(N, alive, *FIRST)
    _, _, n2, _ = runs_in(N, alive, *LAST)
    ks = np.arange(0, max(n1.max(), n2.max()) + 1)
    c1 = np.array([(n1 == k).sum() for k in ks]); c2 = np.array([(n2 == k).sum() for k in ks])
    with open(DATA / "n_peaks_in_interval.csv", "w", encoding="utf-8") as fh:
        fh.write("n_peaks,runs_first200,runs_last200\n")
        for k, a, b in zip(ks, c1, c2):
            fh.write(f"{k},{a},{b}\n")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(ks - 0.19, c1, width=0.38, color=BLUE, label="最初の200日")
    ax.bar(ks + 0.19, c2, width=0.38, color=ORANGE, label="終わりの200日")
    for k, a, b in zip(ks, c1, c2):
        ax.text(k - 0.19, a + 6, str(a), ha="center", fontsize=8.5)
        ax.text(k + 0.19, b + 6, str(b), ha="center", fontsize=8.5)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}つ" for k in ks])
    ax.set_xlabel("区間に入る山の数"); ax.set_ylabel(f"回の数（1,000日いた{int(alive.sum())}回のうち）")
    ax.set_ylim(0, max(c1.max(), c2.max()) * 1.15)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("終わりの200日は、山が1つしか入らない回が多い")
    save(fig, f"a{NO}_n_peaks.png", SRC + "。山が2つ以上ないと周期と開きは数えない")
    print("done", round(time.time() - t0, 1))
    print(json.dumps({k: out[k] for k in ("main", "robust", "reseed")}, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
