"""2977 開始の前の30分に山がある来方を、2時間に均した来方で見込むと、待ちの最大を何分少なく見るのか？（受付の窓口）

共通の場（場の種2973）の同じ人・同じ行・同じ受付の時間で、来る時刻だけを変える。
山：はじめの90分に半分、最後の30分に半分。均し：2時間のどこも同じ勢い（最後の30分には4分の1）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の催しの受付（記事2977、乱数の種 2973）"
M = 60.0


def band(v):
    """催しごとの値：平均、平均の幅（±1.96×標準偏差÷√回数）、1回の催しの振れ（10%点〜90%点）"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9))}


def rband(fn, *cols):
    """1,000回の平均どうしの割り算と、催しを束にした引き直しの幅"""
    m, lo, hi = boot_band(fn, *cols)
    return {"mean": m, "lo": lo, "hi": hi}


def wcsv(folder, name, rows):
    ks = list(rows[0])
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, **bands):
    """幅つきの値を、csv の1行に平らに並べる"""
    r = {"setting": name}
    for k, b in bands.items():
        for z in ("mean", "lo", "hi"):
            r[f"{k}_{z}"] = b[z]
    return r


def err(b):
    return [[b["mean"] - b["lo"]], [b["hi"] - b["mean"]]]


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def rows10(F, arr):
    return serve_lines(arr, F["row"], F["svc"], 10)[0]


def main():
    out = {"field_check": checked()}
    F = make_field(); peak = F["arr"]; even = arrival_sec(F["u"], .25)
    w, v = rows10(F, peak), rows10(F, even)
    wx, vx, wm, vm = w.max(1) / M, v.max(1) / M, w.mean(1) / M, v.mean(1) / M
    r = np.arange(len(w)); i, j = w.argmax(1), v.argmax(1)
    out["main"] = {
        "max_peak": band(wx), "max_even": band(vx), "max_diff": band(wx - vx), "max_times": rband(lambda a, b: a / b, wx, vx),
        "mean_peak": band(wm), "mean_even": band(vm), "mean_diff": band(wm - vm),
        "longest_before_start_peak": band(120 - peak[r, i] / M), "longest_before_start_even": band(120 - even[r, j] / M),
        "longest_is_row4_pct_peak": band(100. * (F["row"][r, i] == 3)), "longest_is_row4_pct_even": band(100. * (F["row"][r, j] == 3)),
        "runs_peak_longer_pct": float(100 * (wx > vx).mean())}
    row4_work = SHARES[3] * PEOPLE * SVC_MEAN
    out["formula"] = {"row4_last30_work_over_time_peak": row4_work * .5 / PEAK_SEC, "row4_last30_work_over_time_even": row4_work * .25 / PEAK_SEC,
                      "row4_whole_work_over_time": row4_work / OPEN_SEC}

    # ---- 確かめ：分け方 ----
    m6 = best_cut(6)
    ways = [("頭の音・窓口10", lambda a: rows10(F, a)), ("下1桁・窓口10", lambda a: serve_lines(a, F["num"] % 10, F["svc"], 10)[0]),
            ("1列・窓口10", lambda a: serve_one(a, F["svc"], 10)[0]), ("頭の音・窓口6", lambda a: serve_lines(a, m6[F["row"]], F["svc"], 6)[0])]
    by_way = []
    for name, f in ways:
        a, b = f(peak).max(1) / M, f(even).max(1) / M
        by_way.append(flat(name, peak=band(a), even=band(b), diff=band(a - b)))
    out["by_way"] = by_way; wcsv(RES, "by_way.csv", by_way)

    # ---- 確かめ：山の大きさと形 ----
    by_share = []
    for q in (.25, .3, .4, .5, .6, .7):
        a = rows10(F, arrival_sec(F["u"], q)).max(1) / M
        by_share.append({**flat(f"最後の30分に{round(q * 100)}%", peak=band(a), diff=band(a - vx)), "last30_pct": round(q * 100),
                         "row4_last30_work_over_time": float(row4_work * q / PEAK_SEC)})
    z = np.random.default_rng([2977, 4]).triangular(5400, 6300, 7200, F["u"].shape)
    t = np.sort(np.where(np.random.default_rng([2977, 5]).random(z.shape) < 1 / 3, z, F["u"] * 7200), 1)
    a = rows10(F, t).max(1) / M
    out["by_share"] = by_share; wcsv(RES, "by_share.csv", by_share)
    out["triangle"] = {"last30_pct": float(100 * (t >= 5400).mean()), "max_peak": band(a), "max_diff": band(a - vx)}

    # ---- 場の作り直し ----
    remade = []
    for sd in (297701, 297702, 297703):
        G = make_field(sd); a, b = rows10(G, G["arr"]).max(1) / M, rows10(G, arrival_sec(G["u"], .25)).max(1) / M
        remade.append({"seed": sd, **{k: x for k, x in flat("", peak=band(a), even=band(b), diff=band(a - b)).items() if k != "setting"}})
    out["remade_fields"] = remade; wcsv(RES, "remade_fields.csv", remade)

    # ---- 来た時刻ごとの待ち（行4の窓口、5分きざみ） ----
    prof = []
    is4 = F["row"] == 3
    for k in range(24):
        row = {"from_min_before_start": 120 - 5 * k, "to_min_before_start": 115 - 5 * k}
        for nm, arr, W in (("peak", peak, w), ("even", even, v)):
            s = is4 & (arr >= 300 * k) & (arr < 300 * (k + 1))
            row[f"row4_people_{nm}"] = float(s.sum() / RUNS); row[f"row4_wait_{nm}"] = float(W[s].mean() / M)
        prof.append(row)
    wcsv(DATA, "row4_by_arrival.csv", prof); out["row4_by_arrival"] = prof
    finish(out, "a2977_main.json")

    # ---- 図 ----
    A = out["main"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for k, (p, e) in enumerate((("max_peak", "max_even"), ("mean_peak", "mean_even"))):
        for dx, key, c, h, lb in ((-.19, p, BLUE, None, "山のある来方（最後の30分に半分）"), (.19, e, PURPLE, "//", "2時間に均した来方")):
            b = A[key]; ax.bar(k + dx, b["mean"], .36, color=c, hatch=h, edgecolor="white", label=lb if k == 0 else None)
            ax.errorbar(k + dx, b["mean"], err(b), color=INK, lw=1.2, capsize=3)
            ax.text(k + dx, b["mean"] + .8, f"{round_half_up(b['mean'], 2):.2f}分", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["待ちの最大\n（いちばん長く待った1人）", "待ちの平均\n（2,000人の平均）"]); ax.set_ylim(0, 33)
    ax.set_ylabel("待ち（分）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("均した来方で見込むと、待ちの最大を大きく少なく見る")
    save(fig, "a2977_max_and_mean.png", SRC + "。頭の音で10の窓口、1,000回の平均。黒い線は平均の幅")

    fig, ax = plt.subplots(figsize=(8, 4.4)); x = [-(120 - 5 * k) + 2.5 for k in range(24)]
    ax.plot(x, [p["row4_wait_peak"] for p in prof], color=BLUE, lw=2.2, marker="o", ms=4, label="山のある来方")
    ax.plot(x, [p["row4_wait_even"] for p in prof], color=PURPLE, lw=2.2, ls="--", marker="s", ms=4, label="2時間に均した来方")
    ax.axvline(-30, color=INK, lw=1, ls=":"); ax.text(-31, 21, "ここから山", ha="right", fontsize=9.5)
    ax.set_xticks(range(-120, 1, 30)); ax.set_xticklabels(["120分前", "90分前", "60分前", "30分前", "開始"])
    ax.set_xlabel("来た時刻"); ax.set_ylabel("待ちの平均（分）"); ax.set_ylim(0, None); ax.legend(frameon=False, loc="upper left")
    ax.set_title("いちばん多い窓口（行4）では、山の中では遅く来るほど待ちが伸びる")
    save(fig, "a2977_row4_by_arrival.png", SRC + "。行4の窓口に並んだ人を、来た時刻の5分ごとに平均")

    fig, ax = plt.subplots(figsize=(8, 4.4)); xs = [b["last30_pct"] for b in by_share]; ys = [b["peak_mean"] for b in by_share]
    ax.plot(xs[1:], ys[1:], color=BLUE, lw=2.2, marker="o", label="山のある来方")
    ax.plot(xs[:2], ys[:2], color=BLUE, lw=1.2, ls=":")
    ax.errorbar(xs[1:], ys[1:], [[b["peak_mean"] - b["peak_lo"] for b in by_share[1:]], [b["peak_hi"] - b["peak_mean"] for b in by_share[1:]]], fmt="none", ecolor=INK, capsize=3, lw=1.1)
    ax.axhline(ys[0], color=PURPLE, ls="--", lw=1.5); ax.plot(xs[0], ys[0], "s", color=PURPLE, ms=8, label="2時間に均した来方（最後の30分に25%）")
    for a, b in zip(xs, ys): ax.text(a - .8, b + 1.6, f"{round_half_up(b, 2):.2f}", ha="right" if a > 30 else "center", fontsize=9.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{a}%" for a in xs]); ax.set_xlim(21, 73); ax.set_ylim(0, 56)
    ax.set_xlabel("最後の30分に来る人の割合"); ax.set_ylabel("待ちの最大（分）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title("山が大きいほど、均した見込みとの差は開く")
    save(fig, "a2977_by_peak_share.png", SRC + "。頭の音で10の窓口、1,000回の平均")


if __name__ == "__main__":
    main()
