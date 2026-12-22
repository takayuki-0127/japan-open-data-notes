"""2637 2秒に1体出て、1体を倒すのに平均1.8秒かかる人では、同時にいる数は10分でどこまで増えてどこで止まり、
平均2.2秒の人ではどうなるのか？（敵の出る間隔）

企画154の共通の場（場の種2637）の10,000回の乱数をそのまま使う（場面で新しく乱数を引かない）。
一定2秒・上限20。遊ぶ人B（倒す時間の平均1.8秒）と D（2.2秒）の、1分ごとの同時にいる数の平均、
いちばん多い瞬間、上限20 に初めて届いた時刻（出た瞬間の数）、600秒の時点でいる数を数える。上限なしも並べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_random, kill_sym, run_drop, count_stats, field_check, q_inv,
                    FIELD_EXPECTED, PLAYERS, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2637
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画154の共通の場（10,000回、乱数 seed 2637）"
RATE_D = 0.5 - 1 / PLAYERS["D"]          # 式：D の1秒あたりの増え


def first_reach(r, th):
    """同時にいる数が初めて th 体になった時刻（届かなければ inf）。出た瞬間の数で見る（企画の確かめのコードと同じ）"""
    A, D = r["A"], r["D"]
    N, K = A.shape
    acc = np.isfinite(A)
    idx = np.argsort(~acc, axis=1, kind="stable")
    a = np.take_along_axis(A, idx, 1); d = np.take_along_axis(D, idx, 1)
    res = np.full(N, np.inf)
    for i in range(N):
        n = int(np.isfinite(a[i]).sum())
        ai = a[i, :n]; di = d[i, :n]
        cnt = np.arange(1, n + 1) - np.searchsorted(di, ai, side="right")
        h = np.nonzero(cnt >= th)[0]
        if len(h):
            res[i] = ai[h[0]]
    return res


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def alive_at_end(r):
    return ((r["A"] < T_PLAY) & (r["D"] > T_PLAY)).sum(1)


def one(A, S, cap=20, reach=None):
    r = run_drop(A, S, cap=cap)
    st = count_stats(r["A"], r["D"])
    o = {"mean_count": float(st["mean"].mean()), "max_count": float(st["max"].mean()),
         "minute_mean": [float(x) for x in st["minute"].mean(0)],
         "end_count": float(alive_at_end(r).mean()), "blocked": float(r["blocked"].mean()),
         "killed": float(st["killed"].mean())}
    fr = None
    if reach is not None:
        fr = first_reach(r, reach)
        ok = np.isfinite(fr)
        o[f"reach{reach}_share_pct"] = float(100 * ok.mean())
        o[f"reach{reach}_sec"] = summ(fr[ok]) if ok.any() else None
    small = {"end": alive_at_end(r), "blocked": r["blocked"].copy(), "max": st["max"].copy()}
    del r, st
    return o, small, fr


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))
    C = spawn_const(F)

    main_ = {}
    oB, smB, _ = one(C, kill_sym(F, PLAYERS["B"]), reach=20)
    vals, cnts = np.unique(smB["max"], return_counts=True)
    oB["max_dist_pct"] = {str(int(v)): float(100 * c / len(smB["max"])) for v, c in zip(vals, cnts)}
    oB["minute_range"] = [min(oB["minute_mean"]), max(oB["minute_mean"])]
    main_["B_cap20"] = oB
    oD, smD, frD = one(C, kill_sym(F, PLAYERS["D"]), reach=20)
    main_["D_cap20"] = oD
    print("main cap20", round(time.time() - t0, 1))
    oB0, _, _ = one(C, kill_sym(F, PLAYERS["B"]), cap=None)
    main_["B_nocap"] = oB0
    oD0, smD0, _ = one(C, kill_sym(F, PLAYERS["D"]), cap=None)
    main_["D_nocap"] = oD0
    endD0 = smD0["end"]
    main_["D_nocap"]["end_count_dist"] = summ(endD0)
    main_["formula_D"] = {"rate_per_sec": RATE_D, "at600": RATE_D * T_PLAY, "reach20_sec": 20 / RATE_D,
                          "minute_mean": [RATE_D * (60 * m + 30) for m in range(10)]}
    out["main"] = main_
    print("main nocap", round(time.time() - t0, 1))

    # ---- 確かめ：でたらめの出方、倒す時間のばらつき1割・3割、上限30・40 ----
    R = spawn_random(F)
    rob = []
    variants = [("共通の場（一定2秒・ばらつき2割・上限20）", "B", C, 0.2, 20), ("共通の場（一定2秒・ばらつき2割・上限20）", "D", C, 0.2, 20),
                ("でたらめの出方（平均2秒）", "B", R, 0.2, 20), ("でたらめの出方（平均2秒）", "D", R, 0.2, 20),
                ("倒す時間のばらつき1割", "B", C, 0.1, 20), ("倒す時間のばらつき1割", "D", C, 0.1, 20),
                ("倒す時間のばらつき3割", "B", C, 0.3, 20), ("倒す時間のばらつき3割", "D", C, 0.3, 20),
                ("上限30", "D", C, 0.2, 30), ("上限40", "D", C, 0.2, 40), ("上限なし", "D", C, 0.2, None)]
    for name, p, A, sd, cap in variants:
        if sd == 0.2 and A is C and cap == 20:
            o = main_[f"{p}_cap20"]
        elif sd == 0.2 and A is C and cap is None:
            o = main_[f"{p}_nocap"]
        else:
            o = one(A, kill_sym(F, PLAYERS[p], sd=sd), cap=cap, reach=(cap if (p == "D" and cap) else None))[0]
        reach_share = o.get(f"reach{cap}_share_pct") if cap else None
        reach_med = (o.get(f"reach{cap}_sec") or {}).get("q50") if cap else None
        rob.append({"variant": name, "player": p, "cap": cap if cap else "なし", "mean_count": o["mean_count"],
                    "minute1": o["minute_mean"][0], "minute10": o["minute_mean"][-1], "max_count": o["max_count"],
                    "end_count": o["end_count"], "blocked": o["blocked"], "killed": o["killed"],
                    "reach_cap_share_pct": "" if reach_share is None else reach_share,
                    "reach_cap_median_sec": "" if reach_med is None else reach_med})
        print(name, p, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    fm = main_["formula_D"]["minute_mean"]
    with open(DATA / "minute_means.csv", "w", encoding="utf-8") as f:
        f.write("minute,B_cap20,D_cap20,D_nocap,D_formula\n")
        for m in range(10):
            f.write(f"{m + 1},{oB['minute_mean'][m]:.6f},{oD['minute_mean'][m]:.6f},{oD0['minute_mean'][m]:.6f},{fm[m]:.6f}\n")
    endD = smD["end"]
    with open(DATA / "plays_D.csv", "w", encoding="utf-8") as f:
        f.write("play,reach20_sec,end_count_cap20,end_count_nocap,blocked_cap20,max_count_B\n")
        for i in range(len(frD)):
            rr = "" if not np.isfinite(frD[i]) else f"{frD[i]:.6f}"
            f.write(f"{i + 1},{rr},{endD[i]},{endD0[i]},{smD['blocked'][i]},{smB['max'][i]}\n")

    # ---- 図1：1分ごとの平均 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(1, 11)
    ax.plot(x, oD0["minute_mean"], "o--", color=ORANGE, alpha=0.55, label="D（2.2秒）上限なし")
    ax.plot(x, fm, ":", color=GRAY, label="D の式（1秒に0.04545体ずつ増える）")
    ax.plot(x, oD["minute_mean"], "o-", color=ORANGE, label="D（2.2秒）上限20")
    ax.plot(x, oB["minute_mean"], "o-", color=BLUE, label="B（1.8秒）上限20")
    ax.axhline(20, color=INK, lw=0.8, ls="-.")
    ax.text(1.0, 20.4, "上限20", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xlabel("何分目か"); ax.set_ylabel("同時にいる数の1分の平均（体）")
    ax.set_ylim(0, 30); ax.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    ax.set_title("一定2秒で出る敵：1分ごとの同時にいる数（10,000回の平均）")
    save(fig, f"a{NO}_minute_mean.png", SRC + "。一定2秒・倒す時間は平均の2割のばらつき")

    # ---- 図2：D が上限20 に初めて届いた時刻 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ok = frD[np.isfinite(frD)]
    ax.hist(ok, bins=np.arange(0, 601, 15), color=ORANGE, alpha=0.85)
    med = oD["reach20_sec"]["q50"]
    ax.axvline(med, color=INK, lw=1.2); ax.text(med - 8, ax.get_ylim()[1] * 0.92, f"中央値{med:.0f}秒", ha="right", fontsize=9)
    ax.axvline(main_["formula_D"]["reach20_sec"], color=GRAY, lw=1.2, ls="--")
    ax.text(main_["formula_D"]["reach20_sec"] + 8, ax.get_ylim()[1] * 0.92, "式440秒", fontsize=9, color=GRAY)
    ax.set_xlim(0, 600); ax.set_xlabel("上限20 に初めて届いた時刻（秒）"); ax.set_ylabel("回の数")
    ax.set_title(f"遊ぶ人D（2.2秒）：上限20 に届いた回 {oD['reach20_share_pct']:.2f}%")
    save(fig, f"a{NO}_reach20_time.png", SRC + "。出た瞬間の数が20体になった時刻")

    # ---- 図3：B のいちばん多い瞬間 と D の600秒の時点でいる数 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    ks = sorted(oB["max_dist_pct"], key=int)
    axes[0].bar([int(k) for k in ks], [oB["max_dist_pct"][k] for k in ks], color=BLUE, width=0.6)
    for k in ks:
        axes[0].text(int(k), oB["max_dist_pct"][k] + 1.5, f"{oB['max_dist_pct'][k]:.2f}%", ha="center", fontsize=9)
    axes[0].set_xticks([int(k) for k in ks]); axes[0].set_xlim(0.5, 4.5); axes[0].set_ylim(0, 105)
    axes[0].set_xlabel("いちばん多い瞬間の数（体）"); axes[0].set_ylabel("回の割合（%）")
    axes[0].set_title("B（1.8秒）上限20", fontsize=11)
    bins = np.arange(-0.5, max(endD0.max(), 20) + 1.5, 1)
    axes[1].hist(endD0, bins=bins, color=ORANGE, alpha=0.45, label="上限なし")
    axes[1].hist(endD, bins=bins, color=ORANGE, alpha=0.95, label="上限20")
    axes[1].axvline(main_["formula_D"]["at600"], color=GRAY, ls="--", lw=1.2)
    axes[1].text(main_["formula_D"]["at600"] + 0.6, axes[1].get_ylim()[1] * 0.6, "式27.27体", fontsize=9, color=GRAY)
    axes[1].set_xlim(10, 42); axes[1].set_xlabel("600秒の時点でいる数（体）"); axes[1].set_ylabel("回の数")
    axes[1].set_title("D（2.2秒）", fontsize=11); axes[1].legend(fontsize=9, loc="upper left")
    fig.suptitle("止まり方の違い：B は釣り合いで少ないまま、D は上限20 で止まる", y=1.02)
    save(fig, f"a{NO}_max_and_end.png", SRC)

    out_t = round(time.time() - t0, 1)
    print("done", out_t)


if __name__ == "__main__":
    main()
