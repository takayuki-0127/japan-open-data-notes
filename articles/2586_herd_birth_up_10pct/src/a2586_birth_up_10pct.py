"""2586 作り手が食べられる側の生まれる割合を1割上げると、食べられる側の平均の数は何%増え、食べる側の平均は何%増えるのか？（箱庭の生き物）

企画149の共通の場（場の種2577）から、食べられる側の生まれる割合だけを 0.12 → 0.132 に上げる（1匹ずつは種2586）。
平均＝1〜1,000日目×1,000回の平均（いなくなった回の0も入れる）。共通の場（種2577）と比べ、
同じ種2586で上げる前も流した比べ、式の1本、両方が1,000日いた回だけの比べ、5%・2割上げる置き方も並べる。
比べる式：式の決まりの釣り合う点（数が日ごとに変わらなくなる点。草が足りるとき）
  食べる側 P*＝ln(1＋生まれる−いなくなる)÷出会って食べる強さ、食べられる側 N*＝(0.04÷0.25)×P*÷(生まれる−いなくなる)
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, gone_day, wave, field_check, FIELD_EXPECTED, FIELD_SEED, BIRTH_N, LOSS_N, MEET, BIRTH_P, LOSS_P,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2586
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画149の共通の場（架空の箱庭のゲーム、乱数 seed 2577・{NO}）"


def eq_point(b, l=LOSS_N, m=MEET, bp=BIRTH_P, lp=LOSS_P):
    """式の1日の決まり（草が足りる φ＝1）で数が変わらない点"""
    p = math.log(1 + b - l) / m
    n = (lp / bp) * p / (b - l)
    return n, p


def stats(s, a=1, b=1000):
    N, P = s["N"], s["P"]
    gN, gP = gone_day(N), gone_day(P)
    both = (gN < 0) & (gP < 0)
    return {"mean_N": float(N[a:b + 1].mean()), "mean_P": float(P[a:b + 1].mean()),
            "mean_N_both_alive": float(N[a:b + 1, both].mean()), "mean_P_both_alive": float(P[a:b + 1, both].mean()),
            "runs_both_alive": int(both.sum()),
            "gone_N_pct": float(100 * (gN >= 0).mean()), "gone_P_pct": float(100 * (gP >= 0).mean()),
            "gone_both_pct": float(100 * ((gN >= 0) & (gP >= 0)).mean())}


def pct(new, old):
    return float(100 * (new / old - 1))


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    b_up = round(BIRTH_N * 1.1, 6)                        # 0.132
    base = simulate()                                     # 共通の場（種2577）
    up = simulate(seed=NO, birth_n=b_up)                  # 上げた置き方（種2586）
    base_same = simulate(seed=NO)                         # 同じ種2586で上げる前
    sb, su, ss = stats(base), stats(up), stats(base_same)
    dB, dU = simulate(det=True), simulate(det=True, birth_n=b_up)
    det = {}
    for name, (a, b) in {"d1_1000": (1, 1000), "d501_1000": (501, 1000)}.items():
        nb, pb = float(dB["N"][a:b + 1, 0].mean()), float(dB["P"][a:b + 1, 0].mean())
        nu, pu = float(dU["N"][a:b + 1, 0].mean()), float(dU["P"][a:b + 1, 0].mean())
        det[name] = {"base_mean_N": nb, "base_mean_P": pb, "up_mean_N": nu, "up_mean_P": pu,
                     "pct_N": pct(nu, nb), "pct_P": pct(pu, pb)}
    det["base_min_G"] = float(dB["G"][1:, 0].min()); det["up_min_G"] = float(dU["G"][1:, 0].min())
    wb, wu = wave(dB["N"][:, 0]), wave(dU["N"][:, 0])
    det["base_period"], det["up_period"] = wb["period"], wu["period"]
    det["base_ratio"], det["up_ratio"] = wb["ratio"], wu["ratio"]
    det["base_n_peaks"], det["up_n_peaks"] = wb["n_peaks"], wu["n_peaks"]
    eb, eu = eq_point(BIRTH_N), eq_point(b_up)
    out["main"] = {
        "birth_n_base": BIRTH_N, "birth_n_up": b_up,
        "field_seed2577": sb, "up_seed2586": su, "base_seed2586": ss,
        "pct_N_vs_field": pct(su["mean_N"], sb["mean_N"]), "pct_P_vs_field": pct(su["mean_P"], sb["mean_P"]),
        "pct_N_same_seed": pct(su["mean_N"], ss["mean_N"]), "pct_P_same_seed": pct(su["mean_P"], ss["mean_P"]),
        "pct_N_both_alive": pct(su["mean_N_both_alive"], sb["mean_N_both_alive"]),
        "pct_P_both_alive": pct(su["mean_P_both_alive"], sb["mean_P_both_alive"]),
        "det": det,
        "formula": {"approx_N_eq": LOSS_P / (BIRTH_P * MEET),
                    "base_N_eq": eb[0], "base_P_eq": eb[1], "up_N_eq": eu[0], "up_P_eq": eu[1],
                    "pct_N_eq": pct(eu[0], eb[0]), "pct_P_eq": pct(eu[1], eb[1])},
    }
    print("main", round(time.time() - t0, 1))

    # 5%・2割上げる（種2586）。比べは共通の場（種2577）と、同じ種2586の上げる前の両方
    rob = []
    for f, label in [(1.05, "5%上げる"), (1.10, "1割上げる（主な比べ）"), (1.20, "2割上げる")]:
        bn = round(BIRTH_N * f, 6)
        st = su if f == 1.10 else stats(simulate(seed=NO, birth_n=bn))
        dd = simulate(det=True, birth_n=bn)
        e = eq_point(bn)
        rob.append({"variant": label, "birth_n": bn, "mean_N": st["mean_N"], "mean_P": st["mean_P"],
                    "pct_N_vs_field": pct(st["mean_N"], sb["mean_N"]), "pct_P_vs_field": pct(st["mean_P"], sb["mean_P"]),
                    "pct_N_same_seed": pct(st["mean_N"], ss["mean_N"]), "pct_P_same_seed": pct(st["mean_P"], ss["mean_P"]),
                    "det_pct_N": pct(dd["N"][1:, 0].mean(), dB["N"][1:, 0].mean()),
                    "det_pct_P": pct(dd["P"][1:, 0].mean(), dB["P"][1:, 0].mean()),
                    "eq_N": e[0], "eq_P": e[1], "gone_N_pct": st["gone_N_pct"], "gone_P_pct": st["gone_P_pct"]})
        print(label, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fh:
            ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
            for x in rows:
                fh.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    cmp_rows = [
        {"comparison": "1匹ずつ：共通の場（種2577）と上げた置き方（種2586）", "pct_N": out["main"]["pct_N_vs_field"], "pct_P": out["main"]["pct_P_vs_field"]},
        {"comparison": "1匹ずつ：同じ種2586で上げる前と後", "pct_N": out["main"]["pct_N_same_seed"], "pct_P": out["main"]["pct_P_same_seed"]},
        {"comparison": "1匹ずつ：両方が1000日いた回だけ（種2577と種2586）", "pct_N": out["main"]["pct_N_both_alive"], "pct_P": out["main"]["pct_P_both_alive"]},
        {"comparison": "式の1本：1〜1000日目", "pct_N": det["d1_1000"]["pct_N"], "pct_P": det["d1_1000"]["pct_P"]},
        {"comparison": "式の1本：501〜1000日目", "pct_N": det["d501_1000"]["pct_N"], "pct_P": det["d501_1000"]["pct_P"]},
        {"comparison": "式の釣り合う点", "pct_N": out["main"]["formula"]["pct_N_eq"], "pct_P": out["main"]["formula"]["pct_P_eq"]},
    ]
    wcsv(RES / "comparisons.csv", cmp_rows)
    days = np.arange(dB["N"].shape[0])
    mNb, mPb, mNu, mPu = base["N"].mean(1), base["P"].mean(1), up["N"].mean(1), up["P"].mean(1)
    with open(DATA / "curves.csv", "w", encoding="utf-8") as fh:
        fh.write("day,det_N_base,det_P_base,det_N_up,det_P_up,mean_N_base_seed2577,mean_P_base_seed2577,mean_N_up_seed2586,mean_P_up_seed2586\n")
        for t in days:
            fh.write(f"{t},{dB['N'][t, 0]:.6f},{dB['P'][t, 0]:.6f},{dU['N'][t, 0]:.6f},{dU['P'][t, 0]:.6f},"
                     f"{mNb[t]:.6f},{mPb[t]:.6f},{mNu[t]:.6f},{mPu[t]:.6f}\n")

    # ---- 図1：比べ方ごとの増え方 ----
    labels = ["1匹ずつ\n種2577と2586", "1匹ずつ\n同じ種2586", "1匹ずつ\n両方いた回", "式\n1〜1,000日目", "式\n501〜1,000日目", "式の\n釣り合う点"]
    vN = [r["pct_N"] for r in cmp_rows]; vP = [r["pct_P"] for r in cmp_rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x - 0.19, vN, width=0.38, color=BLUE, label="食べられる側の平均")
    ax.bar(x + 0.19, vP, width=0.38, color=ORANGE, label="食べる側の平均")
    for xi, a, b in zip(x, vN, vP):
        ax.text(xi - 0.19, a + (0.4 if a >= 0 else -0.4), f"{a:+.2f}", ha="center", va="bottom" if a >= 0 else "top", fontsize=8)
        ax.text(xi + 0.19, b + (0.4 if b >= 0 else -0.4), f"{b:+.2f}", ha="center", va="bottom" if b >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    lo, hi = min(vN + vP), max(vN + vP)
    ax.set_ylim(lo - 2.5, hi + 2.5)
    ax.set_ylabel("生まれる割合を1割上げたときの変わり方（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("食べられる側は増えず、食べる側が増える（比べ方で幅がある）")
    save(fig, f"a{NO}_pct_by_comparison.png", SRC)

    # ---- 図2：式の1本の動き ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for ax, key, title in [(axes[0], "N", "食べられる側（匹）"), (axes[1], "P", "食べる側（匹）")]:
        ax.plot(days, dB[key][:, 0], color=GRAY, lw=1.2, label=f"上げる前（{BIRTH_N}）")
        ax.plot(days, dU[key][:, 0], color=BLUE if key == "N" else ORANGE, lw=1.2, label=f"1割上げる（{b_up}）")
        e0, e1 = (eb[0], eu[0]) if key == "N" else (eb[1], eu[1])
        ax.axhline(e0, color=GRAY, lw=0.8, ls="--"); ax.axhline(e1, color=INK, lw=0.8, ls=":")
        ax.set_ylabel(title, fontsize=10); ax.set_ylim(0, None)
        ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.98))
    axes[1].set_xlabel("日"); axes[1].set_xlim(0, 1000)
    fig.suptitle("式の1本の動き（横線は釣り合う点：破線＝上げる前、点線＝上げたあと）", fontsize=11, y=1.0)
    save(fig, f"a{NO}_det_curves.png", SRC)

    # ---- 図3：上げ方ごとの平均（1匹ずつ、種2586） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    fs = [0, 5, 10, 20]
    nN = [ss["mean_N"]] + [r["mean_N"] for r in rob]
    nP = [ss["mean_P"]] + [r["mean_P"] for r in rob]
    ax.plot(fs, nN, "o-", color=BLUE, label="食べられる側の平均")
    ax.plot(fs, nP, "o-", color=ORANGE, label="食べる側の平均")
    for f_, a, b in zip(fs, nN, nP):
        ax.text(f_, a + 4, f"{a:.1f}", ha="center", fontsize=8.5)
        ax.text(f_, b - 4, f"{b:.1f}", ha="center", va="top", fontsize=8.5)
    ax.set_xticks(fs); ax.set_xticklabels(["上げない", "5%", "1割", "2割"])
    ax.set_xlabel("食べられる側の生まれる割合を上げる幅（1匹ずつ、種2586）")
    ax.set_ylabel("1〜1,000日目×1,000回の平均（匹）"); ax.set_ylim(0, max(nN) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("上げるほど食べる側の平均が増え、食べられる側は増えない")
    save(fig, f"a{NO}_by_raise.png", SRC)
    print("done", round(time.time() - t0, 1))
    print(json.dumps({k: out[k] for k in ("main", "robust")}, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
