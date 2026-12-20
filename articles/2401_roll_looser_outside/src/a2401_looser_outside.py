"""2401 外ほど巻きがゆるく、いちばん外で1巻きの厚さが1割増えるとき、一様な厚さで見込んだ長さは何%多く出るのか？（巻いた長さ）

企画134の共通の場（場の種2397）の決まった巻き（芯76mm・外300mm・厚さ0.1mm、巻きごとのばらつき z_std）を、
すき間0・外ほどゆるい度合い loose＝0.1 で巻く（i 巻き目の送りに 1＋0.1×(r_{i−1}−38)/(150−38) を掛ける）。
一様な厚さの見込み＝読み（1mm 四捨五入）の外の直径で π(D²−76²)/4÷0.1。本当の長さ＝1巻きずつ足した長さ。
この場面は場面の乱数を使わない（場面の種2401は使わない）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, std_roll, wind, read_mm, est_len, field_check, round_half_up, FIELD_EXPECTED,
                    STD_CORE, STD_OUTER, STD_T, WRAP_SD, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2401
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画134の共通の場（乱数 seed 2397）"
R0, RR = STD_CORE / 2, STD_OUTER / 2


def measure(roll, t=STD_T, core=STD_CORE):
    """見込み・本当の長さ・多く出る割合"""
    est = float(est_len(read_mm(roll["D"]), core, t))
    L = float(roll["L"])
    return {"N": int(roll["N"]), "D_true_mm": float(roll["D"]), "D_read_mm": float(read_mm(roll["D"])),
            "true_m": L / 1000, "est_m": est / 1000, "over_pct": 100 * (est / L - 1)}


def factors(roll, base_pitch):
    """巻きごとの送りの増え（ゆるみの倍率）f_i＝送り÷一様のときの送り と、その平均の取り方3通り"""
    N = roll["N"]
    r = roll["r"][:N]
    rprev = np.concatenate([[R0], r[:-1]])
    p = r - rprev
    f = p / base_pitch[:N]
    seg = roll["seg"][:N]
    area = seg * p                    # その巻きの輪の面積（真ん中の周×送り）
    return {"f": f, "p": p, "rprev": rprev, "seg": seg,
            "mean_by_wrap": float(f.mean()),
            "mean_by_length": float((seg * f).sum() / seg.sum()),
            "harmonic_by_area": float(area.sum() / (area / f).sum())}


def loose_by_index(z, loose, t=STD_T, air=0.0):
    """ゆるみを巻きの番号に比例させた巻き：i 巻き目（0始まり）の送りに 1＋loose×i/(N−1)。
    N は巻いた結果の巻きの数と同じになるもの（N を仮に置いて巻き、巻きの数が仮の N と同じになるものを探す）"""
    base = t * (1 + air) * (1 + WRAP_SD * z)
    best = None
    for n_ass in range(900, len(z)):
        i = np.arange(len(z))
        fac = 1 + loose * np.minimum(i, n_ass - 1) / (n_ass - 1)
        w = wind([STD_CORE], [STD_OUTER], (base * fac)[None, :])
        n = int(w["N"][0])
        if n == n_ass:
            best = (n_ass, w, fac)
            break
    n_ass, w, fac = best
    roll = {k: (v[0] if np.ndim(v) else v) for k, v in w.items()}
    return roll, n_ass


def integral_over_pct(loose, n=200001):
    """連続の近似（足した物差し）：送り p(r)＝t(1＋loose×(r−r0)/(R−r0)) で、長さ＝∫2πr/p dr、
    見込み＝π(R²−r0²)/t。見込み÷長さ−1（読み・巻きごとのばらつき・端の巻きは入らない）"""
    r = np.linspace(R0, RR, n)
    g = 2 * np.pi * r / (STD_T * (1 + loose * (r - R0) / (RR - R0)))
    L = np.trapezoid(g, r) if hasattr(np, "trapezoid") else np.trapz(g, r)
    est = np.pi * (RR ** 2 - R0 ** 2) / STD_T
    return 100 * (est / L - 1)


def main():
    t0 = time.time()
    f = make_field()
    got = field_check(f)
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    z = f["z_std"]
    base_pitch = STD_T * (1 + WRAP_SD * z)          # すき間0・一様のときの送り
    S0 = std_roll(f, air=0.0)                       # 一様（すき間0）
    S1 = std_roll(f, air=0.0, loose=0.1)            # 主な置き方
    m0, m1 = measure(S0), measure(S1)
    fa = factors(S1, base_pitch)

    # 外側半分（芯の側から測って半径の厚みの外半分）に入る長さの割合
    mid_r = (R0 + RR) / 2

    def outer_share(roll):
        N = roll["N"]
        rprev = np.concatenate([[R0], roll["r"][:N - 1]])
        seg = roll["seg"][:N]
        return float(seg[rprev >= mid_r].sum() / seg.sum()), int((rprev >= mid_r).sum())

    sh0, nout0 = outer_share(S0)
    sh1, nout1 = outer_share(S1)

    main_res = {
        "uniform_air0": m0, "loose10_air0": m1,
        "diff_m": m1["est_m"] - m1["true_m"],
        "N_drop": m0["N"] - m1["N"],
        "true_drop_pct": 100 * (m1["true_m"] / m0["true_m"] - 1),
        "factor_last_wrap": float(fa["f"][-1]),
        "factor_mean_by_wrap": fa["mean_by_wrap"],
        "factor_mean_by_length": fa["mean_by_length"],
        "factor_harmonic_by_area": fa["harmonic_by_area"],
        "harmonic_times_uniform_pct": 100 * (fa["harmonic_by_area"] * (1 + m0["over_pct"] / 100) - 1),
        "integral_over_pct": integral_over_pct(0.1),
        "outer_half_length_share_uniform": sh0, "outer_half_wraps_uniform": nout0,
        "outer_half_length_share_loose10": sh1, "outer_half_wraps_loose10": nout1,
    }

    # 確かめ
    robust = []

    def add(name, roll, loose, air, how):
        m = measure(roll)
        fa_ = factors(roll, STD_T * (1 + air) * (1 + WRAP_SD * z))
        robust.append({"case": name, "loose": loose, "air": air, "how": how, "N": m["N"],
                       "true_m": m["true_m"], "est_m": m["est_m"], "over_pct": m["over_pct"],
                       "factor_mean_by_wrap": fa_["mean_by_wrap"], "factor_harmonic_by_area": fa_["harmonic_by_area"],
                       "integral_over_pct": integral_over_pct(loose) if air == 0 and how == "radius" else None})

    add("一様（すき間0）", S0, 0.0, 0.0, "radius")
    add("loose 0.05", std_roll(f, air=0.0, loose=0.05), 0.05, 0.0, "radius")
    add("loose 0.1（主な置き方）", S1, 0.1, 0.0, "radius")
    add("loose 0.2", std_roll(f, air=0.0, loose=0.2), 0.2, 0.0, "radius")
    add("loose 0.1・すき間2%", std_roll(f, air=0.02, loose=0.1), 0.1, 0.02, "radius")
    add("一様・すき間2%（決まった巻き）", std_roll(f), 0.0, 0.02, "radius")
    Ri, n_ass = loose_by_index(z, 0.1)
    add("loose 0.1・巻きの番号に比例", Ri, 0.1, 0.0, "index")

    # 図2のもと：loose を0〜0.2 で0.01刻み
    sweep = []
    for k in range(21):
        lo = round(k * 0.01, 2)
        r_ = std_roll(f, air=0.0, loose=lo)
        m = measure(r_)
        sweep.append({"loose": lo, "N": m["N"], "true_m": m["true_m"], "est_m": m["est_m"],
                      "over_pct": m["over_pct"], "integral_over_pct": integral_over_pct(lo)})

    # 図1のもと：巻きごとの送り（10巻きごとに間引かない。全巻き）
    per_wrap = []
    N0 = S0["N"]; rp0 = np.concatenate([[R0], S0["r"][:N0 - 1]])
    for i in range(max(S0["N"], S1["N"])):
        row = {"wrap": i + 1}
        row["r_prev_uniform_mm"] = float(rp0[i]) if i < N0 else None
        row["pitch_uniform_mm"] = float(S0["r"][i] - rp0[i]) if i < N0 else None
        row["r_prev_loose10_mm"] = float(fa["rprev"][i]) if i < S1["N"] else None
        row["pitch_loose10_mm"] = float(fa["p"][i]) if i < S1["N"] else None
        row["factor_loose10"] = float(fa["f"][i]) if i < S1["N"] else None
        per_wrap.append(row)

    run_sec = time.time() - t0
    out = {"field_check": fc, "main": main_res, "robust": robust, "index_proportional_N": n_ass,
           "sweep": sweep}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        keys = list(rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as fo:
            w = csv.writer(fo, lineterminator="\n")
            w.writerow(keys)
            for r in rows:
                w.writerow(["" if r[k] is None else (repr(r[k]) if isinstance(r[k], float) else r[k]) for k in keys])

    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "loose_sweep.csv", sweep)
    wcsv(DATA / "per_wrap_pitch.csv", per_wrap)

    # ---------- 図 ----------
    # 図1：巻きごとの送り（半径に対して）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(rp0 * 2, S0["r"][:N0] - rp0, color=GRAY, lw=0.6, alpha=0.8, label="一様（すき間0）")
    ax.plot(fa["rprev"] * 2, fa["p"], color=ORANGE, lw=0.6, alpha=0.8, label="外ほどゆるい（loose 0.1）")
    rr = np.linspace(R0, RR, 50)
    ax.plot(rr * 2, STD_T * (1 + 0.1 * (rr - R0) / (RR - R0)), color=INK, lw=1.6, label="ゆるみの置き方（ばらつきなし）")
    ax.axhline(STD_T, color=BLUE, lw=1.2, ls="--", label="見込みに使う厚さ 0.1mm")
    ax.set_xlim(70, 305)
    ax.set_ylim(0.085, 0.12)
    ax.set_xlabel("その巻きを巻く前の外の直径（mm）")
    ax.set_ylabel("1巻きで増える半径＝送り（mm）")
    ax.set_title("図1　外ほどゆるい巻きの送り（いちばん外で1.1倍）")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, f"a{NO}_pitch_by_diameter.png", SRC)

    # 図2：loose と多く出る割合
    lo = [s["loose"] for s in sweep]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(lo, [s["over_pct"] for s in sweep], "o-", color=ORANGE, ms=4, label="巻いて数えた（読み1mm・ばらつき3%）")
    ax.plot(lo, [s["integral_over_pct"] for s in sweep], "--", color=INK, lw=1.2, label="連続の近似（積分）")
    ax.plot(lo, [100 * l / 2 for l in lo], ":", color=GRAY, lw=1.4, label="送りの増えの半径での平均（loose÷2）")
    ax.axhline(0, color=GRAY, lw=0.6)
    i10 = lo.index(0.1)
    ax.annotate(f"loose 0.1：+{round_half_up(sweep[i10]['over_pct'], 3):.3f}%", (0.1, sweep[i10]["over_pct"]),
                xytext=(0.115, 3.2), fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xlabel("いちばん外での送りの増え（loose。0.1＝1割）")
    ax.set_ylabel("一様な厚さの見込み÷本当の長さ−1（%）")
    ax.set_title("図2　ゆるみが大きいほど見込みは多く出る")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, f"a{NO}_over_by_loose.png", SRC)

    # 図3：確かめの置き方
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = [r["case"] for r in robust]
    vals = [r["over_pct"] for r in robust]
    cols = [ORANGE if "主な" in n else (GRAY if r["loose"] == 0 else LIGHT) for n, r in zip(names, robust)]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=cols)
    for yy, v in zip(y, vals):
        ax.text(max(v, 0) + 0.15, yy, f"{round_half_up(v, 3):+.3f}%", va="center", ha="left", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-1.5, 14)
    ax.set_xlabel("一様な厚さ0.1mm の見込み÷本当の長さ−1（%）")
    ax.set_title("図3　置き方を変えた確かめ（決まった巻き、同じ乱数）")
    save(fig, f"a{NO}_checks.png", SRC)

    print(json.dumps({"all_equal": fc["all_equal"], "over_pct": m1["over_pct"], "N": m1["N"],
                      "run_sec": round(run_sec, 2)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
