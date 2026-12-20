"""2406 厚さ2mmの電線を巻くと、巻きの数を数えて1巻きずつ足す見込みと、輪の面積を厚さで割る見込みとは何%違うのか？（巻いた長さ）

企画134の共通の場（場の種2397）の決まった巻き（芯76mm・外300mm、巻きごとのばらつきは z_std）を、
厚さ2mm・すき間0 で巻く。
「巻きの数を数えて1巻きずつ足す見込み」＝巻きの数 N を数え、各巻きの内側の周（その巻きを巻く前の外の周 2πr_{i−1}）を足した値。
外側の周（2πr_i）で足した値も並べる。「輪の面積÷厚さ」＝外の直径の読み（1mm 刻み）と2mm で出した値。
本当の長さ＝真ん中の周の合計（共通の場の作りどおり）。この場面は場面の乱数を使わない（場面の種2406は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, std_roll, field_check, read_mm, est_len, FIELD_EXPECTED, STD_CORE, STD_OUTER,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2406）。企画134の共通の場の決まった巻き（乱数 seed 2397）"
R0 = STD_CORE / 2


def count_sums(f, t, air=0.0):
    s = std_roll(f, t=t, air=air)
    N = int(s["N"]); r = s["r"][:N]; rprev = np.concatenate([[R0], r[:-1]])
    inner = float((2 * np.pi * rprev).sum()); outer = float((2 * np.pi * r).sum())
    L = float(s["L"]); D = float(s["D"]); Dr = float(read_mm(D))
    area = float(est_len(Dr, STD_CORE, t)); area_exactD = float(est_len(D, STD_CORE, t))
    return {"t_mm": float(t), "air": float(air), "N": N, "D_true_mm": D, "D_read_mm": Dr,
            "true_m": L / 1000, "area_m": area / 1000, "area_exactD_m": area_exactD / 1000,
            "inner_m": inner / 1000, "outer_m": outer / 1000,
            "inner_minus_true_m": (inner - L) / 1000, "outer_minus_true_m": (outer - L) / 1000,
            "area_vs_inner_pct": 100 * (area / inner - 1), "area_vs_outer_pct": 100 * (area / outer - 1),
            "inner_vs_area_pct": 100 * (inner / area - 1),
            "area_vs_true_pct": 100 * (area / L - 1), "area_exactD_vs_true_pct": 100 * (area_exactD / L - 1),
            "inner_vs_true_pct": 100 * (inner / L - 1), "outer_vs_true_pct": 100 * (outer / L - 1),
            "formula_t_over_r0R_pct": 100 * t / (R0 + D / 2),
            "exact_pi_build_over_L_pct": 100 * np.pi * (D / 2 - R0) / L}, s


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field()

    m2, s2 = count_sums(f, 2.0)
    out["main"] = m2
    rob = [count_sums(f, t)[0] for t in [0.1, 0.5, 1.0]] + [m2, count_sums(f, 2.0, air=0.02)[0]]
    out["robust"] = rob
    grid = [count_sums(f, round(t, 2))[0] for t in np.arange(0.1, 2.0001, 0.1)]
    out["grid"] = grid
    print("calc", round(time.time() - t0, 2))

    with open(RES / "a2406_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fp:
            ks = list(rows[0].keys()); fp.write(",".join(ks) + "\n")
            for x in rows:
                fp.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_thickness.csv", grid)
    N = m2["N"]; r = s2["r"][:N]; rprev = np.concatenate([[R0], r[:-1]]); p = r - rprev
    with open(DATA / "turns_2mm.csv", "w", encoding="utf-8") as fp:
        fp.write("turn,r_before_mm,r_after_mm,pitch_mm,inner_mm,middle_mm,outer_mm\n")
        for i in range(N):
            fp.write(f"{i + 1},{rprev[i]:.6f},{r[i]:.6f},{p[i]:.6f},{2 * np.pi * rprev[i]:.6f},{s2['seg'][i]:.6f},{2 * np.pi * r[i]:.6f}\n")

    # ---- 図1：厚さ2mm の4つの長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    lab = ["内側の周で\n1巻きずつ足す", "本当の長さ\n（真ん中の周）", f"輪の面積÷厚さ\n（読み{m2['D_read_mm']:.0f}mm）", "外側の周で\n1巻きずつ足す"]
    v = [m2["inner_m"], m2["true_m"], m2["area_m"], m2["outer_m"]]
    pc = [m2["inner_vs_true_pct"], 0.0, m2["area_vs_true_pct"], m2["outer_vs_true_pct"]]
    ax.bar(range(4), v, color=[ORANGE, GRAY, BLUE, LIGHT], width=0.6)
    for i in range(4):
        tx = f"{v[i]:.3f}m" + ("" if i == 1 else f"\n（本当の{pc[i]:+.3f}%）")
        ax.text(i, v[i] + 0.4, tx, ha="center", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(30, 35); ax.set_ylabel("長さ（m）。縦軸は30m から")
    ax.set_title(f"厚さ2mm・{N}巻き：輪の面積÷厚さは内側の周で足した見込みより{m2['area_vs_inner_pct']:.3f}%長い", fontsize=12)
    save(fig, "a2406_four_lengths.png", SRC + "。厚さ2mm・すき間0")

    # ---- 図2：厚さと違い ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    tt = [g["t_mm"] for g in grid]
    ax.plot(tt, [g["inner_vs_true_pct"] for g in grid], "o-", color=ORANGE, ms=4, label="内側の周で足す（本当との比）")
    ax.plot(tt, [g["outer_vs_true_pct"] for g in grid], "o-", color=LIGHT, ms=4, label="外側の周で足す（本当との比）")
    ax.plot(tt, [g["area_vs_true_pct"] for g in grid], "o-", color=BLUE, ms=4, label="輪の面積÷厚さ（本当との比）")
    ax.plot(tt, [-g["formula_t_over_r0R_pct"] for g in grid], ls=":", color=INK, lw=1.2, label="式：−t÷(r0＋R)")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("厚さ（mm、すき間0）"); ax.set_ylabel("本当の長さとの違い（%）")
    ax.set_xlim(0, 2.1)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("内側・外側の周で足す差は厚さにほぼ比例して広がる")
    save(fig, "a2406_by_thickness.png", SRC + "。芯76mm・外300mm、厚さ0.1〜2mm")

    # ---- 図3：巻きを重ねるごとの、内側の周で足した長さと本当の長さの差 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    seg = s2["seg"][:N]
    gap_inner = np.cumsum(2 * np.pi * rprev - seg)
    gap_outer = np.cumsum(2 * np.pi * r - seg)
    k = np.arange(1, N + 1)
    ax.plot(k, gap_inner / 1000, color=ORANGE, lw=2, label="内側の周で足した長さ−本当の長さ")
    ax.plot(k, gap_outer / 1000, color=LIGHT, lw=2, label="外側の周で足した長さ−本当の長さ")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.text(N, gap_inner[-1] / 1000 - 0.04, f"{gap_inner[-1] / 1000:.3f}m", ha="right", va="top", fontsize=9, color=ORANGE)
    ax.text(N, gap_outer[-1] / 1000 + 0.04, f"+{gap_outer[-1] / 1000:.3f}m", ha="right", va="bottom", fontsize=9, color=BLUE)
    ax.set_xlabel("巻きの番号（1巻き目から）"); ax.set_ylabel("差の累計（m）")
    ax.set_ylim(-0.5, 0.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1巻きごとに π×厚さ（約6.3mm）ずつ差がたまる")
    save(fig, "a2406_gap_by_turn.png", SRC + "。厚さ2mm・すき間0")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
