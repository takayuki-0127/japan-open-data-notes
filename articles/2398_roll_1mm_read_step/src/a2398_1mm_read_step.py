"""2398 外の直径を1mm刻みで読むと、厚さ0.1mmの巻きの長さは何m刻みでしか分からないのか？（巻いた長さ）

企画134の共通の場（場の種2397）の決まった巻き（芯76mm・外300mm・厚さ0.1mm・すき間2%）。
「何m刻み」＝読みが300mm と301mm のときの輪の面積÷厚さの見込みの差。
読みの誤差（±刻みの半分）で見込みが動く幅と、決まった巻きで本当の外の直径を300mm と読んだ分も出す。
確かめに、共通の場の1,000巻の刻み、0.5mm・2mm 刻みの読み。場面の乱数は使わない（場面の種2398は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_rolls, std_roll, read_mm, est_len, field_check, q_inv, FIELD_EXPECTED,
                    STD_CORE, STD_T, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2398）。企画134の共通の場（乱数 seed 2397）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
        for x in rows:
            fh.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    f = make_field()
    got = field_check(f)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = std_roll(f)
    W = field_rolls(f)

    # ---- 主な比べ：決まった巻き、1mm 刻み ----
    e300 = float(est_len(300.0, STD_CORE, STD_T)); e301 = float(est_len(301.0, STD_CORE, STD_T))
    step = e301 - e300
    Dr = float(read_mm(S["D"]))
    est_read = float(est_len(Dr, STD_CORE, STD_T)); est_true = float(est_len(S["D"], STD_CORE, STD_T))
    lo = float(est_len(299.5, STD_CORE, STD_T)); hi = float(est_len(300.5, STD_CORE, STD_T))
    out["main"] = {"D": float(S["D"]), "D_read": Dr, "true_m": float(S["L"]) / 1000,
                   "est300_m": e300 / 1000, "est301_m": e301 / 1000, "step_m": step / 1000,
                   "step_pct_of_est300": 100 * step / e300,
                   "formula_piD_over_2t_m": np.pi * 300.0 / (2 * STD_T) / 1000,
                   "formula_pi_2D1_over_4t_m": np.pi * (2 * 300.0 + 1) / (4 * STD_T) / 1000,
                   "half_step_m": step / 2 / 1000,
                   "range_read300_low_m": (lo - e300) / 1000, "range_read300_high_m": (hi - e300) / 1000,
                   "read_err_m": (est_read - est_true) / 1000, "read_err_D_mm": Dr - float(S["D"]),
                   "est_trueD_m": est_true / 1000}

    # ---- 共通の場の1,000巻：1mm 刻みの見込みの刻み ----
    Drf = read_mm(W["D"])
    estf = est_len(Drf, f["core"], f["t"])
    fstep = est_len(Drf + 1, f["core"], f["t"]) - estf
    form = np.pi * (2 * Drf + 1) / (4 * f["t"])
    rerr = estf - est_len(W["D"], f["core"], f["t"])
    out["field"] = {"step_m": summ(fstep / 1000), "step_pct_of_est": summ(100 * fstep / estf),
                    "formula_max_abs_diff_mm": float(np.abs(fstep - form).max()),
                    "read_err_m": summ(rerr / 1000), "read_err_pct_of_true": summ(100 * rerr / W["L"]),
                    "read_err_over_half_step": summ(np.abs(rerr) / (fstep / 2)),
                    "n_rolls_step_over_5m": int((fstep > 5000).sum())}

    # ---- 確かめ：読みの刻み 0.5mm・1mm・2mm ----
    rob = []
    for st in (0.5, 1.0, 2.0):
        a = float(est_len(300.0, STD_CORE, STD_T)); b = float(est_len(300.0 + st, STD_CORE, STD_T))
        drs = float(read_mm(S["D"], st))
        er = float(est_len(drs, STD_CORE, STD_T)) - est_true
        Dr_s = read_mm(W["D"], st)
        fs = est_len(Dr_s + st, f["core"], f["t"]) - est_len(Dr_s, f["core"], f["t"])
        fe = est_len(Dr_s, f["core"], f["t"]) - est_len(W["D"], f["core"], f["t"])
        rob.append({"read_step_mm": st, "std_step_m": (b - a) / 1000, "std_half_step_m": (b - a) / 2000,
                    "std_D_read": drs, "std_read_err_m": er / 1000,
                    "field_step_q10_m": float(q_inv(fs, 0.1)) / 1000, "field_step_q50_m": float(q_inv(fs, 0.5)) / 1000,
                    "field_step_q90_m": float(q_inv(fs, 0.9)) / 1000, "field_step_max_m": float(fs.max()) / 1000,
                    "field_step_pct_q50": float(q_inv(100 * fs / est_len(Dr_s, f["core"], f["t"]), 0.5)),
                    "field_abs_read_err_mean_m": float(np.abs(fe).mean()) / 1000})
    out["robust"] = rob

    with open(RES / "a2398_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "rolls_step.csv", "w", encoding="utf-8") as fh:
        fh.write("roll,core_mm,t_mm,D_mm,D_read_mm,est_m,step_m,step_pct,read_err_m\n")
        for j in range(len(fstep)):
            fh.write(f"R{j + 1:04d},{int(f['core'][j])},{f['t'][j]:.6f},{W['D'][j]:.4f},{int(Drf[j])},{estf[j] / 1000:.6f},"
                     f"{fstep[j] / 1000:.6f},{100 * fstep[j] / estf[j]:.6f},{rerr[j] / 1000:.6f}\n")
    xs = np.round(np.arange(297.0, 303.0001, 0.05), 2)
    with open(DATA / "std_read_staircase.csv", "w", encoding="utf-8") as fh:
        fh.write("D_true_mm,D_read_mm,est_read_m,est_trueD_m\n")
        for x in xs:
            fh.write(f"{x:.2f},{int(read_mm(x))},{est_len(read_mm(x), STD_CORE, STD_T) / 1000:.6f},{est_len(x, STD_CORE, STD_T) / 1000:.6f}\n")

    # ---- 図1：読みの階段（決まった巻きの芯・厚さ） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(xs, est_len(read_mm(xs), STD_CORE, STD_T) / 1000, color=ORANGE, lw=1.6, drawstyle="steps-mid",
            label="1mm 刻みの読みで出した見込み")
    ax.plot(xs, est_len(xs, STD_CORE, STD_T) / 1000, color=BLUE, lw=1.0, ls="--", label="本当の外の直径で出した見込み")
    ax.axvline(S["D"], color=GRAY, lw=0.8, ls=":")
    ax.text(S["D"] + 0.06, 648.2, f"決まった巻きの本当の外の直径\n{S['D']:.3f}mm", fontsize=8, color=INK, va="bottom")
    ax.annotate("", xy=(300.75, e301 / 1000), xytext=(300.75, e300 / 1000), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text(300.85, (e300 + e301) / 2000, f"1段 {step / 1000:.3f}m", fontsize=9, va="center")
    ax.set_xlabel("本当の外の直径（mm）"); ax.set_ylabel("輪の面積÷厚さの見込み（m）")
    ax.set_title("芯76mm・厚さ0.1mm：読みが1mm 変わると見込みは1段飛ぶ")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, "a2398_staircase.png", SRC)

    # ---- 図2：1,000巻の1mm あたりの刻み ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    bins = np.logspace(np.log10(fstep.min() / 1000 * 0.9), np.log10(fstep.max() / 1000 * 1.1), 40)
    ax.hist(fstep / 1000, bins=bins, color=LIGHT, edgecolor=BLUE, lw=0.5)
    ax.set_xscale("log")
    tk = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(tk); ax.set_xticklabels([f"{v:g}" for v in tk]); ax.minorticks_off()
    ytop = ax.get_ylim()[1] * 1.22
    ax.set_ylim(0, ytop)
    for q, lab in [(0.1, "10%点"), (0.5, "中央値"), (0.9, "90%点")]:
        v = float(q_inv(fstep, q)) / 1000
        ax.axvline(v, color=ORANGE if q == 0.5 else GRAY, lw=1.0, ls="-" if q == 0.5 else "--")
        ax.text(v * 1.05, ytop * 0.98, f"{lab}\n{v:.3f}m", fontsize=8, va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_xlabel("読み1mm あたりの見込みの刻み（m、対数目盛り）"); ax.set_ylabel("巻き物の数")
    ax.set_title("共通の場の1,000巻：同じ1mm でも刻みは巻きごとに違う")
    save(fig, "a2398_field_step_hist.png", SRC)

    # ---- 図3：刻みと外の直径・厚さ ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    sc = ax.scatter(Drf, fstep / 1000, c=np.log10(f["t"]), cmap="viridis", s=8, alpha=0.8)
    ax.set_yscale("log")
    tk = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    ax.set_yticks(tk); ax.set_yticklabels([f"{v:g}" for v in tk]); ax.minorticks_off()
    cb = fig.colorbar(sc, ax=ax)
    cb.set_ticks(np.log10([0.05, 0.1, 0.2, 0.5, 1, 2])); cb.set_ticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
    cb.set_label("1枚の厚さ（mm）")
    ax.plot([300], [step / 1000], "*", color=ORANGE, ms=14, mec=INK, mew=0.6, label=f"決まった巻き（{step / 1000:.3f}m）")
    ax.set_xlabel("外の直径の読み（mm）"); ax.set_ylabel("読み1mm あたりの刻み（m、対数目盛り）")
    ax.set_title("太い巻き・薄い厚さほど1mm の刻みが粗い")
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)
    save(fig, "a2398_step_vs_D.png", SRC)

    print("sec", round(time.time() - t0, 2), "all_equal", got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
