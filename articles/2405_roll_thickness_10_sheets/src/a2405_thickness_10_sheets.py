"""2405 厚さを1枚だけ0.01mm刻みで測るのと、10枚重ねて測って10で割るのとで、長さの見込みのずれは何倍違うのか？（巻いた長さ）

企画134の共通の場（場の種2397）の1,000巻の1枚の厚さ t_j を使う。
1枚ずつの厚さ＝t_j×(1＋0.03z)。z は場面の種2405 で rng.standard_normal((1000, 10))（行が巻き物、列が1〜10枚目）。
確かめの20枚重ねでは、続けて rng.standard_normal((1000, 10)) を引き、11〜20枚目に使う。
1枚で測る＝1枚目を0.01mm に四捨五入。n 枚重ね＝n 枚の合計を0.01mm に四捨五入して n で割る。
長さの見込みのずれ＝t_j÷測った厚さ−1（見込みは厚さに反比例）。「何倍」＝ずれの絶対値の平均の比。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, read_mm, q_inv, FIELD_EXPECTED, WRAP_SD,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2405）。企画134の共通の場（乱数 seed 2397）、場面の乱数 seed 2405"
STEP = 0.01      # 厚さの読みの刻み（mm）
THIN = 0.2       # 薄い巻き・厚い巻きの境（mm）


def measure(sheets, n, rounding=True):
    """n 枚重ねて測り n で割った厚さ（rounding=False なら読みの刻みなし）"""
    s = sheets[:, :n].sum(axis=1)
    if rounding:
        s = read_mm(s, STEP)
    return s / n


def stats(err):
    a = np.abs(err)
    return {"mae_pct": float(100 * a.mean()), "rms_pct": float(100 * np.sqrt((err ** 2).mean())),
            "mean_pct": float(100 * err.mean()), "max_abs_pct": float(100 * a.max()),
            "q90_abs_pct": float(100 * q_inv(a, 0.9)), "share_over_1pct": float(100 * np.mean(a > 0.01))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field()
    t = f["t"]
    del f
    rng = np.random.default_rng(2405)
    z10 = rng.standard_normal((1000, 10))
    z20 = np.hstack([z10, rng.standard_normal((1000, 10))])
    sheets = t[:, None] * (1 + WRAP_SD * z20)

    t1 = measure(sheets, 1); t10 = measure(sheets, 10)
    e1 = t / t1 - 1; e10 = t / t10 - 1
    thin = t < THIN
    s1, s10 = stats(e1), stats(e10)
    main_ = {"n_rolls": int(len(t)), "one": s1, "ten": s10,
             "ratio_mae": s1["mae_pct"] / s10["mae_pct"], "ratio_rms": s1["rms_pct"] / s10["rms_pct"],
             "formula_ratio_reading_only": 10.0, "formula_ratio_spread_only": float(np.sqrt(10)),
             "t_min": float(t.min()), "t_max": float(t.max()),
             "share_t1_exact_pct": float(100 * np.mean(e1 == 0)), "share_t10_exact_pct": float(100 * np.mean(e10 == 0))}
    groups = []
    for name, m in [("全部", np.ones_like(thin)), ("薄い巻き（0.2mm 未満）", thin), ("厚い巻き（0.2mm 以上）", ~thin)]:
        a1, a10 = stats(e1[m]), stats(e10[m])
        groups.append({"group": name, "n": int(m.sum()), "mae1_pct": a1["mae_pct"], "mae10_pct": a10["mae_pct"],
                       "ratio_mae": a1["mae_pct"] / a10["mae_pct"], "rms1_pct": a1["rms_pct"], "rms10_pct": a10["rms_pct"],
                       "ratio_rms": a1["rms_pct"] / a10["rms_pct"], "max1_pct": a1["max_abs_pct"], "max10_pct": a10["max_abs_pct"]})
    main_["groups"] = groups
    out["main"] = main_

    # ---- 確かめ：重ねる枚数、読みの刻みだけ・厚さのばらつきだけに分ける ----
    flat = np.repeat(t[:, None], 20, axis=1)      # ばらつきなし（読みの刻みだけ）
    rob = []
    for n in [1, 5, 10, 20]:
        eb = t / measure(sheets, n) - 1
        er = t / measure(flat, n) - 1
        ev = t / measure(sheets, n, rounding=False) - 1
        rob.append({"sheets": n, "mae_both_pct": float(100 * np.abs(eb).mean()), "rms_both_pct": float(100 * np.sqrt((eb ** 2).mean())),
                    "mae_reading_only_pct": float(100 * np.abs(er).mean()), "mae_spread_only_pct": float(100 * np.abs(ev).mean()),
                    "max_both_pct": float(100 * np.abs(eb).max()),
                    "mae_both_thin_pct": float(100 * np.abs(eb[thin]).mean()), "mae_both_thick_pct": float(100 * np.abs(eb[~thin]).mean())})
    for r in rob:
        r["ratio_both_vs_1"] = rob[0]["mae_both_pct"] / r["mae_both_pct"]
        r["ratio_reading_only_vs_1"] = rob[0]["mae_reading_only_pct"] / r["mae_reading_only_pct"]
        r["ratio_spread_only_vs_1"] = rob[0]["mae_spread_only_pct"] / r["mae_spread_only_pct"]
        r["formula_ratio_n"] = float(r["sheets"])
        r["formula_ratio_sqrt_n"] = float(np.sqrt(r["sheets"]))
    out["by_sheets"] = rob
    print("calc", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2405_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fp:
            ks = list(rows[0].keys()); fp.write(",".join(ks) + "\n")
            for x in rows:
                fp.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_sheets.csv", rob)
    wcsv(RES / "by_group.csv", groups)
    with open(DATA / "rolls_thickness.csv", "w", encoding="utf-8") as fp:
        fp.write("roll,t_mm,t_one_mm,t_ten_mm,err_one_pct,err_ten_pct\n")
        for j in range(len(t)):
            fp.write(f"R{j + 1:04d},{t[j]:.6f},{t1[j]:.6f},{t10[j]:.6f},{100 * e1[j]:.6f},{100 * e10[j]:.6f}\n")

    # ---- 図1：ずれの絶対値の平均（全部・薄い巻き・厚い巻き） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(3); w = 0.36
    v1 = [g["mae1_pct"] for g in groups]; v10 = [g["mae10_pct"] for g in groups]
    ax.bar(x - w / 2, v1, w, color=ORANGE, label="1枚を0.01mm刻みで測る")
    ax.bar(x + w / 2, v10, w, color=BLUE, label="10枚重ねて測り10で割る")
    for i in range(3):
        ax.text(x[i] - w / 2, v1[i] + 0.08, f"{v1[i]:.3f}%", ha="center", fontsize=8.5)
        ax.text(x[i] + w / 2, v10[i] + 0.08, f"{v10[i]:.3f}%", ha="center", fontsize=8.5)
        ax.text(x[i], max(v1[i], v10[i]) + 0.55, f"{groups[i]['ratio_mae']:.3f}倍", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{g['group']}\n{g['n']:,}巻" for g in groups], fontsize=9)
    ax.set_ylim(0, max(v1) * 1.3); ax.set_ylabel("長さの見込みのずれの絶対値の平均（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("10枚重ねると、ずれは3.8倍ほど小さい（薄い巻きほど大きく縮む）")
    save(fig, "a2405_mae_by_group.png", SRC)

    # ---- 図2：1枚の厚さとずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.scatter(t, 100 * e1, s=6, color=ORANGE, alpha=0.6, label="1枚を0.01mm刻みで測る")
    ax.scatter(t, 100 * e10, s=6, color=BLUE, alpha=0.7, label="10枚重ねて測り10で割る")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(THIN, color=GRAY, lw=0.8, ls="--")
    ax.text(THIN * 1.03, 100 * e1.max() * 0.92, "0.2mm", fontsize=8.5, color=GRAY)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.set_xlabel("1枚の厚さ（mm、対数目盛）"); ax.set_ylabel("長さの見込みのずれ（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", markerscale=2.5)
    ax.set_title("薄い巻きほど、0.01mm の刻みが厚さに対して大きい（1,000巻）")
    save(fig, "a2405_err_vs_thickness.png", SRC)

    # ---- 図3：重ねる枚数と縮み方 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ns = np.array([r["sheets"] for r in rob])
    for key, col, lab in [("mae_reading_only_pct", GREEN, "読みの刻みの分だけ（厚さのばらつき0）"),
                          ("mae_both_pct", INK, "両方（この記事の置き方）"),
                          ("mae_spread_only_pct", ORANGE, "厚さのばらつきの分だけ（刻みなし）")]:
        v = np.array([r[key] for r in rob])
        ax.plot(ns, v, "o-", color=col, label=lab, ms=5)
    rd0 = rob[0]["mae_reading_only_pct"]; sp0 = rob[0]["mae_spread_only_pct"]
    nn = np.linspace(1, 20, 50)
    ax.plot(nn, rd0 / nn, ls=":", color=GREEN, lw=1, label="式：1枚の値÷枚数")
    ax.plot(nn, sp0 / np.sqrt(nn), ls=":", color=ORANGE, lw=1, label="式：1枚の値÷√枚数")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 5, 10, 20]); ax.set_xticklabels(["1", "5", "10", "20"])
    yt = [0.05, 0.1, 0.2, 0.5, 1, 2, 3]
    ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt]); ax.minorticks_off()
    ax.set_xlabel("重ねる枚数（対数目盛）"); ax.set_ylabel("ずれの絶対値の平均（%、対数目盛）")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("刻みの分は枚数分の1、ばらつきの分は√枚数分の1に縮む")
    save(fig, "a2405_by_sheets.png", SRC + "。1,000巻の平均")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
