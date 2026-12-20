"""2480 仕上がりの許容差±0.5mmの部品で、板の厚さのばらつきを±3%から±1%に減らすと、外れる部品は何%から何%になるのか？（曲げの伸び）

企画140の共通の場（場の種2469）の20種・10,000個ずつの乱数を使う。主に P04（厚さ5mm・丸み6mm・90度8か所）。
厚さのばらつきを thick_sd＝0.01（±3%）・2/300（±2%）・1/300（±1%）に掛け直し（同じ乱数）、
仕上がりの長さ（外の寸法の合計）が図面から ±0.5mm を外れる個数の割合を数える。位置のずれは共通の場のまま（仕上がりの長さには効かない）。
場面の乱数は使わない（場面の種2480は使わない）。場の作り直しは make_field(seed=248001〜248005)。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, finished, cut_length, bend_ded, field_check, q_inv, FIELD_EXPECTED, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2480）。企画140の共通の場（乱数 seed 2469）"
LEVELS = [(3, 3 / 300), (2, 2 / 300), (1, 1 / 300)]     # ±% と標準偏差の割合
FOCUS = ("P04", "P02", "P16")


def total_err(p, zt, zp, sd, **kw):
    return finished(p, zt, zp, thick_sd=sd, **kw).sum(1) - float(np.sum(p["F"]))


def formula(p, sd, tol=TOL):
    """式の見込み：仕上がりの長さ−図面 ≒ n×(dD/dt)×t×sd×z（厚さの1次の近似）。
    標準偏差 = n×|dD/dt|×t×sd、外れる割合 = 左右対称の山の形での |z| > tol÷標準偏差 の割合"""
    h = 1e-6
    dDdt = float((bend_ded(90.0, p["r"], p["t"] + h) - bend_ded(90.0, p["r"], p["t"] - h)) / (2 * h))
    s = p["n"] * abs(dDdt) * p["t"] * sd
    return dDdt, s, 100 * math.erfc(tol / s / math.sqrt(2))


def spread(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": float(q_inv(x, 0.00135)), "q99865": float(q_inv(x, 0.99865)),
            "min": float(x.min()), "max": float(x.max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    P = {p["name"]: i for i, p in enumerate(parts)}

    # 主な値：P04・P02・P16 の外れる割合
    main_ = {}
    for nm in FOCUS:
        i = P[nm]; p = parts[i]
        d = {"n": p["n"], "t": p["t"], "r": p["r"]}
        for pct, sd in LEVELS:
            e = total_err(p, zt[i], zp[i], sd)
            dDdt, fs, fo = formula(p, sd)
            d[f"pm{pct}"] = {"out_pct": float(100 * (np.abs(e) > TOL).mean()), "out_n": int((np.abs(e) > TOL).sum()),
                             "out_pct_long": float(100 * (e > TOL).mean()), "out_pct_short": float(100 * (e < -TOL).mean()),
                             **spread(e), "formula_sd": fs, "formula_out_pct": fo}
        d["dD_dt"] = dDdt
        main_[nm] = d
    # 20種全体
    by_part = []
    for i, p in enumerate(parts):
        row = {"part": p["name"], "n": p["n"], "t": p["t"], "r": p["r"]}
        for pct, sd in LEVELS:
            e = total_err(p, zt[i], zp[i], sd)
            row[f"out_n_pm{pct}"] = int((np.abs(e) > TOL).sum())
            row[f"sd_pm{pct}"] = float(e.std())
        by_part.append(row)
    main_["all20"] = {f"pm{pct}": int(sum(r[f"out_n_pm{pct}"] for r in by_part)) for pct, _ in LEVELS}
    main_["all20"]["pieces"] = 20 * zt.shape[1]
    main_["all20"]["parts_with_out"] = {f"pm{pct}": int(sum(r[f"out_n_pm{pct}"] > 0 for r in by_part)) for pct, _ in LEVELS}
    # 位置のずれは仕上がりの長さに効かないことの確かめ
    i4 = P["P04"]
    main_["pos_effect_max_abs"] = float(np.abs(total_err(parts[i4], zt[i4], zp[i4], 0.01) - total_err(parts[i4], zt[i4], zp[i4], 0.01, pos_sd=0)).max())
    out["main"] = main_
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ：許容差、場の作り直し ----
    rob = []
    for tol in (0.3, 0.5, 1.0):
        for nm in FOCUS + ("all20",):
            row = {"variant": f"許容差 ±{tol}mm", "kind": "tol", "seed": 2469, "tol": tol, "target": nm}
            for pct, sd in LEVELS:
                if nm == "all20":
                    row[f"out_pm{pct}"] = float(sum(int((np.abs(total_err(p, zt[i], zp[i], sd)) > tol).sum()) for i, p in enumerate(parts)))
                else:
                    i = P[nm]
                    row[f"out_pm{pct}"] = float(100 * (np.abs(total_err(parts[i], zt[i], zp[i], sd)) > tol).mean())
            rob.append(row)
    for k in range(1, 6):
        sd_seed = 2480 * 100 + k
        pp, zt2, zp2 = make_field(seed=sd_seed)
        # P04 の形はそのまま、新しい場の P04 の位置（4番目）の乱数を当てる。P02 は形が同じ
        for nm in ("P04", "P02", "all20"):
            row = {"variant": f"場を作り直す（seed {sd_seed}）", "kind": "seed", "seed": sd_seed, "tol": TOL, "target": nm}
            for pct, sd in LEVELS:
                if nm == "all20":
                    row[f"out_pm{pct}"] = float(sum(int((np.abs(total_err(p, zt2[i], zp2[i], sd)) > TOL).sum()) for i, p in enumerate(pp)))
                else:
                    i = P[nm]
                    row[f"out_pm{pct}"] = float(100 * (np.abs(total_err(parts[i], zt2[i], zp2[i], sd)) > TOL).mean())
            rob.append(row)
    out["robust"] = rob
    # ---- ばらつきの幅を細かく変える（図3） ----
    sweep = []
    for pm in np.round(np.arange(0.5, 3.001, 0.25), 2):
        sd = pm / 300
        row = {"pm_pct": float(pm)}
        for nm in FOCUS:
            i = P[nm]
            row[f"{nm}_out_pct"] = float(100 * (np.abs(total_err(parts[i], zt[i], zp[i], sd)) > TOL).mean())
            row[f"{nm}_formula_out_pct"] = formula(parts[i], sd)[2]
        sweep.append(row)
    out["sweep"] = sweep
    print("robust", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2480_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_part.csv", by_part)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "sweep_out_pct.csv", sweep)

    # ---- 図1：±3%・±2%・±1% の外れる割合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    xs = np.arange(3); w = 0.26
    for j, (pct, sd) in enumerate(LEVELS):
        v = [main_[nm][f"pm{pct}"]["out_pct"] for nm in FOCUS]
        ax.bar(xs + (j - 1) * w, v, width=w, color=[ORANGE, GRAY, BLUE][j], label=f"厚さ ±{pct}%")
        for x, vv in zip(xs + (j - 1) * w, v):
            ax.text(x, vv + 0.6, f"{vv:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{nm}\n（厚さ{parts[P[nm]]['t']:g}mm・丸み{parts[P[nm]]['r']:g}mm・{parts[P[nm]]['n']}か所）" for nm in FOCUS], fontsize=9)
    ax.set_ylabel("±0.5mm を外れる割合（%、10,000個）")
    ax.set_ylim(0, 45)
    ax.set_title("厚さのばらつきを±3%から±1%に減らすと、P04 の外れは39.98%から1.28%に")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2480_out_pct.png", SRC)

    # ---- 図2：P04 の仕上がりの長さの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bins = np.linspace(-1.6, 1.6, 81)
    for (pct, sd), c, a in zip(LEVELS, [ORANGE, GRAY, BLUE], [0.55, 0.55, 0.75]):
        e = total_err(parts[i4], zt[i4], zp[i4], sd)
        ax.hist(e, bins=bins, color=c, alpha=a, label=f"厚さ ±{pct}%（外れ {main_['P04'][f'pm{pct}']['out_pct']:.2f}%）")
    for x in (-TOL, TOL):
        ax.axvline(x, color=INK, lw=1, ls="--")
    ax.text(TOL + 0.03, ax.get_ylim()[1] * 0.92, "許容差 ±0.5mm", fontsize=8.5)
    ax.set_xlabel("P04 の仕上がりの長さ−図面（mm）")
    ax.set_ylabel("個数（10,000個のうち）")
    ax.set_title("P04：ばらつきを減らすと山が細くなり、±0.5mm の外が減る")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    save(fig, "a2480_p04_hist.png", SRC)

    # ---- 図3：ばらつきの幅と外れる割合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    pms = [r["pm_pct"] for r in sweep]
    for nm, c in zip(FOCUS, [ORANGE, BLUE, GREEN]):
        ax.plot(pms, [r[f"{nm}_out_pct"] for r in sweep], "o-", color=c, ms=4, label=f"{nm}（10,000個で数えた値）")
        ax.plot(pms, [r[f"{nm}_formula_out_pct"] for r in sweep], ":", color=c, lw=1.3)
    ax.plot([], [], ":", color=GRAY, label="式の見込み（厚さの1次の近似）")
    ax.set_xlabel("板の厚さのばらつき（±%、標準偏差の3倍）")
    ax.set_ylabel("±0.5mm を外れる割合（%）")
    ax.set_xlim(0.4, 3.1); ax.set_ylim(0, 45)
    ax.set_title("外れる割合は、ばらつきの幅に比例せず、ある幅から急に増える")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    save(fig, "a2480_sweep.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
