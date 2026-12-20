"""2470 内の寸法を足した長さで切ると仕上がりは何mm短くなり、外と内の真ん中の寸法で切るとどうなるのか？（曲げの伸び）

企画140の共通の場（場の種2469）の P01（厚さ2mm・丸み2mm・90度1か所・外の寸法50＋50mm）を、
内の寸法の合計（cut_length(p,"inner")＝96mm）と外と内の真ん中の寸法の合計（"middle"＝98mm）で切ったときの、
仕上がりの長さ−100mm を、呼びの厚さの値と10,000個で数える。比べに外の寸法の合計（"outer"）と本当の切る長さも並べる。
確かめ：厚さ0.5〜6mm で丸み2mm のまま（長い・短いが入れかわる厚さを探す）、丸み1〜6mm（厚さ2mm）。
場面の乱数は使わない（場面の種2470は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, finished, cut_length, bend_ded, k_true, q_inv,
                    FIELD_EXPECTED, T_LIST, TOL, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2470
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の板金の部品（企画140の共通の場、乱数 seed 2469）"
METHODS = [("inner", "内の寸法の合計"), ("middle", "外と内の真ん中の合計"), ("outer", "外の寸法の合計"), ("true", "本当の切る長さ")]


def band(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": float(q_inv(x, 0.00135)),
            "q99865": float(q_inv(x, 0.99865)), "min": float(x.min()), "max": float(x.max())}


def one(p, zt, zp, method):
    L = cut_length(p, method)
    S = float(np.sum(p["F"]))
    e = finished(p, zt, zp, L=L).sum(axis=1) - S
    nominal = L - cut_length(p, "true")          # 呼びの厚さでの 仕上がり−図面（＝L−本当の切る長さ）
    return {"cut_method": method, "cut_len": L, "nominal_err": float(nominal), "err": band(e),
            "out_tol": int((np.abs(e) > TOL).sum())}, e


def inner_zero_thickness(r=2.0, lo=1.0, hi=1.5):
    """丸み r・90度で、内の寸法の合計で切ったときの呼びの値 D−2t が0になる厚さ（二分法）"""
    f = lambda t: float(bend_ded(90.0, r, t)) - 2 * t
    assert f(lo) > 0 > f(hi)
    for _ in range(80):
        m = (lo + hi) / 2
        if f(m) > 0:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    p = parts[0]
    D = float(bend_ded(90.0, p["r"], p["t"]))

    res, errs = {}, {}
    for m, _ in METHODS:
        res[m], errs[m] = one(p, zt[0], zp[0], m)
    out["main"] = {"part": "P01", "F": p["F"], "t": p["t"], "r": p["r"], "ded": D,
                   "formula_inner": D - 2 * p["t"], "formula_middle": D - p["t"], "formula_outer": D,
                   "by_method": res}

    # ---- 確かめ1：厚さ0.5〜6mm、丸み2mm のまま ----
    by_t = []
    for t in T_LIST:
        q = dict(p, t=float(t))
        row = {"t": float(t), "r": p["r"], "r_over_t": p["r"] / float(t), "k": float(k_true(p["r"], t)),
               "ded": float(bend_ded(90.0, p["r"], t))}
        for m in ["inner", "middle"]:
            s, _ = one(q, zt[0], zp[0], m)
            row[f"{m}_nominal"] = s["nominal_err"]; row[f"{m}_mean"] = s["err"]["mean"]
            row[f"{m}_q00135"] = s["err"]["q00135"]; row[f"{m}_q99865"] = s["err"]["q99865"]
            row[f"{m}_out_tol"] = s["out_tol"]
        by_t.append(row)
    t0_inner = inner_zero_thickness()
    # ---- 確かめ2：丸み1〜6mm、厚さ2mm ----
    by_r = []
    for r in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        q = dict(p, r=r)
        row = {"t": p["t"], "r": r, "k": float(k_true(r, p["t"])), "ded": float(bend_ded(90.0, r, p["t"]))}
        for m in ["inner", "middle"]:
            s, _ = one(q, zt[0], zp[0], m)
            row[f"{m}_nominal"] = s["nominal_err"]; row[f"{m}_mean"] = s["err"]["mean"]
            row[f"{m}_out_tol"] = s["out_tol"]
        by_r.append(row)
    out["by_thickness_r2"] = by_t
    out["inner_zero_thickness_r2"] = t0_inner
    out["by_radius_t2"] = by_r

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    mrows = [{"method": m, "cut_len": res[m]["cut_len"], "nominal_err": res[m]["nominal_err"], "mean_err": res[m]["err"]["mean"],
              "q00135": res[m]["err"]["q00135"], "q99865": res[m]["err"]["q99865"], "min": res[m]["err"]["min"],
              "max": res[m]["err"]["max"], "out_tol": res[m]["out_tol"]} for m, _ in METHODS]
    wcsv(RES / "p01_by_method.csv", mrows)
    wcsv(RES / "by_thickness_r2.csv", by_t)
    wcsv(RES / "by_radius_t2.csv", by_r)
    with open(DATA / "p01_err_pieces.csv", "w", encoding="utf-8") as f:
        f.write("piece," + ",".join(f"err_{m}_cut" for m, _ in METHODS) + "\n")
        for i in range(len(errs["inner"])):
            f.write(f"{i + 1}," + ",".join(f"{errs[m][i]:.6f}" for m, _ in METHODS) + "\n")

    # ---- 図1：切り方ごとの仕上がりの長さ−100mm ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    cols = {"inner": BLUE, "middle": GREEN, "outer": ORANGE, "true": GRAY}
    ax.axvspan(-TOL, TOL, color=LIGHT, alpha=0.35, zorder=0)
    for i, (m, lab) in enumerate(METHODS):
        r = res[m]
        y = len(METHODS) - 1 - i
        ax.plot([r["err"]["min"], r["err"]["max"]], [y, y], color=cols[m], lw=1.2)
        ax.plot([r["err"]["q00135"], r["err"]["q99865"]], [y, y], color=cols[m], lw=9, solid_capstyle="butt", alpha=0.8)
        ax.text(r["err"]["max"] + 0.08, y, f"{r['nominal_err']:+.4f}mm（切る長さ {r['cut_len']:.4f}mm）", va="center", fontsize=9)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(METHODS))); ax.set_yticklabels([lab for _, lab in METHODS][::-1])
    ax.set_xlim(-1, 7.2)
    ax.set_xlabel("仕上がりの長さ − 図面の合計100mm（mm）")
    ax.set_title("P01 を4通りの長さで切る（太線：0.135%点〜99.865%点、細線：最小〜最大）", fontsize=11)
    ax.text(0.03, -0.75, "水色の帯：許容差 ±0.5mm", fontsize=8.5, color=BLUE)
    ax.set_ylim(-0.9, len(METHODS) - 0.4)
    save(fig, "a2470_by_method.png", SRC + "。10,000個、厚さ±3%・位置±0.2mm（標準偏差の3倍）")

    # ---- 図2：厚さを変える（丸み2mm） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = np.array([r["t"] for r in by_t])
    ax.axhspan(-TOL, TOL, color=LIGHT, alpha=0.35, zorder=0)
    ax.axhline(0, color=INK, lw=0.8)
    for m, lab, c in [("inner", "内の寸法の合計で切る", BLUE), ("middle", "外と内の真ん中で切る", GREEN)]:
        ax.plot(x, [r[f"{m}_nominal"] for r in by_t], "o-", color=c, label=lab + "（呼びの値）")
        ax.fill_between(x, [r[f"{m}_q00135"] for r in by_t], [r[f"{m}_q99865"] for r in by_t], color=c, alpha=0.2)
    ax.axvline(t0_inner, color=BLUE, lw=0.8, ls="--")
    ax.text(t0_inner + 0.08, -2.0, f"内の寸法で0になる\n厚さ {t0_inner:.3f}mm", fontsize=8.5, color=BLUE)
    ax.set_xlabel("板の厚さ（mm）。内側の丸みは2mm のまま")
    ax.set_ylabel("仕上がりの長さ − 外の寸法の合計（mm）")
    ax.set_title("丸み2mm のまま厚さを変えると、内の寸法は長い・短いが入れかわる", fontsize=11.5)
    ax.text(5.9, 0.55, "許容差 ±0.5mm", fontsize=8.5, color=BLUE, ha="right")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2470_by_thickness.png", SRC + "。90度1か所、外の寸法50＋50mm。帯は10,000個の0.135%点〜99.865%点")

    # ---- 図3：丸みを変える（厚さ2mm） ----
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.array([r["r"] for r in by_r])
    ax.axhspan(-TOL, TOL, color=LIGHT, alpha=0.35, zorder=0)
    ax.axhline(0, color=INK, lw=0.8)
    for m, lab, c in [("inner", "内の寸法の合計で切る", BLUE), ("middle", "外と内の真ん中で切る", GREEN)]:
        ax.plot(x, [r[f"{m}_nominal"] for r in by_r], "o-", color=c, label=lab)
        for xx, r in zip(x, by_r):
            ax.text(xx, r[f"{m}_nominal"] + 0.15, f"{r[f'{m}_nominal']:+.2f}", ha="center", fontsize=8, color=c)
    ax.set_xlabel("内側の丸み（mm）。厚さ2mm")
    ax.set_ylabel("仕上がりの長さ − 外の寸法の合計（mm）")
    ax.set_title("厚さ2mm で丸みを変える（呼びの厚さの値）", fontsize=11.5)
    ax.set_ylim(-1.8, 3.8)
    ax.text(6.2, -0.75, "水色の帯：許容差 ±0.5mm", fontsize=8.5, color=BLUE, ha="right")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2470_by_radius.png", SRC + "。90度1か所、外の寸法50＋50mm")

    with open(RES / "a2470_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
