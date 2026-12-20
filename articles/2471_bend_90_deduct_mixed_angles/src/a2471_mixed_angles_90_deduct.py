"""2471 90度の曲げで決めた伸びの分を、45度と135度の曲げがまざる8か所の部品にそのまま使うと、仕上がりは何mmずれるのか？（曲げの伸び）

場面で置く部品 S3：厚さ2mm・丸み2mm、角度 [90,45,90,135,90,45,90,135]（平らな板から何度曲げるか）、
辺のまっすぐな部分は全部30mm、外の寸法 F＝30＋隣の曲げの setback(角度, 2, 2) の和。
切る長さ＝ΣF−8×D(90度)（cut_length(p,"ded",ded=bend_ded(90,2,2))）。ばらつきは共通の場（場の種2469）の P02 の乱数（zt[1]・zp[1]）。
数える量：仕上がりの長さ−ΣF（呼びの厚さの値と10,000個）、辺ごとの平均のずれ。
確かめ：45度と135度の数の組み合わせ（0〜4か所ずつ、残りは90度）、丸み1〜6mm、厚さ1〜4mm。
場面の乱数は使わない（場面の種2471は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, finished, cut_length, bend_ded, setback, arc_len, q_inv,
                    FIELD_EXPECTED, TOL, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2471
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の板金の部品（企画140の共通の場の乱数 seed 2469 を使う）"
ANG = [90.0, 45.0, 90.0, 135.0, 90.0, 45.0, 90.0, 135.0]
STRAIGHT = 30.0


def make_s3(t=2.0, r=2.0, ang=ANG, s=STRAIGHT):
    ang = list(ang); n = len(ang)
    sb = [float(setback(a, r, t)) for a in ang]
    F = []
    for j in range(n + 1):
        f = s
        if j >= 1:
            f += sb[j - 1]
        if j < n:
            f += sb[j]
        F.append(f)
    return dict(name="S3", t=t, r=r, ang=ang, F=F, n=n, tol=TOL)


def band(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": float(q_inv(x, 0.00135)),
            "q99865": float(q_inv(x, 0.99865)), "min": float(x.min()), "max": float(x.max())}


def run(p, zt, zp, L):
    fin = finished(p, zt, zp, L=L)
    e = fin.sum(axis=1) - float(np.sum(p["F"]))
    return fin, e


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    zt1, zp1 = zt[1], zp[1]
    p = make_s3()
    D90 = float(bend_ded(90.0, 2.0, 2.0))
    Dang = {a: float(bend_ded(a, 2.0, 2.0)) for a in [45.0, 90.0, 135.0]}
    arcs = {a: float(arc_len(a, 2.0, 2.0)) for a in [45.0, 90.0, 135.0]}
    sbs = {a: float(setback(a, 2.0, 2.0)) for a in [45.0, 90.0, 135.0]}
    L90 = cut_length(p, "ded", ded=D90)
    Ltrue = cut_length(p, "true")
    fin90, e90 = run(p, zt1, zp1, L90)
    fint, et = run(p, zt1, zp1, Ltrue)
    F = np.array(p["F"])
    out["main"] = {
        "part": "S3", "t": p["t"], "r": p["r"], "ang": p["ang"], "F": p["F"], "F_sum": float(F.sum()),
        "ded_by_angle": Dang, "arc_by_angle": arcs, "setback_by_angle": sbs,
        "ded_minus_90_by_angle": {a: Dang[a] - D90 for a in Dang},
        "cut_len_90ded": L90, "cut_len_true": Ltrue,
        "formula_err": float(sum(bend_ded(a, 2.0, 2.0) - D90 for a in ANG)),
        "err_90ded": band(e90), "out_tol_90ded": int((np.abs(e90) > TOL).sum()),
        "err_true": band(et), "out_tol_true": int((np.abs(et) > TOL).sum()),
        "flange_mean_err_90ded": [float(v) for v in (fin90 - F).mean(axis=0)],
        "flange_mean_err_true": [float(v) for v in (fint - F).mean(axis=0)],
    }
    # レビューで足した：厚さ1mm あたりの D の変わり（中心差分、h=1e-6mm）と、S3 全体での和×厚さの標準偏差（0.02mm）
    hh = 1e-6
    dDdt = {a: float((bend_ded(a, 2.0, 2.0 + hh) - bend_ded(a, 2.0, 2.0 - hh)) / (2 * hh)) for a in [45.0, 90.0, 135.0]}
    dsum = float(sum(dDdt[a] for a in ANG))
    out["main"]["dded_dt_by_angle"] = dDdt
    out["main"]["dded_dt_sum_S3"] = dsum
    out["main"]["sd_approx_from_dded_dt"] = dsum * 2.0 * 0.01
    out["main"]["dded_dt_sum_P02_90x8"] = 8 * dDdt[90.0]
    out["main"]["sd_approx_P02_90x8"] = 8 * dDdt[90.0] * 2.0 * 0.01

    # ---- 確かめ1：45度と135度の数の組み合わせ（0〜4か所ずつ、残りは90度、全部で8か所） ----
    combo = []
    for n45 in range(5):
        for n135 in range(5):
            ang = [45.0] * n45 + [135.0] * n135 + [90.0] * (8 - n45 - n135)
            q = make_s3(ang=ang)
            L = cut_length(q, "ded", ded=D90)
            _, e = run(q, zt1, zp1, L)
            combo.append({"n45": n45, "n135": n135, "n90": 8 - n45 - n135,
                          "formula_err": n45 * (Dang[45.0] - D90) + n135 * (Dang[135.0] - D90),
                          "mean_err": float(e.mean()), "q00135": float(q_inv(e, 0.00135)), "q99865": float(q_inv(e, 0.99865)),
                          "out_tol": int((np.abs(e) > TOL).sum())})
    # ---- 確かめ2：丸み1〜6mm（厚さ2mm）、確かめ3：厚さ1〜4mm（丸み2mm） ----
    def by_tr(t, r):
        q = make_s3(t=t, r=r)
        d90 = float(bend_ded(90.0, r, t))
        L = cut_length(q, "ded", ded=d90)
        _, e = run(q, zt1, zp1, L)
        return {"t": t, "r": r, "ded45": float(bend_ded(45.0, r, t)), "ded90": d90, "ded135": float(bend_ded(135.0, r, t)),
                "formula_err": float(sum(bend_ded(a, r, t) - d90 for a in ANG)), "mean_err": float(e.mean()),
                "q00135": float(q_inv(e, 0.00135)), "q99865": float(q_inv(e, 0.99865)), "out_tol": int((np.abs(e) > TOL).sum())}
    by_r = [by_tr(2.0, r) for r in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
    by_t = [by_tr(t, 2.0) for t in [1.0, 1.5, 2.0, 3.0, 4.0]]
    out["combo_45_135"] = combo
    out["by_radius_t2"] = by_r
    out["by_thickness_r2"] = by_t

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "combo_45_135.csv", combo)
    wcsv(RES / "by_radius_t2.csv", by_r)
    wcsv(RES / "by_thickness_r2.csv", by_t)
    fl = [{"flange": j, "F": float(F[j]), "mean_err_90ded": out["main"]["flange_mean_err_90ded"][j],
           "mean_err_true": out["main"]["flange_mean_err_true"][j]} for j in range(len(F))]
    wcsv(DATA / "s3_flange_mean_err.csv", fl)
    wcsv(DATA / "ded_by_angle.csv", [{"ang": float(a), "ded": float(bend_ded(a, 2.0, 2.0)), "arc": float(arc_len(a, 2.0, 2.0)),
                                      "setback": float(setback(a, 2.0, 2.0))} for a in range(30, 151, 15)])

    # ---- 図1：角度ごとの伸びの分（1か所） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = [45.0, 90.0, 135.0]
    ax.bar(range(3), [Dang[a] for a in xs], color=[BLUE, GRAY, ORANGE], width=0.55)
    ax.axhline(D90, color=INK, lw=0.9, ls="--")
    ax.text(0.5, D90 + 0.9, f"破線：90度の値 {D90:.4f}mm を\nそのまま使う", fontsize=8.5, ha="center")
    for i, a in enumerate(xs):
        d = Dang[a] - D90
        ax.text(i, Dang[a] + 0.25, f"{Dang[a]:.4f}mm" + ("" if a == 90 else f"\n（90度との差 {d:+.4f}）"), ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(["45度", "90度", "135度"])
    ax.set_ylabel("伸びの分 D（mm、1か所）"); ax.set_ylim(0, 15.5)
    ax.set_title("厚さ2mm・丸み2mm の伸びの分（平らな板から曲げる角度）", fontsize=11.5)
    save(fig, "a2471_ded_by_angle.png", SRC)

    # ---- 図2：辺ごとの平均のずれ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(F)); w = 0.38
    a1 = np.array(out["main"]["flange_mean_err_90ded"]); a2 = np.array(out["main"]["flange_mean_err_true"])
    ax.bar(x - w / 2, a1, w, color=ORANGE, label="90度の伸びの分で切る")
    ax.bar(x + w / 2, a2, w, color=GRAY, label="本当の切る長さで切る")
    ax.axhline(0, color=INK, lw=0.8)
    ax.text(x[-1] - w / 2, a1[-1] + 0.3, f"{a1[-1]:+.4f}mm", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"辺{j}" for j in x])
    ax.set_ylabel("仕上がりの辺 − 図面の辺（mm、10,000個の平均）")
    ax.set_ylim(-1, 15)
    ax.text(3.5, 2.0, "辺0〜辺7（両方）と本当の切る長さの辺8は、平均のずれがほぼ0", fontsize=9, ha="center", color=INK)
    ax.set_title("曲げを端から正しい位置に置くと、切る長さの違いは最後の辺に全部出る", fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2471_flange_err.png", SRC + "。部品 S3：角度 90・45・90・135・90・45・90・135度")

    # ---- 図3：45度と135度の数の組み合わせ ----
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    M = np.array([[c["formula_err"] for c in combo if c["n45"] == i] for i in range(5)])
    vmax = np.abs(M).max()
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
    for i in range(5):
        for j in range(5):
            v = M[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > vmax * 0.6 else INK, fontweight="bold" if (i, j) == (2, 2) else None)
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xlabel("135度の曲げの数"); ax.set_ylabel("45度の曲げの数")
    ax.set_title("8か所のうち45度・135度の数と、仕上がりのずれ（mm）\n残りは90度。太字が S3（2か所ずつ）", fontsize=10.5)
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("仕上がりの長さ − ΣF（mm、式どおり）")
    save(fig, "a2471_combo_heatmap.png", SRC + "。厚さ2mm・丸み2mm、呼びの厚さの値")

    with open(RES / "a2471_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
