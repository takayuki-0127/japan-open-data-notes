"""2404 1巻きの厚さが±10%ばらつく巻き1,000本で、平均の厚さで見込んだ長さは1本ずつでは何%振れ、1,000本の合計では何%に縮むのか？（巻いた長さ）

企画134の共通の場（場の種2397）。決まった巻きと同じ型（芯76mm・外300mm）を1,000本、すき間0。
巻き物ごとの1巻きの厚さ＝0.1×(1＋u_j)、u_j は場面の種2404 で rng.uniform(-0.1, 0.1, 1000)。
巻きごとのばらつきは場の乱数⑤（1,000巻の巻きごとの標準正規）の先頭1,500列。
見込み＝読み（1mm 四捨五入）と平均の厚さ0.1mm で π(D²−76²)/4÷0.1。ずれ＝見込み÷本当−1。
場面の乱数の引く順番（np.random.default_rng(2404)）：① u_j：uniform(-0.1, 0.1, 1000)
② 確かめ用、巻きごとに独立な厚さのばらつき：uniform(-0.1, 0.1, (1000, 1500))
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wind, read_mm, est_len, field_check, round_half_up, q_inv, FIELD_EXPECTED,
                    STD_CORE, STD_OUTER, STD_T, WRAP_SD, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2404
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画134の共通の場（乱数 seed 2397）、厚さのばらつきは seed 2404"
N_ROLL, W = 1000, 1500


def run(z, mult, air=0.0):
    """mult：(n,1) か (n,W) の厚さの倍率（1＋u）。見込みは平均の厚さ0.1mm"""
    p = STD_T * mult * (1 + air) * (1 + WRAP_SD * z)
    w = wind(np.full(N_ROLL, STD_CORE), np.full(N_ROLL, STD_OUTER), p)
    est = est_len(read_mm(w["D"]), STD_CORE, STD_T)
    r = est / w["L"] - 1
    return w, est, r


def summ(name, w, est, r, formula_pct, sample_formula_pct, h, air, how):
    x = 100 * r
    return {"case": name, "h": h, "air": air, "how": how,
            "per_mean_pct": float(x.mean()), "per_sd_pct": float(x.std()),
            "per_q10_pct": float(q_inv(x, 0.1)), "per_q90_pct": float(q_inv(x, 0.9)),
            "per_min_pct": float(x.min()), "per_max_pct": float(x.max()), "per_mean_abs_pct": float(np.abs(x).mean()),
            "sum_true_m": float(w["L"].sum() / 1000), "sum_est_m": float(est.sum() / 1000),
            "sum_pct": float(100 * (est.sum() / w["L"].sum() - 1)),
            "formula_sum_pct": formula_pct, "sample_formula_sum_pct": sample_formula_pct,
            "N_mean": float(w["N"].mean())}


def formula(h, air=0.0):
    """厚さ 0.1(1+u)、u が −h〜h の一様：長さは厚さに反比例するので、合計の見込み÷本当の合計
    ≒ (1+air)÷E[1/(1+u)]、E[1/(1+u)]＝ln((1+h)/(1−h))÷(2h)"""
    if h == 0:
        return 100 * air
    return 100 * ((1 + air) * 2 * h / np.log((1 + h) / (1 - h)) - 1)


def main():
    t0 = time.time()
    f = make_field()
    got = field_check(f)
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    z = f["z"][:, :W]
    rng = np.random.default_rng(NO)
    u = rng.uniform(-0.1, 0.1, N_ROLL)
    u_wrap = rng.uniform(-0.1, 0.1, (N_ROLL, W))
    del f

    def sample_formula(uu, air=0.0):
        return float(100 * ((1 + air) / np.mean(1 / (1 + uu)) - 1))

    rows = []
    w, est, r = run(z, (1 + u)[:, None])
    main_row = summ("±10%・巻き物ごと（主な置き方）", w, est, r, formula(0.1), sample_formula(u), 0.1, 0.0, "roll")
    per_roll = [{"roll": f"R{j + 1:04d}", "u": float(u[j]), "t_mm": float(STD_T * (1 + u[j])), "N": int(w["N"][j]),
                 "true_m": float(w["L"][j] / 1000), "est_m": float(est[j] / 1000), "err_pct": float(100 * r[j])}
                for j in range(N_ROLL)]
    r_main = r.copy()
    rows.append(main_row)
    w0, e0, r0 = run(z, np.ones((N_ROLL, 1)))
    rows.append(summ("ばらつきなし（厚さ0.1mm）", w0, e0, r0, formula(0.0), 0.0, 0.0, 0.0, "none"))
    for h in (0.05, 0.2):
        uu = u * (h / 0.1)
        w_, e_, r_ = run(z, (1 + uu)[:, None])
        rows.append(summ(f"±{int(h * 100)}%・巻き物ごと", w_, e_, r_, formula(h), sample_formula(uu), h, 0.0, "roll"))
    w_, e_, r_ = run(z, 1 + u_wrap)
    rows.append(summ("±10%・巻きごとに独立", w_, e_, r_, None, None, 0.1, 0.0, "wrap"))
    w_, e_, r_ = run(z, (1 + u)[:, None], air=0.02)
    rows.append(summ("±10%・巻き物ごと・すき間2%", w_, e_, r_, formula(0.1, 0.02), sample_formula(u, 0.02), 0.1, 0.02, "roll"))

    main_res = dict(main_row)
    main_res.update({
        "u_mean": float(u.mean()), "u_min": float(u.min()), "u_max": float(u.max()),
        "E_inv_formula": float(np.log(1.1 / 0.9) / 0.2), "E_inv_sample": float(np.mean(1 / (1 + u))),
        "sum_abs_over_per_sd": abs(main_row["sum_pct"]) / main_row["per_sd_pct"],
        "corr_err_u": float(np.corrcoef(r_main, u)[0, 1]),
        "share_over": float((r_main > 0).mean()), "share_under": float((r_main < 0).mean()),
        "sum_minus_formula_pt": main_row["sum_pct"] - main_row["formula_sum_pct"],
        "sum_minus_sample_formula_pt": main_row["sum_pct"] - main_row["sample_formula_sum_pct"],
    })

    out = {"field_check": fc, "main": main_res, "robust": rows, "n_rolls": N_ROLL, "z_cols": W}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rs):
        keys = list(rs[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as fo:
            wr = csv.writer(fo, lineterminator="\n")
            wr.writerow(keys)
            for x in rs:
                wr.writerow(["" if x[k] is None else (repr(x[k]) if isinstance(x[k], float) else x[k]) for k in keys])

    wcsv(RES / "robust.csv", rows)
    wcsv(DATA / "per_roll.csv", per_roll)

    # ---------- 図 ----------
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(100 * u, 100 * r_main, s=6, color=ORANGE, alpha=0.6, label="巻き物1本ずつ（1,000本）")
    uu = np.linspace(-0.1, 0.1, 50)
    ax.plot(100 * uu, 100 * uu, color=INK, lw=1.0, ls="--", label="厚さのずれそのまま（u）")
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.axvline(0, color=GRAY, lw=0.6)
    ax.set_xlabel("その巻き物の1巻きの厚さの、平均0.1mm からのずれ u（%）")
    ax.set_ylabel("平均の厚さの見込み÷本当−1（%）")
    ax.set_title("図1　1本ずつのずれは厚さのずれとほぼ同じ大きさ")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_per_roll_vs_u.png", SRC)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cnt, _, _ = ax.hist(100 * r_main, bins=np.arange(-12, 12.5, 1.0), color=LIGHT, edgecolor="white")
    ax.set_ylim(0, cnt.max() * 1.3)
    ax.axvline(main_row["sum_pct"], color=ORANGE, lw=2.0,
               label=f"1,000本の合計：{round_half_up(main_row['sum_pct'], 3):+.3f}%")
    ax.axvline(main_row["formula_sum_pct"], color=INK, lw=1.0, ls="--",
               label=f"式：{round_half_up(main_row['formula_sum_pct'], 3):+.3f}%")
    ax.set_xlabel("平均の厚さの見込み÷本当−1（%）")
    ax.set_ylabel("巻き物の数")
    ax.set_title(f"図2　1本ずつ（標準偏差{round_half_up(main_row['per_sd_pct'], 3):.3f}%）と合計")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_hist_and_sum.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    names = [x["case"] for x in rows]
    y = np.arange(len(names))[::-1]
    vals = [x["sum_pct"] for x in rows]
    cols = [ORANGE if "主な" in n else LIGHT for n in names]
    ax.barh(y, vals, color=cols, height=0.6)
    for yy, x in zip(y, rows):
        if x["formula_sum_pct"] is not None:
            ax.plot([x["formula_sum_pct"]] * 2, [yy - 0.35, yy + 0.35], color=INK, lw=1.2)
        lab = f"合計{round_half_up(x['sum_pct'], 3):+.3f}%（1本ずつの標準偏差{round_half_up(x['per_sd_pct'], 3):.3f}%）"
        xr = max(x["sum_pct"], 0, x["formula_sum_pct"] if x["formula_sum_pct"] is not None else 0)
        ax.text(xr + 0.12, yy, lab, va="center", fontsize=8)
    ax.plot([], [], color=INK, lw=1.2, label="式の値")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(-1.6, 5.0)
    ax.set_xlabel("1,000本の合計の見込み÷本当の合計−1（%）")
    ax.set_title("図3　ばらつきの幅と置き方を変えた確かめ")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, f"a{NO}_checks.png", SRC)

    print(json.dumps({"all_equal": fc["all_equal"], "sum_pct": main_row["sum_pct"], "run_sec": round(time.time() - t0, 2)}))


if __name__ == "__main__":
    main()
