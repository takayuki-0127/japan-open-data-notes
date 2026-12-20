"""2344 日によって平均が10g動くとき、等級ごとの割合の日ごとの振れのうち、測りの誤差による分はどれだけなのか？（大きさの選別）

企画129の共通の場（場の種2337）の作りで、日ごとの平均の動きを day_sd=10g にする（日の平均＝250＋10×zd[日]、日の中のばらつき35g）。
日ごと（1万個）に、本当の等級の割合と表示（誤差3g）の等級の割合を出す。
主な値はくり返し100回×10日＝1,000日（種2344）。共通の場の10日も並べる。
測りの誤差による分＝（表示の割合−本当の割合）の日ごとの分散 ÷ 表示の割合の日ごとの分散（%）。
確かめ：誤差8g、日の動き5g・20g、1日の個数1,000個（各日の流れた順の最初の1,000個）。どれも同じ100回の乱数に当てる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t, field_check, field_match,
                    q_inv, round_half_up, FIELD_EXPECTED, DAYS, PER_DAY, N, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2344
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画129の共通の場（場の種2337）"
REPS = 100
# (名前, 誤差g, 日の動きg, 1日の個数)
VARIANTS = [("主な比べ（誤差3g・日の動き10g・1日1万個）", 3.0, 10.0, PER_DAY),
            ("誤差8g", 8.0, 10.0, PER_DAY),
            ("日の動き5g", 3.0, 5.0, PER_DAY),
            ("日の動き20g", 3.0, 20.0, PER_DAY),
            ("1日1,000個", 3.0, 10.0, 1000),
            ("日の動き0g（動かない）", 3.0, 0.0, PER_DAY)]


def day_shares(gt, gm, per_day):
    """日ごとの本当の割合・表示の割合（%、日×5等級）。1日の個数が1万個未満なら各日の最初の per_day 個"""
    ts, ms = [], []
    for k in range(DAYS):
        sl = slice(k * PER_DAY, k * PER_DAY + per_day)
        ts.append(np.bincount(gt[sl], minlength=5) / per_day * 100)
        ms.append(np.bincount(gm[sl], minlength=5) / per_day * 100)
    return np.array(ts), np.array(ms)


def summarize(ts, ms):
    d = ms - ts
    vm = ms.var(axis=0, ddof=1); vt = ts.var(axis=0, ddof=1); vd = d.var(axis=0, ddof=1)
    cov = np.array([np.cov(ts[:, k], d[:, k], ddof=1)[0, 1] for k in range(5)])
    return {"days": int(len(ts)),
            "sd_meas_pt": ms.std(axis=0, ddof=1).tolist(), "sd_true_pt": ts.std(axis=0, ddof=1).tolist(),
            "sd_diff_pt": d.std(axis=0, ddof=1).tolist(), "mean_diff_pt": d.mean(axis=0).tolist(),
            "var_share_err_pct": (vd / vm * 100).tolist(), "var_share_true_pct": (vt / vm * 100).tolist(),
            "var_share_cov2_pct": (2 * cov / vm * 100).tolist(),
            "mean_meas_pct": ms.mean(axis=0).tolist(), "mean_true_pct": ts.mean(axis=0).tolist()}


def main():
    t0 = time.time()
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が合わない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # くり返し100回×10日（種2344）
    acc = {v[0]: ([], []) for v in VARIANTS}
    for a, b, c, d in iter_fields(NO, REPS):
        for name, err, dsd, per in VARIANTS:
            w = true_weight(a, b, day_sd=dsd)
            ts, ms = day_shares(grade_true(w), grade_t(measure_t(w, c, err_sd=err)), per)
            acc[name][0].append(ts); acc[name][1].append(ms)
    print("reps", round(time.time() - t0, 1))
    res = {}
    for name, err, dsd, per in VARIANTS:
        ts = np.concatenate(acc[name][0]); ms = np.concatenate(acc[name][1])
        res[name] = dict(err_sd_g=err, day_sd_g=dsd, per_day=per, **summarize(ts, ms))
    main_name = VARIANTS[0][0]
    ts_main = np.concatenate(acc[main_name][0]); ms_main = np.concatenate(acc[main_name][1])

    # 共通の場の10日（day_sd=10）
    zd, z, e1, e2 = make_field()
    wd = true_weight(zd, z, day_sd=10.0)
    gtd = grade_true(wd); gmd = grade_t(measure_t(wd, e1))
    tsf, msf = day_shares(gtd, gmd, PER_DAY)
    field10 = {"day_mean_true_g": [float(wd[k * PER_DAY:(k + 1) * PER_DAY].mean()) for k in range(DAYS)],
               "share_true_pct": tsf.tolist(), "share_meas_pct": msf.tolist(),
               "sd_meas_pt_10days": msf.std(axis=0, ddof=1).tolist(), "sd_diff_pt_10days": (msf - tsf).std(axis=0, ddof=1).tolist()}
    out["main"] = res[main_name]
    out["main"]["reps"] = REPS; out["main"]["seed"] = NO
    out["variants"] = res
    out["field_10days"] = field10

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = []
    for name, *_ in VARIANTS:
        r = res[name]
        for k in range(5):
            rows.append({"variant": name, "err_sd_g": r["err_sd_g"], "day_sd_g": r["day_sd_g"], "per_day": r["per_day"], "grade": k + 1,
                         "sd_meas_pt": r["sd_meas_pt"][k], "sd_true_pt": r["sd_true_pt"][k], "sd_diff_pt": r["sd_diff_pt"][k],
                         "mean_diff_pt": r["mean_diff_pt"][k], "var_share_err_pct": r["var_share_err_pct"][k]})

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", rows)
    drows = []
    for i in range(len(ts_main)):
        row = {"rep": i // DAYS + 1, "day": i % DAYS + 1}
        for k in range(5):
            row[f"true_g{k + 1}_pct"] = float(ts_main[i, k])
        for k in range(5):
            row[f"meas_g{k + 1}_pct"] = float(ms_main[i, k])
        drows.append(row)
    wcsv(DATA / "days_main.csv", drows)
    wcsv(DATA / "field_10days.csv", [dict({"day": k + 1, "day_mean_true_g": field10["day_mean_true_g"][k]},
                                          **{f"true_g{j + 1}_pct": float(tsf[k, j]) for j in range(5)},
                                          **{f"meas_g{j + 1}_pct": float(msf[k, j]) for j in range(5)}) for k in range(DAYS)])

    gl = [f"等級{k + 1}" for k in range(5)]
    r0 = res[main_name]
    # ---- 図1：日ごとの振れ（標準偏差）を、表示・本当・差で ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(5)
    ax.bar(x - 0.27, r0["sd_meas_pt"], width=0.26, color=BLUE, label="表示の割合")
    ax.bar(x, r0["sd_true_pt"], width=0.26, color=LIGHT, label="本当の割合")
    ax.bar(x + 0.27, r0["sd_diff_pt"], width=0.26, color=ORANGE, label="表示−本当（測りの誤差の分）")
    for xi, v in zip(x, r0["sd_diff_pt"]):
        ax.text(xi + 0.27, v + 0.1, f"{round_half_up(v, 3):.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(gl)
    ax.set_ylabel("日ごとの割合の標準偏差（ポイント）"); ax.set_ylim(0, max(r0["sd_meas_pt"]) * 1.35)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("日ごとの振れは、ほとんどが本当の割合の振れ")
    save(fig, f"a{NO}_sd_by_grade.png", SRC + f"。日の平均の動き10g、誤差3g、くり返し100回×10日＝1,000日（種{NO}）")

    # ---- 図2：共通の場の10日 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    days = np.arange(1, DAYS + 1)
    ax = axes[0]
    ax.bar(days, np.array(field10["day_mean_true_g"]) - 250, color=GRAY, width=0.6)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(days); ax.set_xlabel("日"); ax.set_ylabel("日の本当の重さの平均 − 250（g）")
    ax.set_title("日の平均（置いた動き10g）", fontsize=11.5)
    ax = axes[1]
    for k, col in [(1, BLUE), (4, ORANGE)]:
        ax.plot(days, tsf[:, k], "o", color=col, mfc="white", ms=7, label=f"{gl[k]}・本当")
        ax.plot(days, msf[:, k], "x", color=col, ms=6, label=f"{gl[k]}・表示")
    ax.set_xticks(days); ax.set_xlabel("日"); ax.set_ylabel("その日の割合（%）"); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title("表示（×）と本当（○）はほぼ重なる", fontsize=11.5)
    fig.suptitle("共通の場の10日（日の平均の動き10g、誤差3g）", y=1.02)
    save(fig, f"a{NO}_field_10days.png", SRC + "。1日1万個", y=-0.12)

    # ---- 図3：置き方ごとの、測りの誤差による分（分散の割合） ----
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    names = [v[0] for v in VARIANTS]
    short = ["主な比べ（誤差3g・\n日の動き10g・1日1万個）", "誤差8g", "日の動き5g", "日の動き20g", "1日1,000個", "日の動き0g（動かない）"]
    cols = [BLUE, ORANGE, LIGHT, GRAY, GREEN, INK]
    wdt = 0.14
    for i, (nm, lab, col) in enumerate(zip(names, short, cols)):
        v = res[nm]["var_share_err_pct"]
        ax.bar(np.arange(5) + (i - 2.5) * wdt, v, width=wdt, color=col, label=lab.replace("\n", ""))
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(gl)
    ax.set_yscale("log"); ax.set_ylim(0.005, 300)
    ax.set_yticks([0.01, 0.1, 1, 10, 100]); ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_ylabel("測りの誤差による分（表示の割合の分散のうち、%）")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.set_title("日の平均が動く置き方では、誤差による分は小さい（縦軸は対数）")
    save(fig, f"a{NO}_variants.png", SRC + f"。くり返し100回×10日（種{NO}）。2本目以後は主な比べから1つだけ変えた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
