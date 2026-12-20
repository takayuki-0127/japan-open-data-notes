"""2348 測りの表示を1g刻みにするとき、四捨五入でなく切り捨てにすると、境の上の等級の割合はどれだけ下がるのか？（大きさの選別）

企画129の共通の場（場の種2337）。1g 刻みの表示を、連続の測った値 x＝w＋3×e1 から
四捨五入 floor(x＋0.5)、切り捨て floor(x) で作る（0.1g の表示を丸め直すのではない）。等級は境ちょうどを上。
境ごとの「境以上の割合」を、切り捨て−四捨五入（ポイント）で比べ、式 −f(b)×0.5×100 と比べる。
くり返しは種2348 の1本の乱数から200回（iter_fields(2348, 200)）。
"""
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t,
                    field_check, field_match, FIELD_EXPECTED, q_inv, MEAN_G, SD_G, N, EDGES_G,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2348
REPS = 200
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。共通の場（場の種2337）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def f_true(b, mu=MEAN_G, sd=SD_G):
    return math.exp(-0.5 * ((b - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


def above_pct(g):
    """境以上の割合（%）：200・240・280・320g 以上"""
    return [100 * float((g >= k).mean()) for k in range(1, 5)]


def displays(w, e, err=3.0, step=1.0):
    x = w + err * e
    rnd = np.floor(x / step + 0.5) * step
    flo = np.floor(x / step) * step
    return x, grade_true(rnd), grade_true(flo)


def main():
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が合わない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z); gt = grade_true(w)
    g01 = grade_t(measure_t(w, e1))
    x, gr, gf = displays(w, e1)
    a_r, a_f, a_01, a_t = above_pct(gr), above_pct(gf), above_pct(g01), above_pct(gt)
    form = [-f_true(b) * 0.5 * 100 for b in EDGES_G]
    # 四捨五入だけで上になる個（境−0.5g 以上・境未満の測った値）
    only_round = [int(((x >= b - 0.5) & (x < b)).sum()) for b in EDGES_G]
    only_round_true_above = [int(((x >= b - 0.5) & (x < b) & (w >= b)).sum()) for b in EDGES_G]
    out["main"] = {"above_pct_round1": a_r, "above_pct_floor1": a_f, "above_pct_disp01": a_01, "above_pct_true": a_t,
                   "diff_pt_floor_minus_round": [b - a for a, b in zip(a_r, a_f)],
                   "formula_pt": form,
                   "diff_pt_round_minus_true": [a - t for a, t in zip(a_r, a_t)],
                   "diff_pt_floor_minus_true": [b - t for b, t in zip(a_f, a_t)],
                   "floor1_equals_disp01": bool((gf == g01).all()),
                   "n_only_round_above_by_edge": only_round,
                   "n_only_round_above_true_above_by_edge": only_round_true_above,
                   "n_by_grade_round1": np.bincount(gr, minlength=5).tolist(),
                   "n_by_grade_floor1": np.bincount(gf, minlength=5).tolist(),
                   "n_by_grade_true": np.bincount(gt, minlength=5).tolist(),
                   "wrong_round1": int((gr != gt).sum()), "wrong_floor1": int((gf != gt).sum()),
                   "wrong_round1_up": int((gr > gt).sum()), "wrong_round1_down": int((gr < gt).sum()),
                   "wrong_floor1_up": int((gf > gt).sum()), "wrong_floor1_down": int((gf < gt).sum())}

    # ---- 確かめ：5g 刻み、誤差8g ----
    rob = []
    for name, err, step in [("1g刻み・誤差3g（主な値）", 3.0, 1.0), ("5g刻み・誤差3g", 3.0, 5.0),
                            ("1g刻み・誤差8g", 8.0, 1.0), ("5g刻み・誤差8g", 8.0, 5.0)]:
        _, r_, f_ = displays(w, e1, err, step)
        ar, af = above_pct(r_), above_pct(f_)
        row = {"variant": name, "err_sd_g": err, "step_g": step,
               "wrong_round": int((r_ != gt).sum()), "wrong_floor": int((f_ != gt).sum()),
               "n_grade5_round": int((r_ == 4).sum()), "n_grade5_floor": int((f_ == 4).sum())}
        for k, b in enumerate(EDGES_G):
            row[f"diff_pt_{b}"] = af[k] - ar[k]
            row[f"formula_pt_{b}"] = -f_true(b) * step / 2 * 100
        rob.append(row)
    out["robust"] = rob

    # ---- くり返し200回（種2348） ----
    dd = []
    for a, b, c, d in iter_fields(NO, REPS):
        ww = true_weight(a, b)
        _, r_, f_ = displays(ww, c)
        dd.append([fv - rv for rv, fv in zip(above_pct(r_), above_pct(f_))])
    dd = np.array(dd)
    out["reps"] = {"seed": NO, "reps": REPS,
                   "diff_pt_floor_minus_round": {str(b): summ(dd[:, k]) for k, b in enumerate(EDGES_G)},
                   "mean_minus_formula_pt": {str(b): float(dd[:, k].mean() - form[k]) for k, b in enumerate(EDGES_G)}}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for r in rows:
                f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    wcsv(RES / "by_edge.csv", [{"edge_g": b, "above_pct_true": a_t[k], "above_pct_disp01": a_01[k], "above_pct_round1": a_r[k],
                                "above_pct_floor1": a_f[k], "diff_pt_floor_minus_round": a_f[k] - a_r[k], "formula_pt": form[k],
                                "reps_mean_pt": float(dd[:, k].mean()), "reps_q10_pt": float(q_inv(dd[:, k], 0.1)),
                                "reps_q90_pt": float(q_inv(dd[:, k], 0.9))} for k, b in enumerate(EDGES_G)])
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "reps_diff_pt.csv", "w", encoding="utf-8") as f:
        f.write("rep," + ",".join(f"diff_pt_{b}" for b in EDGES_G) + "\n")
        for r in range(REPS):
            f.write(f"{r + 1}," + ",".join(f"{v:.6f}" for v in dd[r]) + "\n")
    # 境240gの近くの測った値（0.1gずつ）
    he = np.round(np.arange(238.0, 242.0001, 0.1), 1)
    hc = np.histogram(x, bins=he)[0]
    with open(DATA / "measured_near_240.csv", "w", encoding="utf-8") as f:
        f.write("measured_g_from,measured_g_to,n_items,grade_round1,grade_floor1\n")
        for i in range(len(hc)):
            lo = he[i]
            f.write(f"{lo:.1f},{he[i + 1]:.1f},{hc[i]},{int(grade_true(np.floor(lo + 0.05 + 0.5)))+1},{int(grade_true(np.floor(lo + 0.05)))+1}\n")

    # ---- 図1：境ごとの差（切り捨て−四捨五入） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    xx = np.arange(4)
    v = [a_f[k] - a_r[k] for k in range(4)]
    ax.bar(xx - 0.19, v, width=0.38, color=BLUE, label="数えた値（共通の場）")
    ax.bar(xx + 0.19, form, width=0.38, color=LIGHT, label="式 −（境の近くの山の高さ）×0.5g")
    for k in range(4):
        ax.text(k - 0.19, v[k] - 0.02, f"{v[k]:.3f}", ha="center", va="top", fontsize=8.5)
        ax.text(k + 0.19, form[k] - 0.02, f"{form[k]:.3f}", ha="center", va="top", fontsize=8.5, color="#3d5f86")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels([f"{b}g以上" for b in EDGES_G])
    ax.set_ylim(-0.7, 0.08); ax.set_ylabel("切り捨て−四捨五入（ポイント）")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.set_title("1g刻みの表示を切り捨てにすると、境以上の割合が下がる", fontsize=12)
    save(fig, f"a{NO}_diff_by_edge.png", SRC + "。表示の誤差3g")

    # ---- 図2：本当の割合からのずれ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    vr = [a_r[k] - a_t[k] for k in range(4)]; vf = [a_f[k] - a_t[k] for k in range(4)]
    ax.bar(xx - 0.19, vr, width=0.38, color=ORANGE, label="1g刻み・四捨五入")
    ax.bar(xx + 0.19, vf, width=0.38, color=BLUE, label="1g刻み・切り捨て（＝0.1gの表示と同じ）")
    for k in range(4):
        for dx, vv in ((-0.19, vr[k]), (0.19, vf[k])):
            ax.text(k + dx, vv + (0.012 if vv >= 0 else -0.012), f"{vv:+.3f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels([f"{b}g以上" for b in EDGES_G])
    ax.set_ylim(-0.15, 0.75); ax.set_ylabel("表示での割合−本当の割合（ポイント）")
    ax.legend(loc="upper center", fontsize=9, frameon=False, ncol=2)
    ax.set_title("本当の重さで見た割合からのずれ", fontsize=12)
    save(fig, f"a{NO}_vs_true.png", SRC + "。表示の誤差3g")

    # ---- 図3：境240gの近く ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    mids = (he[:-1] + he[1:]) / 2
    col = [ORANGE if (lo >= 239.5 - 1e-9 and lo < 240 - 1e-9) else (BLUE if lo >= 240 - 1e-9 else GRAY) for lo in he[:-1]]
    ax.bar(mids, hc, width=0.09, color=col)
    ax.axvline(240, color=INK, lw=1); ax.axvline(239.5, color=ORANGE, lw=1, ls="--")
    top = max(hc) * 1.25
    ax.set_ylim(0, top)
    ax.text(239.45, top * 0.93, "四捨五入で240gと出る下の端（239.5g）", ha="right", fontsize=9, color=ORANGE)
    ax.text(240.05, top * 0.93, "切り捨てで240gと出る下の端（240g）", ha="left", fontsize=9)
    ax.set_xlabel("測った値（連続、g、0.1gずつ）"); ax.set_ylabel("個数")
    ax.set_title("オレンジの個は、四捨五入なら等級3、切り捨てなら等級2", fontsize=12)
    save(fig, f"a{NO}_near_240.png", SRC + "。表示の誤差3g・測った値238〜242gの個")


if __name__ == "__main__":
    main()
