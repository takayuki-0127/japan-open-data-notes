"""2411 幅0.9mと1.5mの通路の組で、狭い方から入るのと広い方から入るのとで、運べる長さは違うのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。直角の角で (a, b)＝(0.9, 1.5)（狭い方から入る）と (1.5, 0.9)（広い方から入る）を比べる。
細い板の上限といちばん狭い向き θ（入る通路から測る）、共通の場の5,000個のうち平らに回して通れる数。
よくある見積もり「狭い方の幅で両方を見る」（0.9m と0.9m）とも並べる。
この場面は乱数を使わない（場面の種2411は使わない。物は共通の場の5,000個）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, env, stick_formula, pass_tilt, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, CEIL)

NO = 2411
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の建物の曲がり角と物5,000個（企画135の共通の場、乱数 seed 2409）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f9(x[k]) if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def f9(v):
    """小数9けたで書く。丸めて0になる負の値は -0.000000000 でなく 0.000000000 と書く"""
    s = f"{v:.9f}"
    return s[1:] if s.startswith("-") and float(s) == 0.0 else s


def pair(n, wd, L, w, t, turn=90.0):
    """狭い方 n・広い方 wd。両方の向きで細い板・幅0.4m の板の上限、5,000個の通れる数"""
    r = {"narrow": n, "wide": wd, "turn_deg": turn}
    for tag, (a, b) in (("nf", (n, wd)), ("wf", (wd, n))):
        v, th = lmax(a, b, 0.0, turn=turn, return_theta=True)
        r[f"{tag}_thin_lmax"] = float(v); r[f"{tag}_thin_theta_deg"] = float(th)
        r[f"{tag}_w04_lmax"] = float(lmax(a, b, 0.4, turn=turn))
        lm = lmax(a, b, w, turn=turn)
        r[f"{tag}_pass_flat"] = int((L <= lm).sum())
        r[f"{tag}_pass_tilt"] = int(pass_tilt(L, w, t, a, b, turn).sum())
        r[f"_{tag}_lm"] = lm
    r["thin_diff_nf_minus_wf"] = r["nf_thin_lmax"] - r["wf_thin_lmax"]
    r["theta_sum_deg"] = r["nf_thin_theta_deg"] + r["wf_thin_theta_deg"]
    r["max_abs_obj_lmax_diff"] = float(np.max(np.abs(r["_nf_lm"] - r["_wf_lm"])))
    r["obj_pass_mismatch"] = int(((L <= r["_nf_lm"]) != (L <= r["_wf_lm"])).sum())
    del r["_nf_lm"], r["_wf_lm"]
    return r


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L, w, t = make_field()

    # ---- 主な値 ----
    m = pair(0.9, 1.5, L, w, t)
    nv, nth = lmax(0.9, 0.9, 0.0, return_theta=True)
    nv, nth = float(nv), float(nth)
    lm_naive = lmax(0.9, 0.9, w)
    lm_true = lmax(0.9, 1.5, w)
    naive = {"a": 0.9, "b": 0.9, "thin_lmax": nv, "thin_theta_deg": nth, "thin_formula": float(stick_formula(0.9, 0.9)),
             "thin_short_vs_true": m["nf_thin_lmax"] - nv, "thin_short_vs_true_pct": 100 * (1 - nv / m["nf_thin_lmax"]),
             "pass_flat": int((L <= lm_naive).sum()),
             "judged_fail_but_pass": int(((L > lm_naive) & (L <= lm_true)).sum()),
             "judged_pass_but_fail": int(((L <= lm_naive) & (L > lm_true)).sum())}
    m["formula_thin"] = float(stick_formula(0.9, 1.5)); m["formula_thin_swapped"] = float(stick_formula(1.5, 0.9))
    out["main"] = {"pair": m, "narrow_both_estimate": naive}

    # ---- 確かめ1：幅の組を5通り ----
    pairs = [(0.8, 1.8), (0.9, 1.5), (1.0, 1.4), (1.0, 1.2), (1.2, 1.8)]
    rows = [m if (n, wd) == (0.9, 1.5) else pair(n, wd, L, w, t) for n, wd in pairs]
    out["check_pairs"] = rows
    # ---- 確かめ2：曲がる角度60°（通路どうしの開き120°） ----
    r60 = pair(0.9, 1.5, L, w, t, turn=60.0)
    out["check_turn60"] = r60
    out["check_all_pairs_max_abs_thin_diff"] = max(abs(r["thin_diff_nf_minus_wf"]) for r in rows + [r60])
    out["check_all_pairs_max_abs_obj_lmax_diff"] = max(r["max_abs_obj_lmax_diff"] for r in rows + [r60])
    out["check_all_pairs_pass_flat_equal"] = all(r["nf_pass_flat"] == r["wf_pass_flat"] for r in rows + [r60])
    out["check_all_pairs_pass_tilt_equal"] = all(r["nf_pass_tilt"] == r["wf_pass_tilt"] for r in rows + [r60])
    out["check_all_pairs_w04_equal_diff"] = max(abs(r["nf_w04_lmax"] - r["wf_w04_lmax"]) for r in rows + [r60])
    out["run_note"] = "乱数を使わない場面（物は共通の場の5,000個、場の種2409）"

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "check_pairs.csv", rows + [r60])

    # ---- 向きごとの env（図1のもと） ----
    thetas = np.round(np.arange(10.0, 80.0 + 1e-9, 0.5), 1)
    env_rows = [{"theta_deg": float(x), "env_narrow_first": float(env(x, 0.9, 1.5, 0.0)),
                 "env_wide_first": float(env(x, 1.5, 0.9, 0.0)), "env_narrow_both": float(env(x, 0.9, 0.9, 0.0))} for x in thetas]
    wcsv(DATA / "env_by_angle.csv", env_rows)

    # ---- 図1：向きごとの置ける長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(thetas, [r["env_narrow_first"] for r in env_rows], color=BLUE, lw=2, label="狭い方（0.9m）から入る")
    ax.plot(thetas, [r["env_wide_first"] for r in env_rows], color=ORANGE, lw=2, label="広い方（1.5m）から入る")
    ax.plot(thetas, [r["env_narrow_both"] for r in env_rows], color=GRAY, lw=1.2, ls="--", label="狭い方の幅で両方を見る（0.9m と0.9m）")
    ax.plot([m["nf_thin_theta_deg"]], [m["nf_thin_lmax"]], "o", color=BLUE, ms=7, zorder=5)
    ax.plot([m["wf_thin_theta_deg"]], [m["wf_thin_lmax"]], "o", color=ORANGE, ms=7, zorder=5)
    ax.text(m["nf_thin_theta_deg"] - 1, m["nf_thin_lmax"] - 0.45, f"{m['nf_thin_theta_deg']:.3f}°", ha="right", fontsize=9, color=BLUE)
    ax.text(m["wf_thin_theta_deg"] + 1, m["wf_thin_lmax"] - 0.45, f"{m['wf_thin_theta_deg']:.3f}°", ha="left", fontsize=9, color=ORANGE)
    ax.text(45, 1.7, f"いちばん狭い所の長さは、どちらも {m['nf_thin_lmax']:.6f}m", ha="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, 90); ax.set_ylim(0, 6.5); ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel("回る途中の向き θ（入る通路の向きから測った度）"); ax.set_ylabel("その向きで置ける最も長い長さ（m）")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("入る向きを入れかえると、曲線は左右に映るだけで底の高さは同じ")
    save(fig, f"a{NO}_env_two_orders.png", SRC + "。細い板（幅0）")

    # ---- 図2：幅の組5通りの上限（両方の向き） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    x = np.arange(len(rows)); bw = 0.36
    labs = [f"{r['narrow']:g}m と\n{r['wide']:g}m" for r in rows]
    for ax, key, yl, fmt in [(axes[0], "thin_lmax", "細い板の上限（m）", "{:.3f}"), (axes[1], "pass_flat", "5,000個のうち平らに回して通れる数", "{:,}")]:
        a1 = [r[f"nf_{key}"] for r in rows]; a2 = [r[f"wf_{key}"] for r in rows]
        ax.bar(x - bw / 2, a1, bw, color=BLUE, label="狭い方から入る")
        ax.bar(x + bw / 2, a2, bw, color=ORANGE, label="広い方から入る")
        for i in range(len(rows)):
            ax.text(x[i], max(a1[i], a2[i]) * 1.02, fmt.format(a1[i]), ha="center", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5); ax.set_ylabel(yl, fontsize=9.5)
        ax.set_ylim(0, max(a1 + a2) * 1.18)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0].set_title("上限", fontsize=11); axes[1].set_title("通れる数", fontsize=11)
    fig.suptitle("5通りの幅の組で、入る向きによる違いは0", y=1.02)
    save(fig, f"a{NO}_pairs_both_orders.png", SRC + "。数字は狭い方から入る値（広い方からも同じ）")

    # ---- 図3：狭い方の幅で両方を見る見積もり ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    v1 = [m["nf_thin_lmax"], m["wf_thin_lmax"], nv]
    v2 = [m["nf_pass_flat"], m["wf_pass_flat"], naive["pass_flat"]]
    labs = ["狭い方から\n入る", "広い方から\n入る", "狭い方の幅で\n両方を見る"]
    cols = [BLUE, ORANGE, GRAY]
    for ax, v, yl, fmt in [(axes[0], v1, "細い板の上限（m）", "{:.6f}m"), (axes[1], v2, "5,000個のうち通れる数", "{:,}個")]:
        ax.bar(range(3), v, color=cols, width=0.6)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.02, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9); ax.set_ylabel(yl, fontsize=9.5)
        ax.set_ylim(0, max(v) * 1.18)
    fig.suptitle("0.9m と1.5m の角：狭い方の幅で両方を見ると短く見積もる", y=1.02)
    save(fig, f"a{NO}_narrow_both_estimate.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
