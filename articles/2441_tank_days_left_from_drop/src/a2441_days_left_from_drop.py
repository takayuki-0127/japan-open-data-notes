"""2441 毎日平均200リットル使う槽で、残りの日数を「今の高さ÷1日に下がる高さ」で見込むと、残りが少ないときに何日多く見込むのか？（容器の目盛り）

企画137の共通の場（場の種2433）：寝かせた円い槽（直径2m・長さ6m）を満杯から1,000回×120日使う。
朝 t の見込み＝h_t÷((h_{t−7}−h_t)÷7)（t≥7、本当の高さ）。本当の残りの日数＝empty_cont−t。
残りが少ないとき＝その朝の量が0L より多く2,000L 以下の朝。主な量＝（見込み−本当）の平均。
場面の乱数は使わない（場面の種2441は使わない）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate_levels, field_check, FIELD_EXPECTED, q_inv, read_cm, seg_area, width,
                    vol_hcyl, D_TANK, L_TANK, USE_MEAN, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2441）。企画137の共通の場、乱数 seed 2433"
FULL_L = float(vol_hcyl(D_TANK) * 1000)
HALF_L = FULL_L / 2
BANDS = {"V_0_2000": (0.0, 2000.0), "V_0_1000": (0.0, 1000.0), "V_1000_2000": (1000.0, 2000.0),
         "middle_half_pm1000": (HALF_L - 1000.0, HALF_L + 1000.0)}


def estimate(H, win, read=False):
    """朝 t の見込み＝h_t÷((h_{t−win}−h_t)÷win)。t<win と下がりが0以下の朝は nan"""
    h = read_cm(H) if read else H
    est = np.full(H.shape, np.nan)
    drop = (h[:, :-win] - h[:, win:]) / win
    with np.errstate(divide="ignore", invalid="ignore"):
        est[:, win:] = np.where(drop > 0, h[:, win:] / drop, np.nan)
    return est


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q05": float(q_inv(x, 0.05)), "q50": float(q_inv(x, 0.5)),
            "q95": float(q_inv(x, 0.95))}


def band_stats(est, act, V, alive, lo, hi):
    m = (V > lo) & (V <= hi) & ~np.isnan(est) & alive
    e, a = est[m], act[m]
    return {"lo_L": lo, "hi_L": hi, "n": int(m.sum()), "est_days_mean": float(e.mean()), "act_days_mean": float(a.mean()),
            "est_minus_act": summ(e - a), "ratio_of_means": float(e.mean() / a.mean()),
            "share_est_over_act": float(np.mean(e > a))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    use = make_field()
    sim = simulate_levels(use)
    V, H = sim["V"], sim["h"]
    t_idx = np.arange(V.shape[1])
    act = sim["empty_cont"][:, None] - t_idx[None, :]
    alive = t_idx[None, :] < sim["empty_day"][:, None]

    est7 = estimate(H, 7)
    main_res = {k: band_stats(est7, act, V, alive, lo, hi) for k, (lo, hi) in BANDS.items()}
    # 比べる式：今の高さで1日の下がりを測れたときの 見込み÷本当 ≒ h×幅(h)÷断面積(h)
    m = (V > 0) & (V <= 2000) & ~np.isnan(est7) & alive
    hm = H[m]
    fr = hm * width(hm) / seg_area(hm)
    inst_est = H * L_TANK * width(H) * 1000 / USE_MEAN   # 今の高さの下がり（平均の使う量）で見込んだ日数
    main_res["formula"] = {
        "ratio_hw_over_A_mean_V_0_2000": float(fr.mean()),
        "ratio_hw_over_A_at": {str(h): float(h * width(h) / seg_area(h)) for h in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)},
        "inst_est_minus_act_V_0_2000": float((inst_est[m] - act[m]).mean()),
        "inst_est_days_V_0_2000": float(inst_est[m].mean()),
        "h_mean_V_0_2000_m": float(hm.mean()), "h_range_V_0_2000_m": [float(hm.min()), float(hm.max())],
        "h_at_2000L_m": float(np.interp(2.0, vol_hcyl(np.linspace(0, 1, 100001)), np.linspace(0, 1, 100001))),
        "drop7_measured_mid_height_m_mean": float(((H[:, :-7] + H[:, 7:]) / 2)[m[:, 7:]].mean()),
    }
    out["main"] = main_res
    # 確かめ：直前の日数・1cm の読み
    robust = []
    for win, read in ((1, False), (3, False), (7, False), (14, False), (7, True)):
        e = estimate(H, win, read)
        row = {"win_days": win, "read_1cm": read}
        for k, (lo, hi) in BANDS.items():
            b = band_stats(e, act, V, alive, lo, hi)
            row[k] = {"n": b["n"], "est": b["est_days_mean"], "act": b["act_days_mean"],
                      "diff": b["est_minus_act"]["mean"], "ratio": b["ratio_of_means"]}
        robust.append(row)
    out["robust"] = robust
    # 量の帯ごと（1,000L ごと）
    bands = []
    edges = np.arange(0, 19000, 1000.0)
    for lo in edges:
        hi = min(lo + 1000.0, FULL_L)
        if lo >= FULL_L:
            break
        mm = (V > lo) & (V <= hi) & ~np.isnan(est7) & alive
        if mm.sum() == 0:
            continue
        b = band_stats(est7, act, V, alive, lo, hi)
        bands.append({"V_lo_L": lo, "V_hi_L": hi, "n": b["n"], "h_mean_m": float(H[mm].mean()),
                      "est_days": b["est_days_mean"], "act_days": b["act_days_mean"],
                      "diff_days": b["est_minus_act"]["mean"], "ratio": b["ratio_of_means"],
                      "formula_ratio_hw_over_A_mean": float((H[mm] * width(H[mm]) / seg_area(H[mm])).mean())})
    out["by_volume_band"] = bands
    with open(RES / "by_volume_band.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bands[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in bands:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    with open(RES / "robust.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["win_days", "read_1cm", "band", "n", "est_days", "act_days", "diff_days", "ratio"])
        for r in robust:
            for k in BANDS:
                d = r[k]
                w.writerow([r["win_days"], r["read_1cm"], k, d["n"], round(d["est"], 6), round(d["act"], 6),
                            round(d["diff"], 6), round(d["ratio"], 6)])
    # data：1回目の朝ごとの見込み（7日）と本当
    with open(DATA / "run1_mornings.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t", "V_L", "h_m", "est7_days", "act_days"])
        for t in range(int(sim["empty_day"][0])):
            e = est7[0, t]
            w.writerow([t, round(float(V[0, t]), 3), round(float(H[0, t]), 6),
                        "" if np.isnan(e) else round(float(e), 4), round(float(act[0, t]), 4)])
    with open(DATA / "formula_ratio_curve.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["h_m", "V_L", "ratio_hw_over_A"])
        for h in np.round(np.arange(0.01, 2.0, 0.01), 2):
            w.writerow([h, round(float(vol_hcyl(h) * 1000), 3), round(float(h * width(h) / seg_area(h)), 6)])

    # 図1：量の帯ごとの見込みと本当（7日）
    x = np.array([(b["V_lo_L"] + b["V_hi_L"]) / 2 for b in bands])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(x, [b["est_days"] for b in bands], "o-", color=ORANGE, label="見込み（今の高さ÷直前7日の1日の下がり）")
    ax.plot(x, [b["act_days"] for b in bands], "o-", color=BLUE, label="本当の残りの日数")
    ax.axvspan(0, 2000, color=LIGHT, alpha=0.4, lw=0)
    ax.text(1000, 30, "残りが\n少ない\n（2,000L\n以下）", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xlabel("その朝の量（L、1,000L ごとの帯の真ん中）")
    ax.set_ylabel("残りの日数（日、帯の平均）")
    ax.set_xlim(0, 19000); ax.set_ylim(0, None)
    ax.set_title("量が少ない帯ほど、見込みは本当より割合で長くなる（1,000回×120日）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2441_est_vs_actual_by_volume.png", SRC)

    # 図2：見込み÷本当（帯ごと）と式 h×幅÷断面積
    hh = np.linspace(0.005, 1.995, 400)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(vol_hcyl(hh) * 1000, hh * width(hh) / seg_area(hh), color=GRAY, lw=2,
            label="式：今の高さで下がりを測れたとき（h×幅÷断面積）")
    ax.plot(x, [b["ratio"] for b in bands], "o", color=ORANGE, label="直前7日の下がりで見込んだとき（帯の平均の比）")
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.axhline(1.5, color=GRAY, lw=0.8, ls="--")
    ax.text(18500, 1.52, "底に近づくと式は1.5に近づく", ha="right", va="bottom", fontsize=8.5, color=GRAY)
    ax.set_xlabel("その朝の量（L）")
    ax.set_ylabel("見込み÷本当の残りの日数")
    ax.set_xlim(0, 19000); ax.set_ylim(0.5, 2.0)
    ax.set_title("底の近くほど、高さで割った見込みは本当より長くなる")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2441_ratio_vs_formula.png", SRC)

    # 図3：直前の日数を変えたときの差（2,000L 以下）
    labels = ["直前1日", "直前3日", "直前7日", "直前14日", "直前7日\n（1cm の読み）"]
    vals = [r["V_0_2000"]["diff"] for r in robust]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bars = ax.bar(labels, vals, color=[LIGHT, LIGHT, ORANGE, LIGHT, LIGHT], edgecolor=GRAY)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.05, f"+{v:.3f}日", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("見込み−本当の平均（日）")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title("量2,000L 以下の朝：下がりを測る日数を長くするほど多く見込む")
    save(fig, "a2441_diff_by_window.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    out_dump = dict(out); out_dump.pop("run_sec")
    with open(RES / "a2441_main.json", "w") as f:
        json.dump(out_dump, f, ensure_ascii=False, indent=1)
    print(json.dumps({"all_equal": out["field_check"]["all_equal"], "sec": out["run_sec"]}))


if __name__ == "__main__":
    main()
