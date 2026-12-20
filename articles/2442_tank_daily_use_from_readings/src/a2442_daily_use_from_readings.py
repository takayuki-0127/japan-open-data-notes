"""2442 毎朝の読みで前の日との差を1日の使った量とすると、1cm刻みの読みの丸めで、1日の量は何リットル振れるのか？（容器の目盛り）

企画137の共通の場（場の種2433）：寝かせた円い槽（直径2m・長さ6m）を満杯から1,000回×120日使う。
読んだ量＝vol_hcyl(read_cm(h))。1日の使った量の読み＝前の朝の読んだ量−その朝の読んだ量。
ずれ＝読み−本当の使う量。その朝の量が0より大きい日だけ。主な量＝真ん中の帯（その朝の高さ0.8〜1.2m、
前の朝が1.2m 以下）のずれの標準偏差。場を作り直す確かめは make_field(seed=244201〜244205)。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, read_cm, simulate_levels, field_check, FIELD_EXPECTED, q_inv, width, vol_hcyl,
                    D_TANK, L_TANK, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2442）。企画137の共通の場、乱数 seed 2433"
SEED_SCENE = 2442


def read_step(h, step):
    """高さの読み：step 刻みに四捨五入。step＝0.01 は common の read_cm をそのまま使う（ほかの刻みも同じ作り）"""
    if step == 0.01:
        return read_cm(h)
    return np.floor(np.round(np.asarray(h, dtype=float) / step, 9) + 0.5) * step


def formula_sd(step, w=D_TANK, L=L_TANK):
    """真ん中（幅 w）で、2回の読みの丸め（それぞれ ±L×w×step/2 の一様）の差の標準偏差（L）"""
    return L * w * step * 1000 / np.sqrt(6)


def masks(V, H, lag=1):
    alive = V[:, lag:] > 0
    mid = alive & (H[:, lag:] >= 0.8) & (H[:, lag:] <= 1.2) & (H[:, :-lag] <= 1.2)
    low = alive & (H[:, :-lag] <= 0.3)
    return alive, mid, low


def calc(use, V, H, step=0.01, lag=1):
    Vr = vol_hcyl(read_step(H, step)) * 1000
    meas = (Vr[:, :-lag] - Vr[:, lag:]) / lag
    cs = np.concatenate([np.zeros((len(use), 1)), np.cumsum(use, axis=1)], axis=1)
    true = (cs[:, lag:] - cs[:, :-lag]) / lag          # その lag 日の本当の使う量の平均
    err = meas - true
    alive, mid, low = masks(V, H, lag)
    return {"meas": meas, "true": true, "err": err, "alive": alive, "mid": mid, "low": low}


def stats(c):
    e, m = c["err"], c["mid"]
    return {"n_all": int(c["alive"].sum()), "n_mid": int(m.sum()), "n_low": int(c["low"].sum()),
            "sd_err_mid": float(e[m].std()), "sd_err_all": float(e[c["alive"]].std()),
            "sd_err_low": float(e[c["low"]].std()), "mean_err_mid": float(e[m].mean()),
            "q05_err_mid": float(q_inv(e[m], 0.05)), "q95_err_mid": float(q_inv(e[m], 0.95)),
            "max_abs_err_mid": float(np.abs(e[m]).max()),
            "sd_meas_mid": float(c["meas"][m].std()), "sd_true_mid": float(c["true"][m].std()),
            "mean_meas_mid": float(c["meas"][m].mean()), "mean_true_mid": float(c["true"][m].mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    use = make_field()
    sim = simulate_levels(use)
    V, H = sim["V"], sim["h"]

    c1 = calc(use, V, H)
    main_res = stats(c1)
    main_res["formula_sd_mid"] = float(formula_sd(0.01))
    mm = c1["meas"][c1["mid"]]
    main_res["meas_mid_share_near"] = {f"{v}L_pm10": float(np.mean(np.abs(mm - v) <= 10)) for v in (0, 120, 240, 360)}
    out["main"] = main_res
    # 確かめ：読みの刻み、7日の差÷7
    robust = []
    for name, step, lag in (("step_5mm", 0.005, 1), ("step_1cm", 0.01, 1), ("step_2cm", 0.02, 1),
                            ("step_1cm_7day_div7", 0.01, 7)):
        s = stats(calc(use, V, H, step, lag))
        robust.append({"case": name, "step_m": step, "lag_days": lag, **s,
                       "formula_sd_mid": float(formula_sd(step) / lag)})
    out["robust"] = robust
    # 確かめ：場を作り直す
    reseed = []
    for k in range(1, 6):
        seed = SEED_SCENE * 100 + k
        u2 = make_field(seed=seed)
        s2 = simulate_levels(u2)
        st = stats(calc(u2, s2["V"], s2["h"]))
        reseed.append({"seed": seed, "sd_err_mid": st["sd_err_mid"], "sd_err_all": st["sd_err_all"],
                       "sd_err_low": st["sd_err_low"], "n_mid": st["n_mid"], "max_abs_err_mid": st["max_abs_err_mid"]})
    out["reseed"] = reseed
    # 高さの帯ごと（前の朝の高さ 10cm ごと）と式 L×幅(h)×0.01÷√6
    hb = []
    e, alive = c1["err"], c1["alive"]
    hp = H[:, :-1]
    for lo in np.round(np.arange(0.0, 2.0, 0.1), 1):
        m = alive & (hp > lo) & (hp <= lo + 0.1)
        if m.sum() < 30:
            continue
        hmid = float(hp[m].mean())
        hb.append({"h_prev_lo_m": float(lo), "h_prev_hi_m": float(round(lo + 0.1, 1)), "n": int(m.sum()),
                   "h_prev_mean_m": hmid, "sd_err_L": float(e[m].std()),
                   "formula_sd_at_mean_h_L": float(L_TANK * width(hmid) * 0.01 * 1000 / np.sqrt(6))})
    out["by_height_band"] = hb

    with open(RES / "a2442_main.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        keys = ["case", "step_m", "lag_days", "n_mid", "sd_err_mid", "formula_sd_mid", "sd_err_all", "sd_err_low",
                "q05_err_mid", "q95_err_mid", "max_abs_err_mid"]
        w.writerow(keys)
        for r in robust:
            w.writerow([round(r[k], 6) if isinstance(r[k], float) else r[k] for k in keys])
    with open(RES / "by_height_band.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hb[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in hb:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    # data：1回目の毎朝の読みと本当
    with open(DATA / "run1_daily.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["day", "h_prev_m", "h_m", "read_prev_m", "read_m", "use_true_L", "use_read_L", "err_L"])
        for t in range(int(sim["empty_day"][0]) - 1):
            w.writerow([t + 1, round(float(H[0, t]), 6), round(float(H[0, t + 1]), 6),
                        round(float(read_step(H[0, t], 0.01)), 2), round(float(read_step(H[0, t + 1], 0.01)), 2),
                        round(float(use[0, t]), 3), round(float(c1["meas"][0, t]), 3), round(float(c1["err"][0, t]), 3)])

    # 図1：真ん中の帯のずれの分布
    em = e[c1["mid"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(em, bins=np.arange(-130, 131, 5), color=LIGHT, edgecolor=BLUE, lw=0.6)
    q05, q95 = main_res["q05_err_mid"], main_res["q95_err_mid"]
    for q in (q05, q95):
        ax.axvline(q, color=ORANGE, lw=1.2, ls="--")
    ax.text(q95 + 3, ax.get_ylim()[1] * 0.9, f"95%点\n+{q95:.3f}L", color=ORANGE, fontsize=9, va="top")
    ax.text(q05 - 3, ax.get_ylim()[1] * 0.9, f"5%点\n{q05:.3f}L", color=ORANGE, fontsize=9, va="top", ha="right")
    ax.set_xlabel("読んだ1日の量−本当の使う量（L）")
    ax.set_ylabel("日数（1,000回の合計）")
    ax.set_title(f"真ん中の帯（高さ0.8〜1.2m）のずれ：標準偏差 {main_res['sd_err_mid']:.3f}L")
    save(fig, "a2442_err_hist_middle.png", SRC)

    # 図2：高さの帯ごとの標準偏差と式
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = [(r["h_prev_lo_m"] + r["h_prev_hi_m"]) / 2 for r in hb]
    hh = np.linspace(0.0, 2.0, 401)
    ax.plot(hh, L_TANK * width(hh) * 0.01 * 1000 / np.sqrt(6), color=GRAY, lw=2, label="式：長さ×幅×0.01m÷√6")
    ax.plot(xs, [r["sd_err_L"] for r in hb], "o", color=ORANGE, label="数えた標準偏差（前の朝の高さ10cm ごと）")
    ax.set_xlabel("前の朝の高さ（m）")
    ax.set_ylabel("1日の量のずれの標準偏差（L）")
    ax.set_xlim(0, 2.0); ax.set_ylim(0, 60)
    ax.set_title("液の面が広い高さほど、1cm の丸めで1日の量が大きく振れる")
    ax.legend(loc="lower center", fontsize=9, frameon=False)
    save(fig, "a2442_sd_by_height.png", SRC)

    # 図3：1回目の60〜80日目の読んだ量と本当
    fig, ax = plt.subplots(figsize=(8, 4.5))
    d0, d1 = 40, 60
    days = np.arange(d0, d1 + 1)
    ax.plot(days, use[0, d0 - 1:d1], "o-", color=BLUE, label="本当の使う量")
    ax.plot(days, c1["meas"][0, d0 - 1:d1], "s--", color=ORANGE, label="読みの差で出した量（1cm 刻み）")
    ax.set_xlabel("日（1回目）")
    ax.set_ylabel("1日の量（L）")
    ax.set_ylim(0, None)
    ax.set_xticks(np.arange(d0, d1 + 1, 2))
    ax.set_title(f"1回目の{d0}〜{d1}日目：読みの差は本当の量の上下に大きく振れる")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    save(fig, "a2442_run1_days.png", SRC)

    print(json.dumps({"all_equal": out["field_check"]["all_equal"], "sec": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
