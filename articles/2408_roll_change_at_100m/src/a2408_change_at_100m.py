"""2408 残り100mで巻きを替える目安を外の直径で決めると、1mm刻みの読みで、実際に替えるときの残りは何mから何mまで振れるのか？（巻いた長さ）

企画134の共通の場（場の種2397）。目安の直径＝輪の面積÷厚さ（芯76mm・厚さ0.1mm）で100m になる直径（136.046mm）
→「外の直径の読みが136mm 以下になったら替える」。読み136mm のとき、本当の外の直径は135.5〜136.5mm のどこか（一様）とする。
場面の種2408 で air = rng.uniform(0, 0.04, 1000)、続けて x = rng.uniform(135.5, 136.5, 1000) の順に引く。
主な値：決まった巻き（すき間2%）を外から1巻きずつほどき、外の直径が x 以下になったときの残り（remaining_at）。
並べる：すき間0 の決まった巻き（読みだけの分）、1,000本ですき間を air にした巻き（芯76・外300・厚さ0.1、
巻きごとのばらつきは場の乱数⑤の先頭1,300列。j 本目は x[j] で替える）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, std_roll, wind, remaining_at, field_check, est_len, q_inv, FIELD_EXPECTED, WRAP_SD,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2408）。企画134の共通の場（乱数 seed 2397）、場面の乱数 seed 2408"
CORE, T, TARGET = 76.0, 0.1, 100_000.0   # mm
W12 = 1300


def summ(v):
    v = np.asarray(v, float)
    return {"min_m": float(v.min()), "q10_m": float(q_inv(v, 0.1)), "q50_m": float(q_inv(v, 0.5)), "q90_m": float(q_inv(v, 0.9)),
            "max_m": float(v.max()), "mean_m": float(v.mean()), "width_m": float(v.max() - v.min()),
            "below100_pct": float(100 * np.mean(v < 100.0))}


def rem_std(S, xs):
    return np.array([remaining_at(S, v) for v in xs]) / 1000


def rem_rolls(z, air, xs):
    n = len(xs)
    p = T * (1 + air)[:, None] * (1 + WRAP_SD * z)
    w = wind(np.full(n, CORE), np.full(n, 300.0), p)
    ok = np.arange(z.shape[1])[None, :] < w["N"][:, None]
    rem = (((2 * w["r"] <= xs[:, None]) & ok) * w["seg"]).sum(axis=1) / 1000
    return rem, w["L"] / 1000


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field()
    z = f["z"][:, :W12].copy()
    S = std_roll(f); S0 = std_roll(f, air=0.0)
    del f
    rng = np.random.default_rng(2408)
    air = rng.uniform(0, 0.04, 1000)
    x = rng.uniform(135.5, 136.5, 1000)

    D_th = float(np.sqrt(CORE ** 2 + 4 * T * TARGET / np.pi))
    base = {"D_threshold_mm": D_th, "read_mm": 136.0, "est_at_read_m": float(est_len(136, CORE, T) / 1000),
            "formula_low_m": float(est_len(135.5, CORE, T) / 1000), "formula_high_m": float(est_len(136.5, CORE, T) / 1000),
            "x_min_mm": float(x.min()), "x_max_mm": float(x.max()), "air_mean": float(air.mean()),
            "std_true_m": float(S["L"] / 1000), "std_N": int(S["N"]), "std_air0_true_m": float(S0["L"] / 1000), "std_air0_N": int(S0["N"])}
    r_std = rem_std(S, x); r_std0 = rem_std(S0, x)
    r_rolls, L_rolls = rem_rolls(z, air, x)
    r_rolls0, _ = rem_rolls(z, np.zeros(1000), x)
    out["setup"] = base
    out["main"] = {"std_air2": summ(r_std), "std_air0": summ(r_std0), "rolls_air_0to4": summ(r_rolls), "rolls_air0": summ(r_rolls0),
                   "formula_x": summ(est_len(x, CORE, T) / 1000)}
    # 1,000本：すき間の大きさと残りの関係
    hi = air >= 0.02
    out["main"]["rolls_air_ge2_mean_m"] = float(r_rolls[hi].mean()); out["main"]["rolls_air_lt2_mean_m"] = float(r_rolls[~hi].mean())
    out["main"]["rolls_corr_air_remaining"] = float(np.corrcoef(air, r_rolls)[0, 1])

    # ---- 確かめ：目安137mm、0.5mm 刻みの読み ----
    rob = []
    for name, xs, rd in [("目安136mm・1mm 刻み（主な置き方）", x, 136.0),
                         ("目安137mm・1mm 刻み", x + 1.0, 137.0),
                         ("目安136.0mm・0.5mm 刻み", 136.0 + (x - 136.0) / 2, 136.0)]:
        a = summ(rem_std(S, xs)); b = summ(rem_std(S0, xs)); c = summ(rem_rolls(z, air, xs)[0])
        rob.append({"variant": name, "read_mm": rd, "x_low_mm": float(xs.min()), "x_high_mm": float(xs.max()),
                    "est_at_read_m": float(est_len(rd, CORE, T) / 1000),
                    "std_min_m": a["min_m"], "std_max_m": a["max_m"], "std_mean_m": a["mean_m"], "std_below100_pct": a["below100_pct"],
                    "std_air0_min_m": b["min_m"], "std_air0_max_m": b["max_m"], "std_air0_below100_pct": b["below100_pct"],
                    "rolls_min_m": c["min_m"], "rolls_max_m": c["max_m"], "rolls_q10_m": c["q10_m"], "rolls_q90_m": c["q90_m"],
                    "rolls_below100_pct": c["below100_pct"]})
    out["robust"] = rob
    print("calc", round(time.time() - t0, 2))

    with open(RES / "a2408_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fp:
            ks = list(rows[0].keys()); fp.write(",".join(ks) + "\n")
            for r in rows:
                fp.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    sm = [{"case": k, **v} for k, v in out["main"].items() if isinstance(v, dict)]
    wcsv(RES / "summary.csv", sm)
    with open(DATA / "draws_remaining.csv", "w", encoding="utf-8") as fp:
        fp.write("k,x_true_D_mm,air,rem_std_air2_m,rem_std_air0_m,rem_roll_air_m,rem_roll_air0_m\n")
        for k in range(1000):
            fp.write(f"{k + 1},{x[k]:.6f},{air[k]:.6f},{r_std[k]:.6f},{r_std0[k]:.6f},{r_rolls[k]:.6f},{r_rolls0[k]:.6f}\n")

    # ---- 図1：替えるときの残りの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bins = np.arange(94.5, 101.6, 0.2)
    ax.axvspan(base["formula_low_m"], base["formula_high_m"], color=LIGHT, alpha=0.35, lw=0, label="見込みの式での幅（読みの±0.5mm）")
    ax.hist(r_rolls, bins=bins, color=GRAY, alpha=0.55, label="1,000本・すき間0〜4%")
    ax.hist(r_std0, bins=bins, histtype="step", color=GREEN, lw=1.8, label="決まった巻き・すき間0")
    ax.hist(r_std, bins=bins, color=ORANGE, alpha=0.85, label="決まった巻き・すき間2%（主な値）")
    ax.axvline(100, color=INK, lw=1.2)
    yl = ax.get_ylim()[1]
    ax.set_ylim(0, yl * 1.45)
    ax.text(100.05, yl * 1.05, "100m", fontsize=9, va="top")
    ax.set_xlabel("替えるときに実際に残っている長さ（m）"); ax.set_ylabel("回の数（1,000回のうち）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("読み136mm で替えると、残りは100m より少ない側に寄る")
    save(fig, "a2408_remaining_hist.png", SRC + "。目安は読み136mm（芯76mm・厚さ0.1mm）")

    # ---- 図2：本当の外の直径と残り ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    o = np.argsort(x)
    ax.plot(x[o], est_len(x[o], CORE, T) / 1000, color=BLUE, lw=1.5, label="見込みの式：輪の面積÷0.1mm")
    ax.plot(x[o], r_std0[o], color=GREEN, lw=1.5, label="決まった巻き・すき間0")
    ax.plot(x[o], r_std[o], color=ORANGE, lw=1.8, label="決まった巻き・すき間2%")
    ax.axhline(100, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("読みが136mm のときの本当の外の直径（mm）"); ax.set_ylabel("残っている長さ（m）")
    ax.set_xlim(135.5, 136.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("同じ読みでも本当の直径で約2m 動き、すき間の分だけ下にずれる")
    save(fig, "a2408_remaining_vs_diameter.png", SRC)

    # ---- 図3：置き方ごとの幅 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    fig.subplots_adjust(left=0.3)
    rows = [("決まった巻き・すき間2%（主な値）", out["main"]["std_air2"], ORANGE),
            ("決まった巻き・すき間0", out["main"]["std_air0"], GREEN),
            ("1,000本・すき間0〜4%", out["main"]["rolls_air_0to4"], GRAY),
            ("1,000本・すき間0", out["main"]["rolls_air0"], GRAY),
            ("見込みの式（本当の直径で）", out["main"]["formula_x"], BLUE)]
    for i, (lab, s, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([s["min_m"], s["max_m"]], [y, y], color=col, lw=2)
        ax.plot([s["q10_m"], s["q90_m"]], [y, y], color=col, lw=8, solid_capstyle="butt")
        ax.text(101.4, y, f"{s['min_m']:.3f}〜{s['max_m']:.3f}m（100m 未満 {s['below100_pct']:.1f}%）", va="center", fontsize=8.5)
    ax.axvline(100, color=INK, lw=0.8, ls="--")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9)
    ax.set_xlim(94.5, 106.5); ax.set_xlabel("替えるときの残り（m）。細い線は最小〜最大、太い線は10%点〜90%点")
    ax.set_title("すき間がばらつくと、残りは95m から101m まで振れる")
    save(fig, "a2408_ranges.png", SRC + "。どれも読み136mm で替える")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
