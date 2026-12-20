"""2397 芯の直径76mm・外の直径300mm・厚さ0.1mmの巻きは、輪の面積を厚さで割ると何mになり、1巻きずつ足した長さとどれだけ違うのか？（巻いた長さ）

企画134の共通の場（場の種2397）の決まった巻き（芯76mm・外300mm・厚さ0.1mm・すき間2%、巻きごとのばらつき z_std）。
見込み＝π(読み²−76²)/4÷0.1、1巻きずつ足した長さ＝本当の長さ L（真ん中の周の合計）。
差を「すき間（厚さと送りの違い）」「読み」「巻きごとのばらつき」に分ける。場面の乱数は使わない（場面の種2397は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_rolls, std_roll, read_mm, est_len, field_check, q_inv, FIELD_EXPECTED,
                    STD_CORE, STD_OUTER, STD_T, STD_AIR, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2397）。企画134の共通の場（乱数 seed 2397）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def one(f, air=STD_AIR, wrap_sd=0.03):
    s = std_roll(f, air=air, wrap_sd=wrap_sd)
    Dr = float(read_mm(s["D"]))
    p = STD_T * (1 + air)
    est = float(est_len(Dr, STD_CORE, STD_T))
    est_p = float(est_len(Dr, STD_CORE, p))
    est_px = float(est_len(s["D"], STD_CORE, p))
    L = float(s["L"])
    return {"air": air, "wrap_sd": wrap_sd, "N": int(s["N"]), "D": float(s["D"]), "D_read": Dr, "true_m": L / 1000,
            "est_m": est / 1000, "est_pitch_m": est_p / 1000, "est_pitch_exactD_m": est_px / 1000,
            "diff_m": (est - L) / 1000, "over_pct": 100 * (est / L - 1), "over_pitch_pct": 100 * (est_p / L - 1),
            "over_pitch_exactD_pct": 100 * (est_px / L - 1)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
        for x in rows:
            fh.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    f = make_field()
    got = field_check(f)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ：決まった巻き ----
    m = one(f)
    m["part_air_m"] = m["est_m"] - m["est_pitch_m"]                    # 厚さ0.1 と送り0.102 の違い（すき間）の分
    m["part_read_m"] = m["est_pitch_m"] - m["est_pitch_exactD_m"]      # 読み（300mm）と本当の外の直径の違いの分
    m["part_wrap_m"] = m["est_pitch_exactD_m"] - m["true_m"]           # 残り：巻きごとのばらつきの分
    out["main"] = m

    # ---- 比べる式：送りが一定なら、真ん中の周の合計＝輪の面積÷送り（差0） ----
    s0 = std_roll(f, wrap_sd=0.0)
    p = STD_T * (1 + STD_AIR)
    area_over_p = float(est_len(s0["D"], STD_CORE, p))
    out["formula_const_pitch"] = {"N": int(s0["N"]), "D": float(s0["D"]), "sum_mid_m": float(s0["L"]) / 1000,
                                  "area_over_pitch_m": area_over_p / 1000, "diff_mm": area_over_p - float(s0["L"])}

    # ---- 確かめ：すき間0〜4%、巻きごとのばらつき0 ----
    rob = [one(f, air=a) for a in (0.0, 0.01, 0.02, 0.03, 0.04)]
    rob.append(one(f, air=STD_AIR, wrap_sd=0.0))
    out["robust"] = rob

    # ---- 確かめ：共通の場の1,000巻 ----
    W = field_rolls(f)
    Dr = read_mm(W["D"])
    est = est_len(Dr, f["core"], f["t"])
    est_p = est_len(Dr, f["core"], f["t"] * (1 + f["air"]))
    over = 100 * (est / W["L"] - 1)
    over_p = 100 * (est_p / W["L"] - 1)
    out["field"] = {"over_pct": summ(over), "over_pitch_pct": summ(over_p),
                    "air_pct_mean": float(100 * f["air"].mean()),
                    "over_minus_air_pct": summ(over - 100 * f["air"]),
                    "sum_true_m": float(W["L"].sum() / 1000), "sum_est_m": float(est.sum() / 1000),
                    "sum_over_pct": float(100 * (est.sum() / W["L"].sum() - 1)),
                    "n_over_positive": int((over > 0).sum())}

    with open(RES / "a2397_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "rolls_est_vs_true.csv", "w", encoding="utf-8") as fh:
        fh.write("roll,core_mm,t_mm,air,N,D_mm,D_read_mm,true_m,est_m,over_pct,over_pitch_pct\n")
        for j in range(len(over)):
            fh.write(f"R{j + 1:04d},{int(f['core'][j])},{f['t'][j]:.6f},{f['air'][j]:.6f},{int(W['N'][j])},{W['D'][j]:.4f},"
                     f"{int(Dr[j])},{W['L'][j] / 1000:.6f},{est[j] / 1000:.6f},{over[j]:.6f},{over_p[j]:.6f}\n")
    with open(DATA / "std_roll_steps.csv", "w", encoding="utf-8") as fh:
        fh.write("step,length_m\n")
        for k, v in [("area_t0.1_read", m["est_m"]), ("area_pitch0.102_read", m["est_pitch_m"]),
                     ("area_pitch0.102_trueD", m["est_pitch_exactD_m"]), ("wrap_sum_true", m["true_m"])]:
            fh.write(f"{k},{v:.6f}\n")

    # ---- 図1：見込みから1巻きずつ足した長さまで ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    labs = ["輪の面積÷厚さ\n（厚さ0.1mm・読み300mm）", "送り0.102mm で割る\n（読み300mm）",
            "送り0.102mm で割る\n（本当の外の直径）", "1巻きずつ足した長さ\n（本当の長さ）"]
    vals = [m["est_m"], m["est_pitch_m"], m["est_pitch_exactD_m"], m["true_m"]]
    cols = [ORANGE, LIGHT, LIGHT, BLUE]
    ax.axhline(m["true_m"], color=BLUE, lw=0.8, ls=":")
    for i, v in enumerate(vals):
        ax.plot([i], [v], "o", color=cols[i], ms=10, mec=INK if i in (1, 2) else cols[i], mew=0.6)
        if i in (1, 2):
            ax.text(i, v - 0.9, f"{v:.3f}m", ha="center", va="top", fontsize=9)
        else:
            ax.text(i, v + 0.9, f"{v:.3f}m", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5); ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(644, 666); ax.set_ylabel("長さ（m）")
    ax.set_title("決まった巻き（芯76mm・外300mm・厚さ0.1mm・すき間2%）")
    save(fig, "a2397_steps.png", SRC)

    # ---- 図2：すき間を変えたときの見込みの多さ ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rr = [r for r in rob if r["wrap_sd"] > 0]
    xa = [100 * r["air"] for r in rr]
    ax.plot(xa, [r["over_pct"] for r in rr], "o-", color=ORANGE, label="厚さ0.1mm で割った見込み")
    ax.plot(xa, [r["over_pitch_pct"] for r in rr], "s-", color=BLUE, label="送り（厚さ×(1＋すき間)）で割った見込み")
    ax.plot(xa, xa, ":", color=GRAY, label="すき間と同じ割合（目安）")
    for r in rr:
        ax.text(100 * r["air"] + 0.08, r["over_pct"] - 0.12, f"{r['over_pct']:+.3f}%", ha="left", va="top", fontsize=8.5, color=ORANGE)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("すき間（%）"); ax.set_ylabel("見込み÷1巻きずつ足した長さ−1（%）")
    ax.set_xticks(xa); ax.set_xlim(-0.3, 4.6); ax.set_ylim(-0.8, 4.6)
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    ax.set_title("決まった巻きで、すき間だけを0〜4% に変える")
    save(fig, "a2397_by_air.png", SRC)

    # ---- 図3：共通の場の1,000巻 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.scatter(100 * f["air"], over, s=7, color=BLUE, alpha=0.5, label="1巻ずつ（厚さで割った見込み）")
    ax.plot([0, 4], [0, 4], "-", color=ORANGE, lw=1.2, label="すき間と同じ割合（目安）")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("すき間（%）"); ax.set_ylabel("見込み÷本当の長さ−1（%）")
    ax.set_title(f"共通の場の1,000巻（平均 {out['field']['over_pct']['mean']:+.3f}%）")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, "a2397_field_scatter.png", SRC)

    print("sec", round(time.time() - t0, 2), "all_equal", got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
