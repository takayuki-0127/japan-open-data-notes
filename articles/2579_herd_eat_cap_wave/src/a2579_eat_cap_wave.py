"""2579 1匹が1日に食べる上限を入れると、数の波の山と谷の開きは何倍に縮むのか？（箱庭の生き物）

企画149の共通の場（場の種2577）に、1匹が1日に食べる上限0.5匹（その日に食べられる数を ⌊0.5×食べる側の数⌋ まで）を入れる。
式の1本の開き（山の平均÷谷の平均）と、1匹ずつ（種2579）で両方が1,000日いた回の開きの中央値を、上限なしと比べる。
確かめ：上限1.0・0.4・0.3、1匹ずつの上限なしを同じ種2579で流した値。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, wave, gone_day, field_check, FIELD_EXPECTED, FIELD_SEED, q_inv, round_half_up as r,
                    MEET, BIRTH_P, LOSS_P, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2579
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の箱庭のゲーム、企画149の共通の場（場の種2577）"
CAPS = [None, 1.0, 0.5, 0.4, 0.3]
MAIN_CAP = 0.5


def cname(c):
    return "上限なし" if c is None else f"上限{c:g}匹"


def eaten_formula(d, cap):
    """式の1本の、その日に食べられた数 E と、上限がなかったら食べられた数 E0（食べる側の数の動きから逆算）"""
    N, P = d["N"][:, 0], d["P"][:, 0]
    E = (P[1:] - (1 - LOSS_P) * P[:-1]) / BIRTH_P
    ph = 1 - np.exp(-MEET * P[:-1])
    E0 = (N[1:] + E) * ph            # ⑤の前の数×食べられる確率（隠れる場所なし）
    ok = P[1:] > 0
    bind = ok & (cap is not None) & (E0 > (cap if cap is not None else np.inf) * P[:-1] + 1e-9)
    return E, E0, bind


def det_row(c):
    d = simulate(det=True, cap=c)
    N, P = d["N"][:, 0], d["P"][:, 0]
    w = wave(N)
    _, _, bind = eaten_formula(d, c)
    return d, {"cap": "" if c is None else c, "name": cname(c), "det_n_peaks": int(w["n_peaks"]),
               "det_period": r(w["period"], 3), "det_peak_mean": r(w["peak_mean"], 3),
               "det_trough_mean": r(w["trough_mean"], 3), "det_ratio": r(w["ratio"], 3),
               "det_N_max": r(N.max(), 3), "det_N_min_after_peak1": r(N[w["peak_days"][0]:].min(), 3),
               "det_P_peak_mean": r(wave(P)["peak_mean"], 3),
               "det_gone_N": bool(gone_day(N) >= 0), "det_gone_P": bool(gone_day(P) >= 0),
               "det_cap_bind_days": int(bind.sum())}


def sto_row(c, seed):
    s = simulate(seed=seed, cap=c)
    gN, gP = gone_day(s["N"]), gone_day(s["P"])
    al = (gN < 0) & (gP < 0)
    rat = []
    for j in np.nonzero(al)[0]:
        w = wave(s["N"][:, j])
        if w["n_peaks"] >= 2:
            rat.append(w["ratio"])
    rat = np.array(rat)
    return {"seed": seed, "runs_alive_both": int(al.sum()), "runs_with_2peaks": int(len(rat)),
            "sto_ratio_median": r(np.median(rat), 3) if len(rat) else "",
            "sto_ratio_q10": r(q_inv(rat, 0.1), 3) if len(rat) else "", "sto_ratio_q90": r(q_inv(rat, 0.9), 3) if len(rat) else "",
            "gone_N_pct": r(100 * (gN >= 0).mean(), 1), "gone_P_pct": r(100 * (gP >= 0).mean(), 1),
            "gone_both_pct": r(100 * ((gN >= 0) & (gP >= 0)).mean(), 1)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rows, dets = [], {}
    for c in CAPS:
        d, dr = det_row(c)
        dets[c] = d
        dr.update(sto_row(c, NO))
        rows.append(dr)
        print(cname(c), round(time.time() - t0, 1))
    field = sto_row(None, FIELD_SEED)       # 共通の場（種2577）の上限なし
    base = rows[0]; m = rows[CAPS.index(MAIN_CAP)]
    out["main"] = {
        "cap": MAIN_CAP, "predator_need_per_day": r(LOSS_P / BIRTH_P, 3),
        "formula_no_cap": {k: base[k] for k in base if k.startswith("det_")},
        "formula_cap": {k: m[k] for k in m if k.startswith("det_")},
        "formula_ratio_change_times": r(m["det_ratio"] / base["det_ratio"], 3),
        "individual_no_cap_seed2579": {k: base[k] for k in base if not k.startswith("det_") and k not in ("cap", "name")},
        "individual_cap_seed2579": {k: m[k] for k in m if not k.startswith("det_") and k not in ("cap", "name")},
        "individual_ratio_change_times": r(m["sto_ratio_median"] / base["sto_ratio_median"], 3),
        "individual_no_cap_seed2577": field,
    }
    out["by_cap"] = rows

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_cap.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")
    E, E0, bind = eaten_formula(dets[MAIN_CAP], MAIN_CAP)
    Eb, _, _ = eaten_formula(dets[None], None)
    with open(DATA / "formula_series.csv", "w", encoding="utf-8") as f:
        f.write("day,prey_no_cap,predator_no_cap,eaten_no_cap,prey_cap05,predator_cap05,eaten_cap05,eaten_without_cap05,cap05_limit,cap05_bind\n")
        dn, dc = dets[None], dets[MAIN_CAP]
        for t in range(1001):
            if t == 0:
                f.write(f"0,{dn['N'][0,0]:.6f},{dn['P'][0,0]:.6f},,{dc['N'][0,0]:.6f},{dc['P'][0,0]:.6f},,,,\n")
            else:
                f.write(f"{t},{dn['N'][t,0]:.6f},{dn['P'][t,0]:.6f},{Eb[t-1]:.6f},{dc['N'][t,0]:.6f},{dc['P'][t,0]:.6f},"
                        f"{E[t-1]:.6f},{E0[t-1]:.6f},{MAIN_CAP * dc['P'][t-1,0]:.6f},{int(bind[t-1])}\n")

    # ---- 図1：式の1本、上限なしと上限0.5 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    days = np.arange(1001)
    ax.plot(days, dets[None]["N"][:, 0], color=GRAY, lw=1.1, label=f"上限なし（開き{base['det_ratio']:.3f}倍）")
    ax.plot(days, dets[MAIN_CAP]["N"][:, 0], color=BLUE, lw=1.5, label=f"上限0.5匹（開き{m['det_ratio']:.3f}倍）")
    ax.set_xlim(0, 1000); ax.set_ylim(0, None)
    ax.set_xlabel("日"); ax.set_ylabel("食べられる側の数（匹）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("式の1本：上限を入れると、山は高く、谷は深く、周期は長くなった")
    save(fig, f"a{NO}_formula_wave.png", SRC + "。式＝1日ずつ期待値で進めた1本")

    # ---- 図2：上限0.5 の式で、食べられた数と上限 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    dd = np.arange(1, 1001)
    ax.plot(dd, E0, color=GRAY, lw=1.0, ls="--", label="上限がなければその日に食べられた数")
    ax.plot(dd, MAIN_CAP * dets[MAIN_CAP]["P"][:-1, 0], color=ORANGE, lw=1.0, label="上限（0.5×食べる側の数）")
    ax.plot(dd, E, color=BLUE, lw=1.5, label="その日に食べられた数")
    ax.set_xlim(0, 400); ax.set_ylim(0, None)
    ax.set_xlabel("日（0〜400日目）"); ax.set_ylabel("1日に食べられた数（匹）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"上限0.5匹の式：食べられる数が上限で止まった日は1,000日のうち{m['det_cap_bind_days']}日")
    save(fig, f"a{NO}_eaten_vs_cap.png", SRC + "。式の1本。食べられた数は食べる側の数の動きから逆算した")

    # ---- 図3：上限ごとの開きといなくなる割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    labs = [x["name"].replace("上限", "上限\n") for x in rows]
    x = np.arange(len(rows))
    dv = [x_["det_ratio"] for x_ in rows]
    for i, v in enumerate(dv):
        axes[0].plot(i, v, "o", color=BLUE if CAPS[i] == MAIN_CAP else (GRAY if CAPS[i] is None else INK), ms=8)
        axes[0].text(i, v * 1.25, f"{v:.3f}", ha="center", fontsize=8.5)
    axes[0].set_xlim(-0.6, len(rows) - 0.4)
    axes[0].set_yscale("log"); axes[0].set_ylim(10, max(dv) * 3)
    yt = [10, 20, 50, 100, 200, 500, 1000, 2000]
    axes[0].set_yticks(yt); axes[0].set_yticklabels([f"{v:,}" for v in yt]); axes[0].minorticks_off()
    axes[0].set_xticks(x); axes[0].set_xticklabels(labs, fontsize=8.5)
    axes[0].set_ylabel("開き（倍、目盛りは対数）"); axes[0].set_title("式の開き")
    w = 0.38
    gN = [x_["gone_N_pct"] for x_ in rows]; gP = [x_["gone_P_pct"] for x_ in rows]
    axes[1].bar(x - w / 2, gN, width=w, color=BLUE, label="食べられる側")
    axes[1].bar(x + w / 2, gP, width=w, color=ORANGE, label="食べる側")
    for i in range(len(rows)):
        axes[1].text(i - w / 2, gN[i] + 1.5, f"{gN[i]:.1f}", ha="center", fontsize=7.5)
        axes[1].text(i + w / 2, gP[i] + 1.5, f"{gP[i]:.1f}", ha="center", fontsize=7.5)
    axes[1].set_ylim(0, 105); axes[1].set_xticks(x); axes[1].set_xticklabels(labs, fontsize=8.5)
    axes[1].set_ylabel("1,000日のうちにいなくなった割合（%）"); axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[1].set_title("1匹ずつ（種2579、1,000回）")
    fig.suptitle("1匹が1日に食べる上限を変える", y=1.02)
    save(fig, f"a{NO}_by_cap.png", SRC + "。1匹ずつは上限ごとに種2579で流した")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
