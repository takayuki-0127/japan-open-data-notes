"""2589 仕上がり100mmで縮む割合10%のとき、型を「×1.1」で110mmにすると仕上がりは何mmになり、「÷0.9」の型とは何mm違うのか？（縮みの見込み）

企画150の共通の場（場の種2589）の物10,000個を使う。この場面は焼くだけで縮む1段の物とし、
縮む割合＝焼く縮み（縦）fx（平均10%、厚さで変わるばらつき）、乾かす縮み d＝0。
型を「×1.1」（足して戻す、110mm）と「÷0.9」（割って戻す、111.1111mm）で決め、仕上がりと許容差±1%に入る割合を比べる。
この場面は場面の乱数を使わない（場面の種2589は場の種と同じ番号。場の作り直しの確かめは make_field(seed=2589×100＋k)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, finish, mold_div, mold_mul, pass_rate, field_check, q_inv, round_half_up,
                    FIELD_EXPECTED, TARGET, TOL, D_MEAN, F_MEAN, MOLD, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2589
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画150の共通の場（架空の焼き物10,000個、乱数 seed 2589）"


def one_stage(P, s_mean=F_MEAN, sd_scale=1.0):
    """1段で縮む物の縮む割合（焼く縮み（縦）の作りを使う）"""
    _, fx, _ = shrink(P, f_mean=s_mean, sd_scale=sd_scale)
    return fx


def summ(fin, target=TARGET):
    fin = np.asarray(fin)
    return {"mean": float(fin.mean()), "sd": float(fin.std()), "q10": float(q_inv(fin, 0.1)), "q90": float(q_inv(fin, 0.9)),
            "pass": pass_rate(fin, target), "below": float(np.mean(fin < target - target * TOL - 1e-12)),
            "above": float(np.mean(fin > target + target * TOL + 1e-12))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()

    # ---- 主な比べ：縮む割合10%（1段）、×1.1 と ÷0.9 ----
    s = 0.10
    m_mul, m_div = mold_mul(TARGET, s), mold_div(TARGET, s)
    S = one_stage(P)
    f_mul, f_div = m_mul * (1 - S), m_div * (1 - S)
    out["main"] = {
        "shrink_mean": s, "mold_mul": m_mul, "mold_div": m_div, "mold_gap": m_div - m_mul,
        "formula_fin_mul": m_mul * (1 - s), "formula_fin_div": m_div * (1 - s),
        "formula_fin_gap": m_div * (1 - s) - m_mul * (1 - s), "formula_gap_100s2": TARGET * s * s,
        "field_S_mean": float(S.mean()), "field_S_sd": float(S.std()),
        "field_mul": summ(f_mul), "field_div": summ(f_div),
        "pass_gap_pt": 100 * (pass_rate(f_div) - pass_rate(f_mul)),
    }

    # ---- 確かめ1：縮む割合を変える（1段） ----
    rob = []
    for sm in (0.05, 0.10, 0.154, 0.20):
        Sx = one_stage(P, sm)
        a, b = mold_mul(TARGET, sm), mold_div(TARGET, sm)
        fa, fb = a * (1 - Sx), b * (1 - Sx)
        rob.append({"variant": f"1段・縮む割合{100 * sm:g}%", "shrink": sm, "mold_mul": a, "mold_div": b, "mold_gap": b - a,
                    "fin_mul_formula": a * (1 - sm), "fin_div_formula": b * (1 - sm),
                    "fin_gap_formula": (b - a) * (1 - sm), "gap_100s2": TARGET * sm * sm,
                    "fin_mul_mean": float(fa.mean()), "fin_div_mean": float(fb.mean()),
                    "pass_mul": pass_rate(fa), "pass_div": pass_rate(fb)})
    # ---- 確かめ2：乾かす段も入れた2段の物（共通の場のまま、合わせた縮み15.4%） ----
    d, fx, _ = shrink(P)
    st = 1 - (1 - D_MEAN) * (1 - F_MEAN)
    a, b = mold_mul(TARGET, st), mold_div(TARGET, st)
    fa, fb = finish(a, d, fx), finish(b, d, fx)
    rob.append({"variant": "2段（乾かす6%・焼く10%、合わせた縮み15.4%）", "shrink": st, "mold_mul": a, "mold_div": b, "mold_gap": b - a,
                "fin_mul_formula": a * (1 - st), "fin_div_formula": b * (1 - st), "fin_gap_formula": (b - a) * (1 - st),
                "gap_100s2": TARGET * st * st, "fin_mul_mean": float(fa.mean()), "fin_div_mean": float(fb.mean()),
                "pass_mul": pass_rate(fa), "pass_div": pass_rate(fb)})
    # ---- 確かめ3：ばらつき0（1段・10%） ----
    S0 = one_stage(P, 0.10, sd_scale=0.0)
    fa, fb = m_mul * (1 - S0), m_div * (1 - S0)
    rob.append({"variant": "1段・縮む割合10%・ばらつき0", "shrink": 0.10, "mold_mul": m_mul, "mold_div": m_div, "mold_gap": m_div - m_mul,
                "fin_mul_formula": m_mul * 0.9, "fin_div_formula": m_div * 0.9, "fin_gap_formula": (m_div - m_mul) * 0.9,
                "gap_100s2": TARGET * 0.01, "fin_mul_mean": float(fa.mean()), "fin_div_mean": float(fb.mean()),
                "pass_mul": pass_rate(fa), "pass_div": pass_rate(fb)})
    out["robust"] = rob

    # ---- 確かめ4：場を作り直す（seed 2589×100＋k） ----
    refield = []
    for k in range(1, 6):
        Q = make_field(seed=NO * 100 + k)
        Sq = one_stage(Q)
        refield.append({"seed": NO * 100 + k, "pass_mul": pass_rate(m_mul * (1 - Sq)), "pass_div": pass_rate(m_div * (1 - Sq)),
                        "fin_mul_mean": float((m_mul * (1 - Sq)).mean()), "fin_div_mean": float((m_div * (1 - Sq)).mean())})
    out["refield"] = refield
    out["refield_range"] = {"pass_mul_min": min(r["pass_mul"] for r in refield), "pass_mul_max": max(r["pass_mul"] for r in refield),
                            "pass_div_min": min(r["pass_div"] for r in refield), "pass_div_max": max(r["pass_div"] for r in refield)}

    # ---- 縮む割合ごとの式の値と入る割合（図3・data） ----
    curve = []
    for sm in np.round(np.arange(0.02, 0.2501, 0.01), 2):
        Sx = one_stage(P, float(sm))
        a, b = mold_mul(TARGET, sm), mold_div(TARGET, sm)
        curve.append({"shrink": float(sm), "fin_mul_formula": a * (1 - sm), "fin_div_formula": b * (1 - sm),
                      "pass_mul": pass_rate(a * (1 - Sx)), "pass_div": pass_rate(b * (1 - Sx))})

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "refield.csv", refield)
    wcsv(DATA / "curve_by_shrink.csv", curve)
    edges = np.round(np.arange(96.0, 104.0001, 0.2), 1)
    h_mul, _ = np.histogram(f_mul, edges); h_div, _ = np.histogram(f_div, edges)
    wcsv(DATA / "hist_finish.csv", [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "n_mul": int(h_mul[i]), "n_div": int(h_div[i])}
                                    for i in range(len(h_mul))])

    # ---- 図1：型と仕上がり（式どおり） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["×1.1（足して戻す）", "÷0.9（割って戻す）"]
    for ax, v, yl, tt, lo in [(axes[0], [m_mul, m_div], "型の寸法（mm）", "型は1.1111mm しか違わない", 105),
                              (axes[1], [m_mul * 0.9, m_div * 0.9], "仕上がり（mm、縮む割合ちょうど10%）", "仕上がりは1mm 違う", 97)]:
        ax.bar([0, 1], v, color=[ORANGE, BLUE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv + 0.15, f"{vv:.4f}mm", ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9.5)
        ax.set_ylim(lo, max(v) + 1.2); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
    axes[1].axhspan(99, 101, color=LIGHT, alpha=0.5, zorder=0)
    axes[1].text(1.42, 100.0, "許容差\n±1%", fontsize=8.5, color=INK, va="center")
    fig.suptitle("狙い100mm・1段で縮む割合10%（式どおりの値。縦軸は0から始めていない）", y=1.02, fontsize=12)
    save(fig, f"a{NO}_mold_and_finish.png", SRC + "。1段で縮む物")

    # ---- 図2：場の仕上がりの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(f_mul, bins=edges, color=ORANGE, alpha=0.8, label=f"×1.1 の型（入る {100 * pass_rate(f_mul):.2f}%）")
    ax.hist(f_div, bins=edges, color=BLUE, alpha=0.6, label=f"÷0.9 の型（入る {100 * pass_rate(f_div):.2f}%）")
    for x in (99, 101):
        ax.axvline(x, color=INK, lw=1, ls="--")
    ax.text(101.08, ax.get_ylim()[1] * 0.9, "許容差 99〜101mm", fontsize=8.5)
    ax.set_xlabel("仕上がり（mm）"); ax.set_ylabel("物の数（10,000個のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("×1.1 の型は、仕上がりの山の真ん中が許容差の下の境に来る")
    save(fig, f"a{NO}_finish_hist.png", SRC + "。1段で縮む物（縮む割合は平均10%、厚さで変わるばらつき）")

    # ---- 図3：縮む割合ごとの入る割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [100 * c["shrink"] for c in curve]
    ax.plot(xs, [100 * c["pass_div"] for c in curve], "o-", color=BLUE, ms=4, label="÷(1−縮む割合) の型")
    ax.plot(xs, [100 * c["pass_mul"] for c in curve], "o-", color=ORANGE, ms=4, label="×(1＋縮む割合) の型")
    ax.set_xlabel("縮む割合の平均（%、1段）"); ax.set_ylabel("許容差±1%に入る割合（%）")
    ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=9)
    ax.set_title("縮む割合が大きいほど、足して戻した型は入らなくなる")
    save(fig, f"a{NO}_pass_by_shrink.png", SRC + "。縮む割合の平均だけを変え、ばらつきの作りはそのまま")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
