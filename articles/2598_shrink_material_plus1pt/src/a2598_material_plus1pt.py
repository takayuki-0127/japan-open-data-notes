"""2598 型を作ったあとで縮む割合が1ポイント大きい材料に替えると、許容差に入る割合は何%から何%に下がり、型を何mm直せば戻るのか？（縮みの見込み）

企画150の共通の場（場の種2589）の10,000個を使う。型は共通の場のまま（118.2033mm、材料A に合わせたもの）。
材料B は焼く縮みの平均が1ポイント大きい（10% → 11%、`shrink(P, f_mean=0.11)`、振れ・ばらつきの式は同じ）。
直した型＝100÷(0.94×0.89)＝119.5314mm。
確かめ：乾かす縮みが1ポイント大きい場合、焼く縮みが0.5・2ポイント大きい場合、直した型を1mm 単位で丸める場合。
この場面は場面の乱数を使わない（場面の種2598は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, finish, pass_rate, field_check, FIELD_EXPECTED, MOLD, D_MEAN, F_MEAN, TARGET,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2598）。企画150の共通の場（乱数 seed 2589）"


def stats(fin):
    return {"pass_pct": 100 * pass_rate(fin), "fin_mean_mm": float(fin.mean()), "fin_sd_mm": float(fin.std()),
            "short_pct": float(100 * np.mean(fin < TARGET * 0.99 - 1e-12)), "long_pct": float(100 * np.mean(fin > TARGET * 1.01 + 1e-12))}


def case(P, name, d_add=0.0, f_add=0.0, round_mold=False):
    dA, fA, _ = shrink(P)
    dB, fB, _ = shrink(P, d_mean=D_MEAN + d_add, f_mean=F_MEAN + f_add)
    m_new = TARGET / ((1 - D_MEAN - d_add) * (1 - F_MEAN - f_add))
    m_use = float(np.floor(m_new + 0.5)) if round_mold else m_new
    a, b, c = stats(finish(MOLD, dA, fA)), stats(finish(MOLD, dB, fB)), stats(finish(m_use, dB, fB))
    return {"variant": name, "d_add_pt": 100 * d_add, "f_add_pt": 100 * f_add, "mold_old_mm": MOLD, "mold_new_mm": m_use,
            "fix_mm": m_use - MOLD, "formula_fin_mean_after_mm": MOLD * (1 - D_MEAN - d_add) * (1 - F_MEAN - f_add),
            "pass_before_pct": a["pass_pct"], "pass_after_pct": b["pass_pct"], "pass_fixed_pct": c["pass_pct"],
            "fin_mean_before_mm": a["fin_mean_mm"], "fin_mean_after_mm": b["fin_mean_mm"], "fin_mean_fixed_mm": c["fin_mean_mm"],
            "fin_sd_before_mm": a["fin_sd_mm"], "fin_sd_after_mm": b["fin_sd_mm"], "fin_sd_fixed_mm": c["fin_sd_mm"],
            "short_after_pct": b["short_pct"], "long_after_pct": b["long_pct"],
            "short_fixed_pct": c["short_pct"], "long_fixed_pct": c["long_pct"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()

    main_c = case(P, "焼く縮み＋1ポイント（主な比べ）", f_add=0.01)
    out["main"] = main_c
    # 型を直したあと、狙いと同じ平均にそろえた型（平均の差を除いた場合）との比べ：ばらつきの広がりだけの効き
    dB, fB, _ = shrink(P, f_mean=0.11)
    unit = (1 - dB) * (1 - fB)
    m_center = TARGET / unit.mean()
    out["main_extra"] = {"mold_center_mm": float(m_center), "pass_center_pct": 100 * pass_rate(finish(m_center, dB, fB)),
                         "fin_sd_center_mm": float(finish(m_center, dB, fB).std()),
                         "pass_drop_after_fix_pt": main_c["pass_before_pct"] - main_c["pass_fixed_pct"]}
    # 確かめ：直した型で広がった分を戻すと入る割合はどうなるか（広がりの比は式でも出す）
    fF = finish(TARGET / (0.94 * 0.89), dB, fB)
    dA0, fA0, _ = shrink(P)
    sd_before = float(finish(MOLD, dA0, fA0).std())
    sd_ratio_formula = float(np.sqrt((1 / 0.94 ** 2 + 1 / 0.89 ** 2) / (1 / 0.94 ** 2 + 1 / 0.90 ** 2)))
    fF_shrunk = fF.mean() + (fF - fF.mean()) * (sd_before / fF.std())
    out["main_extra"].update({"sd_ratio_fixed_over_before": float(fF.std() / sd_before),
                              "sd_ratio_formula": sd_ratio_formula,
                              "pass_fixed_sd_matched_pct": 100 * pass_rate(fF_shrunk)})
    print("main", round(time.time() - t0, 2))

    rob = [main_c]
    for name, da, fa, rm in [("焼く縮み＋0.5ポイント", 0.0, 0.005, False), ("焼く縮み＋2ポイント", 0.0, 0.02, False),
                             ("乾かす縮み＋1ポイント", 0.01, 0.0, False), ("焼く縮み＋1ポイント・直した型を1mm 単位に丸める", 0.0, 0.01, True)]:
        rob.append(case(P, name, d_add=da, f_add=fa, round_mold=rm))
    out["robust"] = rob
    out["main_extra"]["pass_drop_switch_pt"] = main_c["pass_before_pct"] - main_c["pass_after_pct"]
    out["main_extra"]["pass_gap_fixed_minus_rounded_pt"] = main_c["pass_fixed_pct"] - rob[-1]["pass_fixed_pct"]
    out["main_extra"]["fin_mean_after_minus_formula_mm"] = main_c["fin_mean_after_mm"] - main_c["formula_fin_mean_after_mm"]

    # ---- 書き出し ----
    with open(RES / "a2598_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    dA, fA, _ = shrink(P)
    finA, finB, finC = finish(MOLD, dA, fA), finish(MOLD, dB, fB), finish(main_c["mold_new_mm"], dB, fB)
    edges = np.round(np.arange(95.0, 104.0001, 0.1), 1)
    hA, _ = np.histogram(finA, edges); hB, _ = np.histogram(finB, edges); hC, _ = np.histogram(finC, edges)
    with open(DATA / "fin_hist.csv", "w", encoding="utf-8") as f:
        f.write("bin_lo_mm,bin_hi_mm,count_A_old_mold,count_B_old_mold,count_B_fixed_mold\n")
        for i in range(len(hA)):
            f.write(f"{edges[i]:.1f},{edges[i + 1]:.1f},{hA[i]},{hB[i]},{hC[i]}\n")
    # 型を少しずつ動かしたときの入る割合（材料B）
    sweep = []
    for m in np.round(np.arange(118.0, 120.5001, 0.05), 2):
        sweep.append({"mold_mm": float(m), "pass_A_pct": 100 * pass_rate(finish(m, dA, fA)), "pass_B_pct": 100 * pass_rate(finish(m, dB, fB))})
    wcsv(DATA / "mold_sweep.csv", sweep)
    for key in ("A", "B"):
        best = max(sweep, key=lambda r: r[f"pass_{key}_pct"])
        out["main_extra"][f"sweep_best_{key}"] = {"mold_mm": best["mold_mm"], "pass_pct": best[f"pass_{key}_pct"]}
    with open(RES / "a2598_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：入る割合 3つ ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    labs = ["材料A・型118.2033mm\n（替える前）", "材料B・型118.2033mm\n（替えたまま）", f"材料B・型{main_c['mold_new_mm']:.4f}mm\n（型を直した）"]
    v = [main_c["pass_before_pct"], main_c["pass_after_pct"], main_c["pass_fixed_pct"]]
    ax.bar(range(3), v, color=[GRAY, ORANGE, BLUE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 1.5, f"{vv:.2f}%", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("許容差 ±1% に入る割合（%）")
    ax.set_title("焼く縮みが1ポイント大きい材料に替えると")
    save(fig, "a2598_pass_three.png", SRC + "。10,000個、狙い100mm")

    # ---- 図2：仕上がりの分かれ方 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    mids = (edges[:-1] + edges[1:]) / 2
    ax.axvspan(99, 101, color=LIGHT, alpha=0.4, lw=0, label="許容差（99〜101mm）")
    ax.step(mids, hA, where="mid", color=GRAY, label="材料A・もとの型")
    ax.step(mids, hB, where="mid", color=ORANGE, label="材料B・もとの型")
    ax.step(mids, hC, where="mid", color=BLUE, ls="--", label="材料B・直した型")
    ax.set_xlim(95, 104); ax.set_ylim(0, None)
    ax.set_xlabel("仕上がり（mm）"); ax.set_ylabel("物の数（0.1mm ごと）")
    ax.set_title("替えたままでは仕上がりが約1.1mm 短くなる")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    save(fig, "a2598_fin_hist.png", SRC + "。10,000個")

    # ---- 図3：型の寸法と入る割合 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ms = [r["mold_mm"] for r in sweep]
    ax.plot(ms, [r["pass_A_pct"] for r in sweep], color=GRAY, label="材料A")
    ax.plot(ms, [r["pass_B_pct"] for r in sweep], color=ORANGE, label="材料B")
    ax.axvline(MOLD, color=GRAY, ls=":", lw=1)
    ax.axvline(main_c["mold_new_mm"], color=BLUE, ls=":", lw=1)
    ax.text(MOLD, 3, f" もとの型\n {MOLD:.4f}mm", fontsize=8.5, color=INK, ha="left")
    ax.text(main_c["mold_new_mm"], 3, f" 直した型\n {main_c['mold_new_mm']:.4f}mm", fontsize=8.5, color=INK, ha="left")
    ax.set_xlim(118, 120.5); ax.set_ylim(0, 100)
    ax.set_xlabel("型の寸法（mm）"); ax.set_ylabel("許容差 ±1% に入る割合（%）")
    ax.set_title("材料ごとに入る割合のいちばん高い型の寸法がずれる")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2598_mold_sweep.png", SRC + "。型を0.05mm おき")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
