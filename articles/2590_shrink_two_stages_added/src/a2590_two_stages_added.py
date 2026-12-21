"""2590 乾かして6%・焼いて10%縮むとき、合わせた縮みを16%と足して型を作ると、仕上がりは何mmずれるのか？（縮みの見込み）

企画150の共通の場（場の種2589）の物10,000個をそのまま使う（乾かす縮み d、焼く縮み（縦）fx）。
型を「掛けた縮み」（1−0.94×0.90＝15.4%）で割って戻す 118.2033mm と、「足した縮み」16% で割って戻す 119.0476mm で決め、
仕上がりのずれと許容差±1%に入る割合を比べる。
この場面は場面の乱数を使わない（場面の種2590は使わない。場の作り直しの確かめは make_field(seed=2590×100＋k)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, finish, mold_div, mold_mul, pass_rate, field_check, q_inv,
                    FIELD_EXPECTED, TARGET, TOL, D_MEAN, F_MEAN, MOLD, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2590
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画150の共通の場（架空の焼き物10,000個、乱数 seed 2589）"


def summ(fin, target=TARGET):
    fin = np.asarray(fin)
    return {"mean": float(fin.mean()), "sd": float(fin.std()), "q10": float(q_inv(fin, 0.1)), "q90": float(q_inv(fin, 0.9)),
            "pass": pass_rate(fin, target), "below": float(np.mean(fin < target - target * TOL - 1e-12)),
            "above": float(np.mean(fin > target + target * TOL + 1e-12))}


def compare(P, dm, fm, sd_scale=1.0):
    """乾かす dm・焼く fm のとき、掛けた縮み・足した縮み・足して×(1＋)の3つの型を比べる"""
    s_prod = 1 - (1 - dm) * (1 - fm)
    s_add = dm + fm
    m_prod, m_add, m_mul = mold_div(TARGET, s_prod), mold_div(TARGET, s_add), mold_mul(TARGET, s_add)
    d, fx, _ = shrink(P, d_mean=dm, f_mean=fm, sd_scale=sd_scale)
    fp, fa, fm_ = finish(m_prod, d, fx), finish(m_add, d, fx), finish(m_mul, d, fx)
    return {"d_mean": dm, "f_mean": fm, "sd_scale": sd_scale, "s_prod": s_prod, "s_add": s_add, "s_gap": s_add - s_prod,
            "mold_prod": m_prod, "mold_add": m_add, "mold_mul_add": m_mul,
            "formula_fin_prod": m_prod * (1 - dm) * (1 - fm), "formula_fin_add": m_add * (1 - dm) * (1 - fm),
            "formula_shift_add": m_add * (1 - dm) * (1 - fm) - TARGET, "formula_fin_mul_add": m_mul * (1 - dm) * (1 - fm),
            "fin_prod_mean": float(fp.mean()), "fin_add_mean": float(fa.mean()), "fin_mul_add_mean": float(fm_.mean()),
            "pass_prod": pass_rate(fp), "pass_add": pass_rate(fa), "pass_mul_add": pass_rate(fm_),
            "pass_drop_pt": 100 * (pass_rate(fp) - pass_rate(fa))}, fp, fa, fm_


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()

    # ---- 主な比べ：乾かす6%・焼く10% ----
    m, fp, fa, fmu = compare(P, D_MEAN, F_MEAN)
    m["field_prod"], m["field_add"], m["field_mul_add"] = summ(fp), summ(fa), summ(fmu)
    m["mold_gap_add_minus_prod"] = m["mold_add"] - m["mold_prod"]
    m["mold_prod_equals_common"] = abs(m["mold_prod"] - MOLD) < 1e-9
    out["main"] = m

    # ---- 確かめ：割合の組・ばらつき ----
    rob = []
    for dm, fm, sc, name in [(0.04, 0.06, 1.0, "乾かす4%・焼く6%"), (D_MEAN, F_MEAN, 1.0, "乾かす6%・焼く10%（主な比べ）"),
                             (0.08, 0.12, 1.0, "乾かす8%・焼く12%"), (D_MEAN, F_MEAN, 0.5, "乾かす6%・焼く10%・ばらつき0.5倍"),
                             (D_MEAN, F_MEAN, 2.0, "乾かす6%・焼く10%・ばらつき2倍"), (D_MEAN, F_MEAN, 0.0, "乾かす6%・焼く10%・ばらつき0")]:
        r = compare(P, dm, fm, sc)[0]
        r = {"variant": name, **r}
        rob.append(r)
    out["robust"] = rob

    # ---- 場を作り直す（seed 2590×100＋k） ----
    refield = []
    for k in range(1, 6):
        r = compare(make_field(seed=NO * 100 + k), D_MEAN, F_MEAN)[0]
        refield.append({"seed": NO * 100 + k, "pass_prod": r["pass_prod"], "pass_add": r["pass_add"], "pass_drop_pt": r["pass_drop_pt"],
                        "fin_add_mean": r["fin_add_mean"]})
    out["refield"] = refield
    out["refield_range"] = {"pass_drop_pt_min": min(r["pass_drop_pt"] for r in refield),
                            "pass_drop_pt_max": max(r["pass_drop_pt"] for r in refield)}

    # ---- 乾かす・焼くの割合を並べた式の値（data） ----
    grid = []
    for dm in (0.02, 0.04, 0.06, 0.08, 0.10):
        for fm in (0.04, 0.06, 0.08, 0.10, 0.12, 0.14):
            s_add, s_prod = dm + fm, 1 - (1 - dm) * (1 - fm)
            grid.append({"d_mean": dm, "f_mean": fm, "product_df": dm * fm,
                         "shift_add_mm": mold_div(TARGET, s_add) * (1 - s_prod) - TARGET})
    out["grid_max_shift"] = max(g["shift_add_mm"] for g in grid)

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
    wcsv(DATA / "shift_grid.csv", grid)
    edges = np.round(np.arange(96.0, 104.0001, 0.2), 1)
    h1, _ = np.histogram(fp, edges); h2, _ = np.histogram(fa, edges); h3, _ = np.histogram(fmu, edges)
    wcsv(DATA / "hist_finish.csv", [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "n_prod": int(h1[i]), "n_add": int(h2[i]),
                                     "n_mul_add": int(h3[i])} for i in range(len(h1))])

    # ---- 図1：仕上がりの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(fp, bins=edges, color=BLUE, alpha=0.75, label=f"掛けた縮み15.4%で割った型 {m['mold_prod']:.4f}mm（入る {100 * m['pass_prod']:.2f}%）")
    ax.hist(fa, bins=edges, color=ORANGE, alpha=0.6, label=f"足した縮み16%で割った型 {m['mold_add']:.4f}mm（入る {100 * m['pass_add']:.2f}%）")
    for x in (99, 101):
        ax.axvline(x, color=INK, lw=1, ls="--")
    ax.set_xlim(96.5, 104); ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.text(101.08, ax.get_ylim()[1] * 0.93, "許容差 99〜101mm", fontsize=8.5, va="top")
    ax.set_xlabel("仕上がり（縦、mm）"); ax.set_ylabel("物の数（10,000個のうち）")
    ax.legend(frameon=True, facecolor="white", edgecolor="white", framealpha=1, fontsize=8.5, loc="upper left")
    ax.set_title("足した縮みで作った型は、仕上がりが0.71mm ほど大きい側へずれる")
    save(fig, f"a{NO}_finish_hist.png", SRC + "。乾かす縮み平均6%・焼く縮み（縦）平均10%")

    # ---- 図2：割合の組ごとのずれ（式）と入る割合 ----
    sel = [rob[0], rob[1], rob[2]]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["乾かす4%\n焼く6%", "乾かす6%\n焼く10%", "乾かす8%\n焼く12%"]
    v = [r["formula_shift_add"] for r in sel]
    axes[0].bar(range(3), v, color=ORANGE, width=0.55)
    for i, vv in enumerate(v):
        axes[0].text(i, vv + 0.02, f"+{vv:.4f}mm", ha="center", fontsize=9)
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels(lab, fontsize=9)
    axes[0].set_ylim(0, max(v) * 1.2); axes[0].set_ylabel("足した型の仕上がりのずれ（mm、式）", fontsize=9.5)
    axes[0].set_title("ずれは2つの割合の積とともに大きくなる", fontsize=11)
    x = np.arange(3); w = 0.36
    axes[1].bar(x - w / 2, [100 * r["pass_prod"] for r in sel], w, color=BLUE, label="掛けた縮みで割った型")
    axes[1].bar(x + w / 2, [100 * r["pass_add"] for r in sel], w, color=ORANGE, label="足した縮みで割った型")
    for i, r in enumerate(sel):
        axes[1].text(i - w / 2, 100 * r["pass_prod"] + 1.5, f"{100 * r['pass_prod']:.2f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, 100 * r["pass_add"] + 1.5, f"{100 * r['pass_add']:.2f}", ha="center", fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(lab, fontsize=9); axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("許容差±1%に入る割合（%、場）", fontsize=9.5); axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[1].set_title("入る割合", fontsize=11)
    save(fig, f"a{NO}_by_pair.png", SRC + "。割合の平均だけを変え、ばらつきの作りはそのまま")

    # ---- 図3：ばらつきの大きさを変える ----
    sel = [rob[5], rob[3], rob[1], rob[4]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(4)
    ax.bar(x - w / 2, [100 * r["pass_prod"] for r in sel], w, color=BLUE, label="掛けた縮みで割った型")
    ax.bar(x + w / 2, [100 * r["pass_add"] for r in sel], w, color=ORANGE, label="足した縮みで割った型")
    for i, r in enumerate(sel):
        ax.text(i - w / 2, 100 * r["pass_prod"] + 1.5, f"{100 * r['pass_prod']:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, 100 * r["pass_add"] + 1.5, f"{100 * r['pass_add']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["ばらつき0", "0.5倍", "1倍（共通の場）", "2倍"], fontsize=9.5)
    ax.set_ylim(0, 112); ax.set_ylabel("許容差±1%に入る割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("同じ0.71mm のずれでも、入る割合の差はばらつきの大きさで変わる")
    save(fig, f"a{NO}_by_spread.png", SRC + "。乾かす6%・焼く10%、縮みの標準偏差を何倍かにした")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
