"""2591 縮む割合が向きで2ポイント違うと、丸い型から作った物は縦と横で何mm違い、許容差±1%に入る割合は何%なのか？（縮みの見込み）

企画150の共通の場（場の種2589）の物10,000個を使い、焼く縮みの向きの差を2ポイントにする（shrink(P, dir_diff=0.02)：縦10%・横12%）。
丸い物の直径の狙いを100mm とし、型（丸の直径）は2つの向きの平均（焼く11%）で割って戻す：100÷(0.94×0.89)。
縦と横の直径の差と、縦・横・両方が許容差±1%に入る割合を数える。
この場面は場面の乱数を使わない（場面の種2591は使わない。場の作り直しの確かめは make_field(seed=2591×100＋k)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, finish, mold_div, pass_rate, field_check, q_inv,
                    FIELD_EXPECTED, TARGET, TOL, D_MEAN, F_MEAN, MOLD, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2591
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画150の共通の場（架空の焼き物10,000個、乱数 seed 2589）"
LIM = TARGET * TOL + 1e-12


def round_case(P, dir_diff, mold=None, sd_scale=1.0, name=""):
    """丸い型（直径 mold）から作った物の縦・横の直径。mold を与えなければ2つの向きの平均の焼く縮みで割って戻す"""
    f_avg = F_MEAN + dir_diff / 2
    if mold is None:
        mold = TARGET / ((1 - D_MEAN) * (1 - f_avg))
    d, fx, fy = shrink(P, dir_diff=dir_diff, sd_scale=sd_scale)
    X, Y = finish(mold, d, fx), finish(mold, d, fy)
    ix, iy = np.abs(X - TARGET) <= LIM, np.abs(Y - TARGET) <= LIM
    r = {"variant": name, "dir_diff": dir_diff, "sd_scale": sd_scale, "mold": float(mold),
         "formula_x": float(mold * (1 - D_MEAN) * (1 - F_MEAN)), "formula_y": float(mold * (1 - D_MEAN) * (1 - F_MEAN - dir_diff)),
         "formula_gap": float(mold * (1 - D_MEAN) * dir_diff),
         "x_mean": float(X.mean()), "y_mean": float(Y.mean()), "gap_mean": float((X - Y).mean()),
         "gap_q10": float(q_inv(X - Y, 0.1)), "gap_q90": float(q_inv(X - Y, 0.9)),
         "pass_x": float(ix.mean()), "pass_y": float(iy.mean()), "pass_both": float((ix & iy).mean()),
         "out_x_above": float(np.mean(X > TARGET + LIM)), "out_y_below": float(np.mean(Y < TARGET - LIM))}
    return r, X, Y


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()

    # ---- 主な比べ：向きの差2ポイント、型は平均（焼く11%）で戻す ----
    main_r, X, Y = round_case(P, 0.02, name="向きの差2ポイント・型は平均11%で戻す（主な比べ）")
    out["main"] = {**main_r, "corr_xy": float(np.corrcoef(X, Y)[0, 1])}

    # ---- 確かめ ----
    rob = [main_r]
    rob.append(round_case(P, 0.02, mold=MOLD, name="向きの差2ポイント・型は縦の割合（10%）で戻す")[0])
    rob.append(round_case(P, 0.01, name="向きの差1ポイント・型は平均10.5%で戻す")[0])
    rob.append(round_case(P, 0.02, sd_scale=0.0, name="向きの差2ポイント・ばらつき0")[0])
    rob.append(round_case(P, 0.01, sd_scale=0.0, name="向きの差1ポイント・ばらつき0")[0])
    rob.append(round_case(P, 0.0, name="向きの差0")[0])
    out["robust"] = rob

    # ---- 向きの差を並べる（型は平均で戻す） ----
    sweep = []
    for dd in np.round(np.arange(0.0, 0.0301, 0.0025), 4):
        r = round_case(P, float(dd))[0]
        sweep.append({"dir_diff": float(dd), "mold": r["mold"], "formula_gap": r["formula_gap"], "gap_mean": r["gap_mean"],
                      "pass_x": r["pass_x"], "pass_y": r["pass_y"], "pass_both": r["pass_both"]})
    out["sweep"] = sweep

    # ---- 場を作り直す（seed 2591×100＋k） ----
    refield = []
    for k in range(1, 6):
        r = round_case(make_field(seed=NO * 100 + k), 0.02)[0]
        refield.append({"seed": NO * 100 + k, "gap_mean": r["gap_mean"], "pass_x": r["pass_x"], "pass_y": r["pass_y"],
                        "pass_both": r["pass_both"]})
    out["refield"] = refield
    out["refield_range"] = {"pass_both_min": min(r["pass_both"] for r in refield), "pass_both_max": max(r["pass_both"] for r in refield)}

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
    wcsv(DATA / "sweep_dir_diff.csv", sweep)
    wcsv(DATA / "items_first2000.csv", [{"item": i + 1, "x_mm": float(X[i]), "y_mm": float(Y[i])} for i in range(2000)])

    # ---- 図1：縦と横の直径（先頭2,000個） ----
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.scatter(X[:2000], Y[:2000], s=4, color=BLUE, alpha=0.45, lw=0, label="物（先頭2,000個）")
    ax.add_patch(plt.Rectangle((99, 99), 2, 2, fill=False, ec=INK, lw=1.2, ls="--"))
    ax.plot([main_r["formula_x"]], [main_r["formula_y"]], "o", color=ORANGE, ms=8,
            label=f"縮みが平均ちょうどの物（縦{main_r['formula_x']:.4f}・横{main_r['formula_y']:.4f}mm）")
    ax.text(99.05, 101.1, "許容差±1%（縦・横とも）", fontsize=8.5)
    ax.set_xlim(97, 104); ax.set_ylim(96, 103); ax.set_aspect("equal")
    ax.set_xlabel("縦の直径（mm）"); ax.set_ylabel("横の直径（mm）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"向きで2ポイント違うと、両方入るのは{100 * main_r['pass_both']:.2f}%", fontsize=12)
    save(fig, f"a{NO}_x_vs_y.png", SRC + "。焼く縮み 縦10%・横12%、型は平均11%で戻した119.5314mm")

    # ---- 図2：型の決め方と入る割合 ----
    sel = [rob[0], rob[1], rob[2]]
    lab = ["向きの差2ポイント\n型は平均11%で戻す", "向きの差2ポイント\n型は縦の10%で戻す", "向きの差1ポイント\n型は平均10.5%で戻す"]
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(3); w = 0.26
    for j, (key, col, nm) in enumerate([("pass_x", BLUE, "縦"), ("pass_y", ORANGE, "横"), ("pass_both", INK, "両方")]):
        v = [100 * r[key] for r in sel]
        ax.bar(x + (j - 1) * w, v, w, color=col, label=nm)
        for xi, vv in zip(x, v):
            ax.text(xi + (j - 1) * w, vv + 1.2, f"{vv:.2f}", ha="center", fontsize=7.8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("許容差±1%に入る割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.set_title("1つの丸い型では、縦と横の両方を許容差に入れにくい")
    save(fig, f"a{NO}_pass_by_mold.png", SRC)

    # ---- 図3：向きの差を並べる ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [100 * s["dir_diff"] for s in sweep]
    ax.plot(xs, [100 * s["pass_both"] for s in sweep], "o-", color=INK, ms=4, label="両方入る")
    ax.plot(xs, [100 * s["pass_x"] for s in sweep], "o-", color=BLUE, ms=3, lw=1, label="縦が入る")
    ax.plot(xs, [100 * s["pass_y"] for s in sweep], "o-", color=ORANGE, ms=3, lw=1, label="横が入る")
    ax.set_xlabel("焼く縮みの向きの差（ポイント）"); ax.set_ylabel("許容差±1%に入る割合（%）")
    ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=9)
    ax.set_title("向きの差が大きいほど、両方入る割合は下がる（型は平均で戻す）")
    save(fig, f"a{NO}_pass_by_dir_diff.png", SRC + "。型は2つの向きの平均の焼く縮みで割って戻した")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
