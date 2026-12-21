"""2599 端が真ん中より1ポイント多く縮むとき、全体の長さだけで縮む割合を決めると、真ん中をはさむ2つの穴（端から25mmと75mm）の間隔は何mmずれるのか？（縮みの見込み）

企画150の共通の場（場の種2589）の型（118.2033mm、全体の平均の縮みで割って戻したもの）を使う。
主な比べはばらつきなし（平均の縮みだけ）。焼く縮みが長さの向きの位置で変わる：
型の上の位置 u（0〜1、端が0と1）で f(u)＝9.5%＋1%×|2u−1|（真ん中9.5%、端10.5%、全体の平均10%）。
乾かす縮みは6% で一様。穴の型の位置は 25÷0.846・75÷0.846（全体の平均の縮みで戻す）。
仕上がりの位置＝型×0.94×∫0^u(1−f) を数値で積む（区間を20万に分けて真ん中の値を足す）。
確かめ：差2ポイント、縮みの変わり方を2乗の形にする（全体の平均10% にそろえる）、端から10mm の穴、
共通の場のばらつきを入れて間隔が±1%（±0.5mm）に入る割合。
この場面は場面の乱数を使わない（場面の種2599は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, field_check, FIELD_EXPECTED, MOLD, D_MEAN, F_MEAN, S_TOTAL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2599）。企画150の共通の場（乱数 seed 2589）"
N_INT = 200_000


def profile(u, prof="lin", amp=0.01):
    """位置 u（0〜1）の焼く縮み。全体の平均は10%、端は真ん中より amp だけ多い"""
    w = np.abs(2 * np.asarray(u) - 1)
    if prof == "lin":
        return F_MEAN - amp / 2 + amp * w
    if prof == "sq":
        return F_MEAN - amp / 3 + amp * w ** 2
    return np.full_like(np.asarray(u, dtype=float), F_MEAN)


def pos(u0, prof="lin", amp=0.01, mold=MOLD, d=D_MEAN, n=N_INT):
    """型の上の位置 u0（割合）の点の、仕上がりでの端からの位置（mm）"""
    u = (np.arange(n) + 0.5) / n * u0
    return mold * (1 - d) * np.mean(1 - profile(u, prof, amp)) * u0


def G(u0, prof="lin", amp=0.01, n=N_INT):
    """∫0^u0 (f(u)−10%) du（位置で変わる分だけの積み上げ）"""
    u = (np.arange(n) + 0.5) / n * u0
    return float(np.mean(profile(u, prof, amp) - F_MEAN) * u0)


def holes(prof, amp=0.01):
    u25, u75, u10 = 25 / 100, 75 / 100, 10 / 100   # 穴の型の位置÷型＝狙いの位置÷100
    p = {k: pos(u, prof, amp) for k, u in (("len", 1.0), ("h10", u10), ("h25", u25), ("h50", 0.5), ("h75", u75))}
    return {"profile": prof, "amp_pt": 100 * amp, "len_mm": p["len"], "h10_mm": p["h10"], "h25_mm": p["h25"],
            "h50_mm": p["h50"], "h75_mm": p["h75"], "gap_mm": p["h75"] - p["h25"], "gap_shift_mm": p["h75"] - p["h25"] - 50,
            "h10_shift_mm": p["h10"] - 10, "h25_shift_mm": p["h25"] - 25, "h75_shift_mm": p["h75"] - 75}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    hole_molds = {"h25_mold_mm": 25 / (1 - S_TOTAL), "h75_mold_mm": 75 / (1 - S_TOTAL), "h10_mold_mm": 10 / (1 - S_TOTAL)}
    lin = holes("lin")
    out["main"] = {**lin, **hole_molds,
                   "formula_gap_shift_mm": MOLD * (1 - D_MEAN) * (-(G(0.75) - G(0.25))),
                   "formula_note": "間隔のずれ＝型×0.94×(−(G(0.75)−G(0.25)))、G(u)＝∫0^u(f−10%)。1次の形で G(0.25)＝0.000625、G(0.75)＝−0.000625",
                   "G25": G(0.25), "G75": G(0.75)}
    print("main", round(time.time() - t0, 2))

    rob = [dict(variant="1次・差1ポイント（主な比べ）", **lin),
           dict(variant="1次・差2ポイント", **holes("lin", 0.02)),
           dict(variant="2乗の形・差1ポイント", **holes("sq")),
           dict(variant="一様（位置で変わらない）", **holes("flat", 0.0))]
    out["robust"] = rob

    # ---- 共通の場のばらつきを入れる（1個ごとの縮みの平均 fx に位置の形を足す）----
    P = make_field()
    d, fx, _ = shrink(P)
    g25, g75 = G(0.25), G(0.75)
    gap_prof = MOLD * (1 - d) * (0.5 * (1 - fx) - (g75 - g25))
    gap_flat = MOLD * (1 - d) * (0.5 * (1 - fx))
    length = MOLD * (1 - d) * (1 - fx)
    def inr(x, tgt, tol):
        return float(100 * np.mean(np.abs(x - tgt) <= tol + 1e-12))
    out["field"] = {"gap_mean_prof_mm": float(gap_prof.mean()), "gap_mean_flat_mm": float(gap_flat.mean()),
                    "gap_sd_mm": float(gap_prof.std()),
                    "pass_gap_prof_pct": inr(gap_prof, 50, 0.5), "pass_gap_flat_pct": inr(gap_flat, 50, 0.5),
                    "pass_len_pct": inr(length, 100, 1.0),
                    "pass_len_and_gap_prof_pct": float(100 * np.mean((np.abs(length - 100) <= 1 + 1e-12) & (np.abs(gap_prof - 50) <= 0.5 + 1e-12))),
                    "gap_prof_long_pct": float(100 * np.mean(gap_prof > 50.5 + 1e-12)),
                    "gap_prof_short_pct": float(100 * np.mean(gap_prof < 49.5 - 1e-12))}
    print("field", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2599_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    # 狙いの位置 0〜100mm（2mm おき）の仕上がりのずれ
    shift_rows = []
    for x in range(0, 101, 2):
        u0 = x / 100
        r = {"target_pos_mm": x, "f_lin_pct": float(100 * profile(u0, "lin")), "f_sq_pct": float(100 * profile(u0, "sq"))}
        for prof in ("lin", "sq"):
            r[f"shift_{prof}_mm"] = (pos(u0, prof) - x) if x > 0 else 0.0
        shift_rows.append(r)
    wcsv(DATA / "position_shift.csv", shift_rows)
    edges = np.round(np.arange(48.0, 52.0001, 0.05), 2)
    hp, _ = np.histogram(gap_prof, edges); hf, _ = np.histogram(gap_flat, edges)
    with open(DATA / "gap_hist.csv", "w", encoding="utf-8") as f:
        f.write("bin_lo_mm,bin_hi_mm,count_edge_more,count_uniform\n")
        for i in range(len(hp)):
            f.write(f"{edges[i]:.2f},{edges[i + 1]:.2f},{hp[i]},{hf[i]}\n")

    # ---- 図1：位置ごとの焼く縮み ----
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    uu = np.linspace(0, 1, 401)
    ax.plot(100 * uu, 100 * profile(uu, "lin"), color=BLUE, label="1次の形（主な比べ）")
    ax.plot(100 * uu, 100 * profile(uu, "sq"), color=GREEN, ls="--", label="2乗の形（確かめ）")
    ax.axhline(10, color=GRAY, ls=":", lw=1, label="全体の平均10%")
    for x in (25, 75):
        ax.axvline(x, color=ORANGE, lw=0.8, alpha=0.7)
    ax.text(25, 10.62, "穴（25mm）", color=ORANGE, fontsize=9, ha="center")
    ax.text(75, 10.62, "穴（75mm）", color=ORANGE, fontsize=9, ha="center")
    ax.set_xlim(0, 100); ax.set_ylim(9.3, 10.75)
    ax.set_xlabel("狙いの位置（端から、mm）"); ax.set_ylabel("焼く縮み（%）")
    ax.set_title("端が真ん中より1ポイント多く縮む置き方")
    ax.legend(loc="lower center", fontsize=8.5, frameon=False, ncol=3)
    save(fig, "a2599_profile.png", SRC + "。乾かす縮みは6% で一様")

    # ---- 図2：位置ごとの仕上がりのずれ ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = [r["target_pos_mm"] for r in shift_rows]
    ax.plot(xs, [r["shift_lin_mm"] for r in shift_rows], color=BLUE, label="1次の形")
    ax.plot(xs, [r["shift_sq_mm"] for r in shift_rows], color=GREEN, ls="--", label="2乗の形")
    ax.axhline(0, color=GRAY, lw=0.8)
    for key, x in (("h25_shift_mm", 25), ("h75_shift_mm", 75)):
        v = lin[key]
        ax.plot([x], [v], "o", color=ORANGE, zorder=5)
        ax.annotate(f"{x}mm の穴：{v:+.3f}mm", (x, v), xytext=(55, -0.06) if v < 0 else (28, 0.06), textcoords="data",
                    fontsize=9, va="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xlim(0, 100)
    ax.set_xlabel("狙いの位置（端から、mm）"); ax.set_ylabel("仕上がりの位置−狙いの位置（mm）")
    ax.set_title(f"全体の長さは合っても、2つの穴の間隔は{lin['gap_shift_mm']:+.3f}mm")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2599_position_shift.png", SRC + "。ばらつきなし、型118.2033mm")

    # ---- 図3：ばらつきを入れた間隔 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    mids = (edges[:-1] + edges[1:]) / 2
    ax.axvspan(49.5, 50.5, color=LIGHT, alpha=0.4, lw=0, label="±1%（49.5〜50.5mm）")
    ax.step(mids, hf, where="mid", color=GRAY, label=f"縮みが位置で変わらない：{out['field']['pass_gap_flat_pct']:.2f}% が入る")
    ax.step(mids, hp, where="mid", color=BLUE, label=f"端が1ポイント多い：{out['field']['pass_gap_prof_pct']:.2f}% が入る")
    ax.set_xlim(48, 52); ax.set_ylim(0, None)
    ax.set_xlabel("2つの穴の間隔（mm）"); ax.set_ylabel("物の数（0.05mm ごと）")
    ax.set_title("共通の場のばらつきを入れた10,000個の間隔")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    save(fig, "a2599_gap_hist.png", SRC + "。10,000個")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
