"""2562 10cmの試験から長さの式で10mの強さを戻すとき、弱い所の密度を0.5でなく0.3と見誤ると、見込みは何%外れるのか？（糸の強さ）

企画147の共通の場（場の種2553）。試験の長さ10cm（100万片）。
長さの式：10mで切れない割合 S(f)＝Sb(f)^100×exp(−10×密度×G(f))。
  Sb(f)＝10cmの片のうち弱い所で切れなかった片の、f で切れない割合（場から数える）
  G(f)＝弱い所で切れた片の強さが f 以下の割合
見込みの平均＝S(f) を f＝0〜130 で0.01刻みに足して×0.01。本当＝10mの10,000本の平均。
確かめ：密度0.7、密度0.1〜1.0 の並び、10cmの片を30本だけにする（default_rng(2562)、2,000回、復元抽出）、
弱い所の割合を0.3/m にした場（make_field(p=0.003)）の10mの平均と比べる。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, piece_weak, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2562）。企画147の共通の場（乱数 seed 2553）の決まり"
FGRID = np.arange(0, 130, 0.01)
DENS = (0.5, 0.3, 0.7)
SEED = 2562
REPS, NSMALL = 2000, 30


def parts(x, wk):
    """Sb(f) と G(f) を FGRID で数える"""
    base_s = np.sort(x[~wk]); weak_s = np.sort(x[wk])
    Sb = 1 - np.searchsorted(base_s, FGRID, side="right") / base_s.size
    G = np.searchsorted(weak_s, FGRID, side="right") / weak_s.size if weak_s.size else None
    return Sb, G


def surv(Sb, G, rho):
    return Sb ** 100 * np.exp(-10 * rho * G)


def est_mean(Sb, G, rho):
    return float(surv(Sb, G, rho).sum() * 0.01)


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = F["S"]
    x = pieces(S, 10).ravel(); wk = piece_weak(F, 10).ravel()
    P10m = pieces(S, 1000)[:, 0]
    true10m = float(P10m.mean())
    del F, S
    Sb, G = parts(x, wk)
    main_rows = []
    for rho in DENS:
        e = est_mean(Sb, G, rho)
        main_rows.append({"density": rho, "est_mean_10m": e, "true_mean_10m": true10m, "off_pct": (e / true10m - 1) * 100})
    # 10cm の弱い所で切れた片の割合から出した密度（2561 の数え方）
    rho_count = float(wk.mean() / 0.1)
    e = est_mean(Sb, G, rho_count)
    out["main"] = {"by_density": main_rows,
                   "density_from_10cm_count": {"density": rho_count, "est_mean_10m": e, "off_pct": (e / true10m - 1) * 100},
                   "n_pieces_10cm": int(x.size), "n_broke_at_weak": int(wk.sum()),
                   "mean_10cm": float(x.mean()), "true_mean_10m": true10m,
                   "off_03_vs_05_pct": (main_rows[1]["est_mean_10m"] / main_rows[0]["est_mean_10m"] - 1) * 100}
    # 密度を並べる
    curve = [{"density": round(r, 2), "est_mean_10m": est_mean(Sb, G, r)} for r in np.arange(0.1, 1.001, 0.05)]
    for c in curve:
        c["off_pct"] = (c["est_mean_10m"] / true10m - 1) * 100
    out["curve"] = curve
    # 切れない割合の線（図2用、1刻みで間引く）、シミュレーションの10m
    P10m_sorted = np.sort(P10m)
    fpick = np.arange(0, 13000, 50)
    sim_surv = 1 - np.searchsorted(P10m_sorted, FGRID[fpick], side="right") / P10m.size
    with open(DATA / "survival_10m.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["force", "sim_10m"] + [f"formula_density_{r}" for r in DENS])
        curves = {r: surv(Sb, G, r)[fpick] for r in DENS}
        for i, fi in enumerate(fpick):
            w.writerow([round(float(FGRID[fi]), 2), float(sim_surv[i])] + [float(curves[r][i]) for r in DENS])
    # 確かめ：10cm の片を30本だけ（2,000回）
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, x.size, (REPS, NSMALL))
    small = []
    for i in range(REPS):
        xi, wi = x[idx[i]], wk[idx[i]]
        sb, g = parts(xi, wi)
        if g is None:
            small.append((int(wi.sum()), np.nan, np.nan))
            continue
        small.append((int(wi.sum()), est_mean(sb, g, 0.5), est_mean(sb, g, 0.3)))
    sm = np.array(small, dtype=float)
    ok = ~np.isnan(sm[:, 1])
    o5 = (sm[ok, 1] / true10m - 1) * 100; o3 = (sm[ok, 2] / true10m - 1) * 100
    out["small30"] = {
        "reps": REPS, "n": NSMALL, "seed": SEED, "no_weak_break_share": float((~ok).mean()),
        "usable_reps": int(ok.sum()), "unusable_reps": int((~ok).sum()),
        "off_pct_density05": {"q10": float(q_inv(o5, 0.1)), "q50": float(q_inv(o5, 0.5)), "q90": float(q_inv(o5, 0.9)), "mean": float(o5.mean())},
        "off_pct_density03": {"q10": float(q_inv(o3, 0.1)), "q50": float(q_inv(o3, 0.5)), "q90": float(q_inv(o3, 0.9)), "mean": float(o3.mean())},
        "est05_mean": float(sm[ok, 1].mean()), "est03_mean": float(sm[ok, 2].mean()),
    }
    with open(DATA / "small30_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["run", "broke_at_weak", "est_mean_10m_density05", "est_mean_10m_density03"])
        for i, (a, b, c) in enumerate(sm):
            w.writerow([i + 1, int(a), "" if np.isnan(b) else b, "" if np.isnan(c) else c])
    # 確かめ：弱い所の割合を0.3/m にした場
    H = make_field(p=0.003)
    h10m = float(pieces(H["S"], 1000)[:, 0].mean())
    hx = pieces(H["S"], 10).ravel(); hw = piece_weak(H, 10).ravel()
    del H
    hSb, hG = parts(hx, hw)
    out["field_p003"] = {"true_mean_10m": h10m, "est_from_main_field_density03": main_rows[1]["est_mean_10m"],
                         "diff_pct": (main_rows[1]["est_mean_10m"] / h10m - 1) * 100,
                         "est_from_own_10cm_density03": est_mean(hSb, hG, 0.3),
                         "own_diff_pct": (est_mean(hSb, hG, 0.3) / h10m - 1) * 100,
                         "mean_10cm": float(hx.mean())}

    with open(RES / "by_density.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["density", "est_mean_10m", "true_mean_10m", "off_pct"])
        for c in curve:
            w.writerow([c["density"], c["est_mean_10m"], true10m, c["off_pct"]])

    # 図1：見込む密度と10mの平均の見込み
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot([c["density"] for c in curve], [c["est_mean_10m"] for c in curve], color=BLUE, lw=2, label="長さの式で戻した10mの平均")
    ax.axhline(true10m, color=ORANGE, ls="--", lw=1.2, label=f"本当の10mの平均 {true10m:.3f}")
    for r in main_rows:
        ax.plot(r["density"], r["est_mean_10m"], "o", color=INK if r["density"] == 0.3 else BLUE, ms=7)
        ax.annotate(f"密度{r['density']}：{r['est_mean_10m']:.3f}（{r['off_pct']:+.2f}%）", (r["density"], r["est_mean_10m"]),
                    textcoords="offset points", xytext=(4, -18) if r["density"] > 0.5 else (8, 6), ha="right" if r["density"] > 0.5 else "left", fontsize=9)
    ax.set_ylim(20, 65); ax.set_xlim(0.05, 1.05)
    ax.set_xlabel("式に入れた弱い所の密度（1mあたり）"); ax.set_ylabel("10mの切れる力の平均（見込み）")
    ax.set_title("密度を少なく見込むほど、10mの強さを高く戻す")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a2562_est_by_density.png", SRC + "。10cmの片100万片から戻した値。縦軸は20から")

    # 図2：切れない割合の線
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ff = FGRID[fpick]
    ax.plot(ff, sim_surv, color=INK, lw=2.4, label="10mの糸（シミュレーション）")
    for r, c, ls in ((0.5, BLUE, "--"), (0.3, ORANGE, "-"), (0.7, GREEN, ":")):
        ax.plot(ff, curves[r], color=c, lw=1.5, ls=ls, label=f"長さの式・密度{r}")
    ax.set_xlim(10, 80); ax.set_ylim(0, 1.02)
    ax.set_xlabel("かけた力"); ax.set_ylabel("10mの糸が切れない割合")
    ax.set_title("密度0.5 の線は10mの糸にほぼ重なり、0.3 は右へずれる")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2562_survival_curves.png", SRC + "。横軸は10〜80 の範囲だけを示した")

    # 図3：30本だけのとき
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = np.linspace(min(o5.min(), o3.min()), max(o5.max(), o3.max()), 50)
    ax.hist(o5, bins=bins, color=BLUE, alpha=0.6, label="密度0.5 で戻す")
    ax.hist(o3, bins=bins, color=ORANGE, alpha=0.6, label="密度0.3 で戻す")
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("本当の10mの平均からの外れ（%）"); ax.set_ylabel("回数")
    ax.set_title(f"10cmの片を30本だけ選んで戻すと（{int(ok.sum()):,}回）")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2562_small30_hist.png", SRC + f"。2,000回のうち、弱い所で切れた片が1本もなく戻せなかった{int((~ok).sum())}回を除く")

    with open(RES / "a2562_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("main", "small30", "field_p003")}, ensure_ascii=False, indent=1))
    print("field all_equal", out["field_check"]["all_equal"], f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
