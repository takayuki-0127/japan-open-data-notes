"""2364 断面が楕円の丸太を1方向だけで測ると、体積は何%ずれ、測る向きでどれだけ振れるのか？（丸太の体積）

企画131の共通の場（場の種2361、丸太5,000本）。断面を楕円（短い径÷長い径＝e、面積は円と同じ）にし、
細い方の端を、長い径から phi 度の向きの物差しで1方向だけ測る。幅＝√(長い径²cos²phi＋短い径²sin²phi)。
本当の体積は円と同じ面積なので変わらない。
ずれ＝(幅÷D(L))²−1：同じ細い方の端の見込みで、正しい太さ（断面と同じ面積の円の直径）で出したときとの比。
細い方の端で出るずれ（−10.20%、記事2361）は混ぜない。
比べる式：長い径の向きで 1/e−1、短い径の向きで e−1、向きがでたらめなら平均 (e＋1/e)/2−1。
確かめ：向きを1,000回引き直す（場面の種2364、1回ごとに一様0〜180度を5,000個）。e の帯で分ける。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, caliper_width, cyl_m3, field_check, q_inv, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2364、場の種 2361、引き直しの種 2364）"
SCENE_SEED = 2364
N_REDRAW = 1000


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q05": float(q_inv(x, 0.05)), "q10": float(q_inv(x, 0.1)),
            "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)), "q95": float(q_inv(x, 0.95)),
            "max": float(x.max())}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field()
    L, D0, t, e, phi = f["L"], f["D0"], f["t"], f["e"], f["phi"]
    ds = D0 - t * L
    w = caliper_width(ds, e, phi)
    g = ((w / ds) ** 2 - 1) * 100
    g_long = (1 / e - 1) * 100            # 長い径の向き（phi＝0）
    g_short = (e - 1) * 100               # 短い径の向き（phi＝90）
    g_formula = ((e + 1 / e) / 2 - 1) * 100  # 向きがでたらめなときの平均（式）
    v_c = cyl_m3(ds, L)
    v_w = cyl_m3(w, L)
    tot = float((v_w.sum() / v_c.sum() - 1) * 100)
    out["main"] = {
        "per_log_gap_pct": summ(g),
        "formula_mean_pct": float(g_formula.mean()),
        "long_axis_mean_pct": float(g_long.mean()), "short_axis_mean_pct": float(g_short.mean()),
        "long_axis_max_pct": float(g_long.max()), "short_axis_min_pct": float(g_short.min()),
        "total_gap_pct": tot,
        "n_larger": int((g > 0).sum()), "n_smaller": int((g < 0).sum()),
        "share_abs_over_5pct": float(np.mean(np.abs(g) > 5) * 100),
        "share_abs_over_10pct": float(np.mean(np.abs(g) > 10) * 100),
        "mean_abs_pct": float(np.abs(g).mean()),
        "mean_e": float(e.mean()),
    }
    # 向きを1,000回引き直す
    rng = np.random.default_rng(SCENE_SEED)
    ws2 = (ds ** 2) * L
    tots, means = np.empty(N_REDRAW), np.empty(N_REDRAW)
    for k in range(N_REDRAW):
        p = rng.uniform(0.0, 180.0, len(L))
        gg = (np.cos(np.deg2rad(p)) ** 2 / e + e * np.sin(np.deg2rad(p)) ** 2)
        tots[k] = ((gg * ws2).sum() / ws2.sum() - 1) * 100
        means[k] = ((gg - 1) * 100).mean()
    out["redraw"] = {"n": N_REDRAW, "seed": SCENE_SEED, "total_gap_pct": summ(tots), "per_log_mean_pct": summ(means),
                     "formula_total_pct": float((((e + 1 / e) / 2) * ws2).sum() / ws2.sum() * 100 - 100)}
    # e の帯
    bands = []
    for lo, hi in [(0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.00)]:
        m = (e >= lo) & (e < hi) if hi < 1.0 else (e >= lo) & (e <= hi)
        bands.append({"e_from": lo, "e_to": hi, "n": int(m.sum()), "per_log_mean_pct": float(g[m].mean()),
                      "min_pct": float(g[m].min()), "max_pct": float(g[m].max()),
                      "q10_pct": float(q_inv(g[m], 0.1)), "q90_pct": float(q_inv(g[m], 0.9)),
                      "formula_mean_pct": float(g_formula[m].mean()), "mean_abs_pct": float(np.abs(g[m]).mean())})
    out["by_e"] = bands
    # 向きの帯（0〜15度、…）
    angs = []
    for lo in range(0, 180, 15):
        m = (phi >= lo) & (phi < lo + 15)
        angs.append({"phi_from": lo, "phi_to": lo + 15, "n": int(m.sum()), "per_log_mean_pct": float(g[m].mean())})
    out["by_phi"] = angs

    with open(RES / "a2364_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fh:
            ks = list(rows[0].keys()); fh.write(",".join(ks) + "\n")
            for x in rows:
                fh.write(",".join(f"{x[kk]:.6f}" if isinstance(x[kk], float) else str(x[kk]) for kk in ks) + "\n")
    wcsv(RES / "by_e.csv", bands)
    wcsv(RES / "by_phi.csv", angs)
    with open(DATA / "logs_one_direction.csv", "w", encoding="utf-8") as fh:
        fh.write("log,L_m,d_small_cm,e,phi_deg,width_cm,gap_pct,gap_long_axis_pct,gap_short_axis_pct\n")
        for i in range(len(L)):
            fh.write(f"{i + 1},{L[i]:.5f},{ds[i]:.5f},{e[i]:.5f},{phi[i]:.4f},{w[i]:.5f},{g[i]:.5f},"
                     f"{g_long[i]:.5f},{g_short[i]:.5f}\n")
    with open(DATA / "redraw_total.csv", "w", encoding="utf-8") as fh:
        fh.write("redraw,total_gap_pct,per_log_mean_pct\n")
        for k in range(N_REDRAW):
            fh.write(f"{k + 1},{tots[k]:.6f},{means[k]:.6f}\n")

    # ---- 図1：向きとずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.scatter(phi, g, s=3, color=GRAY, alpha=0.35, linewidths=0, label="5,000本（e は0.80〜1.00）")
    pp = np.linspace(0, 180, 361)
    for ee, col in [(0.80, ORANGE), (0.90, BLUE), (1.00, INK)]:
        yy = (np.cos(np.deg2rad(pp)) ** 2 / ee + ee * np.sin(np.deg2rad(pp)) ** 2 - 1) * 100
        ax.plot(pp, yy, color=col, lw=2, label=f"e＝{ee:.2f} の式")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xlabel("物差しの向き（長い径からの角度、度）")
    ax.set_ylabel("ずれ（%、正しい太さの円で出した見込みとの比）")
    ax.legend(loc="upper center", frameon=False, fontsize=8.5, ncol=2)
    ax.set_ylim(-24, 34)
    ax.set_title("長い径の向きで測ると大きく、短い径の向きで小さく出る")
    save(fig, "a2364_gap_by_angle.png", SRC)

    # ---- 図2：1本ごとのずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(g, bins=np.arange(-20, 25.5, 1.0), color=BLUE, edgecolor="white")
    ax.axvline(g.mean(), color=ORANGE, lw=2)
    ax.text(g.mean() + 0.5, ax.get_ylim()[1] * 0.92, f"平均 {g.mean():+.2f}%", color=ORANGE, fontsize=9.5)
    q10, q90 = q_inv(g, 0.1), q_inv(g, 0.9)
    for qq in (q10, q90):
        ax.axvline(qq, color=INK, lw=1, ls="--")
    ax.text(q10 - 0.5, ax.get_ylim()[1] * 0.78, f"10%点 {q10:+.2f}%", ha="right", fontsize=9)
    ax.text(q90 + 0.5, ax.get_ylim()[1] * 0.78, f"90%点 {q90:+.2f}%", ha="left", fontsize=9)
    ax.set_xlabel("1方向で測った体積のずれ（%、1本ごと）")
    ax.set_ylabel("丸太の本数")
    ax.set_title("平均はわずかに大きい向き、1本ごとには上下に大きく振れる")
    save(fig, "a2364_gap_hist.png", SRC)

    # ---- 図3：e の帯ごとの振れ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, b in enumerate(bands):
        ax.plot([i, i], [b["min_pct"], b["max_pct"]], color=LIGHT, lw=8, solid_capstyle="butt")
        ax.plot([i, i], [b["q10_pct"], b["q90_pct"]], color=BLUE, lw=8, solid_capstyle="butt")
        ax.plot(i, b["per_log_mean_pct"], marker="o", color=ORANGE, ms=7)
        ax.text(i + 0.12, b["max_pct"], f"{b['max_pct']:+.2f}%", fontsize=8.5, va="center")
        ax.text(i + 0.12, b["min_pct"], f"{b['min_pct']:+.2f}%", fontsize=8.5, va="center")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels([f"{b['e_from']:.2f}〜{b['e_to']:.2f}" for b in bands])
    ax.set_xlim(-0.5, len(bands) - 0.2)
    ax.set_xlabel("短い径÷長い径 e の帯")
    ax.set_ylabel("ずれ（%）")
    ax.set_title("つぶれた断面ほど振れが広い（薄い帯：最小〜最大、濃い帯：10%点〜90%点、点：平均）",
                 fontsize=10.5)
    save(fig, "a2364_by_e.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
