"""2367 元に膨らみのある丸太を両端の太さの平均で出すと、体積は何%大きく出るのか？（丸太の体積）

企画131の共通の場（場の種2361、丸太5,000本）に、元の膨らみ（太さに 1＋flare×exp(−x/lam) を掛ける）を入れる。
本当の体積も膨らみ入り（1cm 刻みで足す）。両端の太さ（膨らみ込みで x＝0 と x＝L で測る）の平均の円柱、
真ん中の太さの円柱、細い方の端の太さの円柱の、本当の体積とのずれ（%）を数える。
この場面は場面の乱数を使わない（場面の種2367は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, q_inv, cyl_m3, true_volume, diam,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2367）。企画131の共通の場、乱数 seed 2361"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def gaps(D0, t, r, L, fl, lm, x_butt=0.0):
    """膨らみ入りの本当の体積と、3つの測り方のずれ（%）"""
    v = true_volume(D0, t, r, L, flare=fl, lam=lm)
    d0 = diam(D0, t, r, L, np.full_like(L, x_butt), fl, lm)
    dl = diam(D0, t, r, L, L, fl, lm)
    dm = diam(D0, t, r, L, L / 2.0, fl, lm)
    est = {"two_ends": cyl_m3((d0 + dl) / 2.0, L), "middle": cyl_m3(dm, L), "small_end": cyl_m3(dl, L)}
    g = {k: (e / v - 1) * 100 for k, e in est.items()}
    tot = {k: float((e.sum() / v.sum() - 1) * 100) for k, e in est.items()}
    return v, g, tot, d0, dl, dm


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}
    f = make_field()
    L, D0, t, r, fl, lm = f["L"], f["D0"], f["t"], f["r"], f["flare"], f["lam"]
    v0 = true_volume(D0, t, r, L)
    v, g, tot, d0, dl, dm = gaps(D0, t, r, L, fl, lm)
    ds0 = D0 - t * L
    out["main"] = {
        "true_total_m3_with_flare": float(v.sum()), "true_total_m3_no_flare": float(v0.sum()),
        "flare_adds_total_pct": float((v.sum() / v0.sum() - 1) * 100),
        "flare_adds_per_log_pct": summ((v / v0 - 1) * 100),
        "gap_pct": {k: summ(x) for k, x in g.items()},
        "total_gap_pct": tot,
        "n_two_ends_above_true": int((g["two_ends"] > 0).sum()),
        "butt_flare_pct": summ((d0 / D0 - 1) * 100),
        "small_end_flare_left_pct": summ((dl / ds0 - 1) * 100),
        "example_log1": {"flare": float(fl[0]), "lam_m": float(lm[0]), "d_butt_cm": float(d0[0]), "d_mid_cm": float(dm[0]),
                         "d_small_cm": float(dl[0]), "d_two_ends_mean_cm": float((d0[0] + dl[0]) / 2),
                         "gap_two_ends_pct": float(g["two_ends"][0]), "v_true_m3": float(v[0])},
    }
    # 細い方の端を膨らみなしの値（D0−t×L）で置いた場合（企画の詳しい決まり の見込みの作り）
    e_two = cyl_m3((d0 + ds0) / 2.0, L); e_sm = cyl_m3(ds0, L)
    out["variant_small_end_without_flare"] = {"two_ends": summ((e_two / v - 1) * 100), "small_end": summ((e_sm / v - 1) * 100)}

    # ---- 確かめ ----
    rob = []
    def add(name, gg, tt):
        rob.append({"variant": name, "two_ends_pct": float(gg["two_ends"].mean()), "middle_pct": float(gg["middle"].mean()),
                    "small_end_pct": float(gg["small_end"].mean()), "two_ends_q10": float(q_inv(gg["two_ends"], 0.1)),
                    "two_ends_q90": float(q_inv(gg["two_ends"], 0.9)), "two_ends_total_pct": tt["two_ends"]})
    add("場のまま（flare 0.10〜0.30・lam 0.3〜0.8m）", g, tot)
    for val in [0.10, 0.30]:
        _, gg, tt, *_ = gaps(D0, t, r, L, np.full_like(L, val), lm)
        add(f"flare を全部 {val:.2f}", gg, tt)
    _, gg, tt, *_ = gaps(D0, t, r, L, fl, lm, x_butt=0.3)
    add("元の端の太さを端から0.3m の所で測る", gg, tt)
    for val in [0.3, 0.8]:
        _, gg, tt, *_ = gaps(D0, t, r, L, fl, np.full_like(L, val))
        add(f"lam を全部 {val:.1f}m", gg, tt)
    _, gg, tt, *_ = gaps(D0, t, r, L, np.zeros_like(L), lm)
    add("膨らみなし（flare＝0）", gg, tt)
    out["robust"] = rob

    with open(RES / "a2367_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as fo:
        ks = list(rob[0].keys()); fo.write(",".join(ks) + "\n")
        for x in rob:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "logs_flare.csv", "w", encoding="utf-8") as fo:
        fo.write("log,L_m,D0_cm,flare,lam_m,d_butt_cm,d_mid_cm,d_small_cm,v_true_m3,gap_two_ends_pct,gap_middle_pct,gap_small_end_pct\n")
        for i in range(len(L)):
            fo.write(f"{i + 1},{L[i]:.6f},{D0[i]:.6f},{fl[i]:.6f},{lm[i]:.6f},{d0[i]:.6f},{dm[i]:.6f},{dl[i]:.6f},{v[i]:.6f},"
                     f"{g['two_ends'][i]:.6f},{g['middle'][i]:.6f},{g['small_end'][i]:.6f}\n")

    # ---- 図1：3つの測り方のずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    keys = ["two_ends", "middle", "small_end"]; lab = ["両端の太さの平均", "真ん中の太さ", "細い方の端の太さ"]
    ms = [g[k].mean() for k in keys]
    lo = [q_inv(g[k], 0.1) for k in keys]; hi = [q_inv(g[k], 0.9) for k in keys]
    ax.bar(range(3), ms, color=[ORANGE, LIGHT, BLUE], width=0.55)
    ax.errorbar(range(3), ms, yerr=[np.array(ms) - lo, np.array(hi) - ms], fmt="none", ecolor=INK, capsize=4, lw=1,
                label="1本ごとの10%点〜90%点")
    for i, m in enumerate(ms):
        ax.text(i + 0.3, m, f"{m:+.2f}%", va="center", ha="left", fontsize=9.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab)
    ax.set_ylabel("膨らみ入りの本当の体積とのずれ（%、平均）")
    ax.set_ylim(min(lo) * 1.2, max(hi) * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("元の膨らみを含む両端の平均は、大きく出る")
    save(fig, "a2367_three_methods.png", SRC + "。5,000本、膨らみは元の端で1〜3割")

    # ---- 図2：1本の形（膨らみあり・なし） ----
    i = 0
    xx = np.linspace(0, L[i], 400)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    dw = diam(D0[i], t[i], r[i], L[i], xx, fl[i], lm[i]); dn = diam(D0[i], t[i], r[i], L[i], xx)
    ax.plot(xx, dw / 2, color=ORANGE, lw=2, label="膨らみあり（本当の形）"); ax.plot(xx, -dw / 2, color=ORANGE, lw=2)
    ax.plot(xx, dn / 2, color=GRAY, lw=1.2, ls="--", label="膨らみなし"); ax.plot(xx, -dn / 2, color=GRAY, lw=1.2, ls="--")
    two = (d0[i] + dl[i]) / 2
    ax.hlines([two / 2, -two / 2], 0, L[i], color=BLUE, lw=1.2, label=f"両端の平均の太さ（{two:.2f}cm）の円柱")
    for x0, dd, nm in [(0, d0[i], "元の端"), (L[i] / 2, dm[i], "真ん中"), (L[i], dl[i], "細い方の端")]:
        ax.plot([x0, x0], [-dd / 2, dd / 2], color=INK, lw=0.8)
        ax.text(x0, dd / 2 + 1.0, f"{nm}\n{dd:.2f}cm", ha="center", va="bottom", fontsize=8.5)
    ax.set_xlabel("元の端からの位置（m）"); ax.set_ylabel("軸からの半径（cm）")
    ax.set_ylim(-max(dw) / 2 - 3, max(dw) / 2 + 7)
    ax.legend(frameon=False, fontsize=8.5, loc="center", bbox_to_anchor=(0.76, 0.5))
    ax.set_title(f"1本目の丸太（flare {fl[i]:.3f}、lam {lm[i]:.3f}m）：ずれ {g['two_ends'][i]:+.2f}%")
    save(fig, "a2367_example_log.png", SRC + "。縦と横の縮尺は違う")

    # ---- 図3：膨らみの大きさとずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    sc = ax.scatter(fl, g["two_ends"], c=lm, s=5, cmap="viridis", alpha=0.8)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("lam：膨らみが減る長さ（m）")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("flare：元の端で太さが何割増えるか"); ax.set_ylabel("両端の平均で出したずれ（%）")
    ax.set_ylim(0, None)
    ax.set_title("膨らみが大きく、すぐ減る丸太ほど大きく出る")
    save(fig, "a2367_gap_vs_flare.png", SRC + "。1点が1本（5,000本）")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
