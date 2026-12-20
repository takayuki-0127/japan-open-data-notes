"""2369 曲がった丸太の長さを両端の直線の距離で測ると、体積は何%小さく出るのか？（丸太の体積）

企画131の共通の場（場の種2361）の丸太5,000本に、曲がり（sweep）を入れる。
太さは軸に沿って測ったもの（共通の場と同じ）とし、長さだけを両端の直線の距離 C にする。
同じ太さの決め方の見込みで、長さを L（軸に沿った本当の長さ）にしたときとの比を数える（ずれ＝C÷L−1）。
この場面は場面の乱数を使わない（場面の種2369は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, diam, true_volume, cyl_m3, chord_length, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2369）。丸太5,000本（企画131の共通の場、乱数 seed 2361）"


def chord_length_two_humps(L, sweep_cm_per_m, k=400, iters=60):
    """確かめ用：軸を y＝h×sin(2πu/C)（山と谷が1つずつ、片寄りの大きさ h は1つの山と同じ）にしたときの両端の直線の距離（m）。
    作りは common.chord_length と同じ（軸の長さは k 区間の台形で足し、二分法 iters 回）"""
    L = np.asarray(L, dtype=float); h = np.asarray(sweep_cm_per_m, dtype=float) / 100.0 * L
    u = (np.arange(k + 1) / k)[None, :]
    wts = np.full(k + 1, 1.0); wts[0] = wts[-1] = 0.5

    def arc(C):
        g = np.sqrt(1.0 + (h[:, None] * 2 * np.pi / C[:, None] * np.cos(2 * np.pi * u)) ** 2)
        return C * (g * wts).sum(axis=1) / k

    lo, hi = np.maximum(L * 0.5, 1e-9), L.copy()
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        big = arc(mid) > L
        hi = np.where(big, mid, hi); lo = np.where(big, lo, mid)
    return (lo + hi) / 2.0


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}

    f = make_field()
    L, D0, t, r, sw = f["L"], f["D0"], f["t"], f["r"], f["sweep"]
    v = true_volume(D0, t, r, L)                 # 本当の体積（曲がっていても軸に沿った太さと長さで決まる。共通の場と同じ）
    ds = D0 - t * L                              # 細い方の端の太さ
    dm = diam(D0, t, r, L, L / 2.0)              # 真ん中の太さ
    C = chord_length(L, sw)
    dev = (C / L - 1) * 100                      # 長さだけを C にしたときのずれ（%）。太さの決め方によらない
    form = -(np.pi * sw / 100.0) ** 2 / 4 * 100  # 比べる式

    se_L, se_C = cyl_m3(ds, L), cyl_m3(ds, C)
    md_L, md_C = cyl_m3(dm, L), cyl_m3(dm, C)
    main_ = {
        "n_logs": int(len(L)),
        "sweep_mean_cm_per_m": float(sw.mean()),
        "chord_dev_pct": summ(dev),
        "chord_dev_formula_pct": summ(form),
        "formula_mean_uniform_0_4_pct": float(-(np.pi / 100) ** 2 / 4 * 16 / 3 * 100),
        "max_abs_dev_minus_formula_pct": float(np.abs(dev - form).max()),
        "total_dev_C_vs_L_pct": float((C.sum() / L.sum() - 1) * 100),
        "total_small_end_C_vs_small_end_L_pct": float((se_C.sum() / se_L.sum() - 1) * 100),
        "total_small_end_L_vs_true_pct": float((se_L.sum() / v.sum() - 1) * 100),
        "total_small_end_C_vs_true_pct": float((se_C.sum() / v.sum() - 1) * 100),
        "total_middle_L_vs_true_pct": float((md_L.sum() / v.sum() - 1) * 100),
        "total_middle_C_vs_true_pct": float((md_C.sum() / v.sum() - 1) * 100),
        "mean_shortening_cm": float(((L - C) * 100).mean()),
        "max_shortening_cm": float(((L - C) * 100).max()),
        "logs_dev_below_minus_0_3pct": int((dev < -0.3).sum()),
    }
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：曲がりを2倍に、山と谷の2つの形に、曲がりの帯で分ける ----
    C2 = chord_length(L, 2 * sw)
    dev2 = (C2 / L - 1) * 100
    Cw = chord_length_two_humps(L, sw)
    devw = (Cw / L - 1) * 100
    rob = [
        {"variant": "主な場（曲がり0〜4cm/m、山1つ）", "sweep_max": 4.0, "shape": "one_hump", "dev_mean_pct": float(dev.mean()),
         "dev_q10_pct": float(q_inv(dev, 0.1)), "dev_min_pct": float(dev.min()),
         "formula_mean_pct": float(form.mean()), "total_small_end_vs_true_pct": main_["total_small_end_C_vs_true_pct"]},
        {"variant": "曲がりを2倍（0〜8cm/m）", "sweep_max": 8.0, "shape": "one_hump", "dev_mean_pct": float(dev2.mean()),
         "dev_q10_pct": float(q_inv(dev2, 0.1)), "dev_min_pct": float(dev2.min()),
         "formula_mean_pct": float((-(np.pi * 2 * sw / 100.0) ** 2 / 4 * 100).mean()),
         "total_small_end_vs_true_pct": float((cyl_m3(ds, C2).sum() / v.sum() - 1) * 100)},
        {"variant": "山と谷が1つずつ（片寄り0〜4cm/m）", "sweep_max": 4.0, "shape": "two_humps", "dev_mean_pct": float(devw.mean()),
         "dev_q10_pct": float(q_inv(devw, 0.1)), "dev_min_pct": float(devw.min()),
         "formula_mean_pct": float((-(2 * np.pi * sw / 100.0) ** 2 / 4 * 100).mean()),
         "total_small_end_vs_true_pct": float((cyl_m3(ds, Cw).sum() / v.sum() - 1) * 100)},
    ]
    out["robust"] = rob
    bands = []
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        m = (sw >= a) & (sw < b)
        bands.append({"sweep_from": a, "sweep_to": b, "n": int(m.sum()), "dev_mean_pct": float(dev[m].mean()),
                      "dev_min_pct": float(dev[m].min()), "formula_mean_pct": float(form[m].mean())})
    out["by_sweep_band"] = bands
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2369_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_sweep_band.csv", bands)
    with open(DATA / "logs_chord.csv", "w", encoding="utf-8") as fo:
        fo.write("log,length_m,sweep_cm_per_m,chord_m,chord_dev_pct,formula_pct\n")
        for i in range(len(L)):
            fo.write(f"{i + 1},{L[i]:.6f},{sw[i]:.6f},{C[i]:.6f},{dev[i]:.6f},{form[i]:.6f}\n")

    # ---- 図1：曲がりの大きさとずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.scatter(sw, dev, s=6, color=BLUE, alpha=0.5, lw=0, label="丸太1本ごと（5,000本）")
    xs = np.linspace(0, 4, 200)
    ax.plot(xs, -(np.pi * xs / 100) ** 2 / 4 * 100, color=ORANGE, lw=1.0, ls="--", label="式：−(π×曲がり/100)²÷4")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlim(0, 4); ax.set_ylim(-0.45, 0.03)
    ax.set_xlabel("曲がりの大きさ（cm/m、軸の真ん中の片寄り÷長さ）")
    ax.set_ylabel("長さを両端の直線で測ったときのずれ（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("曲がりが小さいうちは、ずれは2乗で小さく抑えられる")
    save(fig, "a2369_dev_vs_sweep.png", SRC)

    # ---- 図2：長さのずれと、太さを測る所のずれの大きさ比べ（5,000本の合計） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    labs = ["長さを両端の直線で測る\n（太さは同じ）", "細い方の端の太さで測る\n（長さは軸に沿った長さ）", "両方\n（細い方の端＋両端の直線）"]
    vals = [main_["total_small_end_C_vs_small_end_L_pct"], main_["total_small_end_L_vs_true_pct"],
            main_["total_small_end_C_vs_true_pct"]]
    ax.bar([0, 1, 2], vals, color=[ORANGE, BLUE, LIGHT], width=0.55)
    for i, vv in enumerate(vals):
        ax.text(i, vv - 0.35, f"{vv:.4f}%", ha="center", va="top", fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(-12.5, 0.8); ax.set_ylabel("5,000本の合計のずれ（%）")
    ax.set_title("長さの測り方より、太さを測る所のほうがずっと効く")
    save(fig, "a2369_length_vs_diameter.png", SRC + "。左は長さを軸に沿った長さにした見込みとの比、中・右は本当の体積との比")

    # ---- 図3：確かめ（曲がり2倍・山と谷の形） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["主な場\n（0〜4cm/m、山1つ）", "曲がりを2倍\n（0〜8cm/m）", "山と谷が1つずつ\n（0〜4cm/m）"]
    vals = [x["dev_mean_pct"] for x in rob]
    fm = [x["formula_mean_pct"] for x in rob]
    ax.bar([0, 1, 2], vals, color=[BLUE, ORANGE, GREEN], width=0.55, label="5,000本の平均")
    ax.plot([0, 1, 2], fm, "o", color=INK, ms=5, label="式の平均")
    for i, vv in enumerate(vals):
        ax.text(i, vv - 0.02, f"{vv:.4f}%", ha="center", va="top", fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(min(vals) * 1.25, 0.05); ax.set_ylabel("長さのずれの平均（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("曲がりを2倍にすると、ずれは約4倍")
    save(fig, "a2369_checks.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
