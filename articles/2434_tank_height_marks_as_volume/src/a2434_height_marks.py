"""2434 高さを10等分した目盛りを量の10%ずつと読むと、いちばん外れる目盛りでは量を何%読み違えるのか？（容器の目盛り）

企画137の共通の場（場の種2433）の既定の槽（直径2.0m・長さ6.0m・両端が平ら）。
目盛り k（k＝1〜9）は高さ0.2k m。読んだ割合＝10k%、本当の割合＝vol_hcyl(0.2k)÷満杯。
主な量＝満杯に対するポイント（10k−本当の割合）の絶対値がいちばん大きい目盛り。本当の量に対する%ずれも並べる。
確かめ：目盛りの間の高さも0.1mm ごとに見た最大、目盛りを5等分・20等分、直径1m・3m。
この場面は乱数を使わない（場の確かめだけ field_check() を流す）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (vol_hcyl, field_check, FIELD_EXPECTED, D_TANK, L_TANK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2434
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の寝かせた円い槽（直径2.0m・長さ6.0m・両端が平ら）"


def marks(n, D=D_TANK, L=L_TANK):
    """高さを n 等分した目盛り（端の0と満杯は除く）ごとの、読んだ割合と本当の割合"""
    full = float(vol_hcyl(D, D, L))
    rows = []
    for k in range(1, n):
        h = D * k / n
        true = float(vol_hcyl(h, D, L)) / full * 100
        read = 100 * k / n
        rows.append({"k": k, "h_cm": h * 100, "read_pct": read, "true_pct": true,
                     "err_pt": read - true, "err_rel_pct": (read - true) / true * 100,
                     "read_L": full * 1000 * read / 100, "true_L": full * 1000 * true / 100,
                     "err_L": full * 1000 * (read - true) / 100})
    return rows


def worst(rows):
    m = max(abs(r["err_pt"]) for r in rows)
    ks = [r["k"] for r in rows if abs(abs(r["err_pt"]) - m) < 1e-9]
    mr = max(abs(r["err_rel_pct"]) for r in rows)
    kr = [r["k"] for r in rows if abs(r["err_rel_pct"]) == mr]
    return {"max_abs_err_pt": m, "marks_at_max_pt": ks, "max_abs_err_rel_pct": mr, "mark_at_max_rel": kr}


def between(D=D_TANK, L=L_TANK, dh=1e-4):
    """目盛りの間も、高さを直線で読む（読み＝高さ÷直径）として0.1mm ごとに見る"""
    n = int(round(D / dh))
    h = np.arange(n + 1) * dh
    true = vol_hcyl(h, D, L) / vol_hcyl(D, D, L) * 100
    err = h / D * 100 - true
    i = int(np.argmax(err)); j = int(np.argmin(err))
    return {"D_m": D, "max_err_pt": float(err[i]), "h_at_max_cm": float(h[i] * 100),
            "min_err_pt": float(err[j]), "h_at_min_cm": float(h[j] * 100)}, h, err


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else
                             ("|".join(map(str, x[k])) if isinstance(x[k], list) else str(x[k])) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ：10等分 ----
    m10 = marks(10)
    out["main"] = {"n_div": 10, "marks": m10, "worst": worst(m10),
                   "full_L": float(vol_hcyl(D_TANK)) * 1000,
                   "sym_err_pt_k2_plus_k8": m10[1]["err_pt"] + m10[7]["err_pt"]}

    # ---- 確かめ1：目盛りの間（0.1mm ごと） ----
    btw, hgrid, egrid = between()
    out["between_0p1mm"] = btw
    # ---- 確かめ2：5等分・20等分 ----
    out["by_division"] = []
    for n in (5, 10, 20):
        rows = marks(n)
        out["by_division"].append({"n_div": n, "worst": worst(rows), "marks": rows})
    # ---- 確かめ3：直径1m・3m ----
    out["by_diameter"] = []
    for D in (1.0, 2.0, 3.0):
        rows = marks(10, D)
        b, _, _ = between(D)
        out["by_diameter"].append({"D_m": D, "worst": worst(rows), "between": b,
                                   "k2_err_pt": rows[1]["err_pt"], "k2_err_L": rows[1]["err_L"]})

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "marks_10.csv", m10)
    wcsv(RES / "checks.csv",
         [{"check": f"{x['n_div']}等分", "max_abs_err_pt": x["worst"]["max_abs_err_pt"],
           "marks_at_max_pt": x["worst"]["marks_at_max_pt"], "max_abs_err_rel_pct": x["worst"]["max_abs_err_rel_pct"],
           "mark_at_max_rel": x["worst"]["mark_at_max_rel"]} for x in out["by_division"]]
         + [{"check": f"直径{x['D_m']:.0f}m（10等分）", "max_abs_err_pt": x["worst"]["max_abs_err_pt"],
             "marks_at_max_pt": x["worst"]["marks_at_max_pt"], "max_abs_err_rel_pct": x["worst"]["max_abs_err_rel_pct"],
             "mark_at_max_rel": x["worst"]["mark_at_max_rel"]} for x in out["by_diameter"]])
    step = 10   # 1mm ごとに間引いて data に出す
    with open(DATA / "err_by_height_1mm.csv", "w", encoding="utf-8") as f:
        f.write("h_cm,read_pct,true_pct,err_pt\n")
        for hh, e in zip(hgrid[::step], egrid[::step]):
            f.write(f"{hh * 100:.1f},{hh / D_TANK * 100:.6f},{hh / D_TANK * 100 - e:.6f},{e:.6f}\n")

    # ---- 図1：読んだ割合と本当の割合 ----
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    hs = np.linspace(0, D_TANK, 401)
    ax.plot(hs * 100, vol_hcyl(hs) / vol_hcyl(D_TANK) * 100, color=BLUE, lw=2.2, label="本当の割合（量÷満杯）")
    ax.plot(hs * 100, hs / D_TANK * 100, "--", color=GRAY, lw=1.2, label="目盛りの読み（10%ずつ）")
    for r in m10:
        ax.plot([r["h_cm"]] * 2, [r["true_pct"], r["read_pct"]], color=ORANGE, lw=2.4)
        ax.plot(r["h_cm"], r["read_pct"], "o", color=GRAY, ms=4)
        ax.plot(r["h_cm"], r["true_pct"], "o", color=BLUE, ms=4.5)
    for k, dy in ((2, -9.5), (8, -5.5)):
        r = m10[k - 1]
        ax.annotate(f"目盛り{k}（高さ{r['h_cm']:.0f}cm）\n読み{r['read_pct']:.0f}%・本当{r['true_pct']:.3f}%\n差{r['err_pt']:+.3f}ポイント",
                    (r["h_cm"], (r["true_pct"] + r["read_pct"]) / 2), xytext=(r["h_cm"] + (30 if k == 2 else 8), r["true_pct"] + dy - (8 if k == 8 else 0)),
                    fontsize=8.8, color=INK, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xlim(0, 200); ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 201, 20)); ax.set_yticks(range(0, 101, 10))
    ax.set_xlabel("液の高さ（cm）。高さの目盛りは20cm ごと"); ax.set_ylabel("満杯に対する量（%）")
    ax.grid(color="#eeeeee", lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("いちばん外れるのは目盛り2と8で、どちらも5.762ポイント")
    save(fig, f"a{NO}_read_vs_true.png", SRC + "。オレンジの線が目盛りの読みと本当の割合の差")

    # ---- 図2：目盛りごとのずれ（ポイントと本当の量に対する%） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    ks = [r["k"] for r in m10]
    for ax, key, ttl, unit in ((axes[0], "err_pt", "満杯に対するポイント（主な物差し）", "ポイント"),
                               (axes[1], "err_rel_pct", "本当の量に対する%", "%")):
        v = [r[key] for r in m10]
        cols = [ORANGE if x > 0 else BLUE for x in v]
        ax.bar(ks, v, 0.6, color=cols)
        for k, x in zip(ks, v):
            ax.text(k, x + (0.02 if x > 0 else -0.02) * (max(map(abs, v))), f"{x:+.{3 if unit == 'ポイント' else 1}f}",
                    ha="center", va="bottom" if x > 0 else "top", fontsize=8)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(ks); ax.set_xticklabels([f"{k}\n({k * 20}cm)" for k in ks], fontsize=8.5)
        ax.set_xlabel("目盛り（高さ）")
        ax.set_ylabel(f"読み−本当（{unit}）")
        lim = max(map(abs, v)) * 1.25
        ax.set_ylim(-lim, lim) if unit == "ポイント" else ax.set_ylim(-20, lim)
        ax.set_title(ttl, fontsize=11)
    fig.suptitle("下半分は多く読み、上半分は少なく読む。%で見ると目盛り1が+92.1%", fontsize=12.5)
    fig.tight_layout()
    save(fig, f"a{NO}_err_by_mark.png", SRC + "。読み＝10k%、本当＝高さ0.2k m までの量÷満杯")

    # ---- 図3：目盛りの間まで見たずれと、5・10・20等分の目盛り ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(hgrid * 100, egrid, color=GRAY, lw=1.4, label="高さを直線で読んだずれ（0.1mm ごと）")
    for x, c, mk in zip(out["by_division"], (GREEN, ORANGE, BLUE), ("s", "o", ".")):
        ax.plot([r["h_cm"] for r in x["marks"]], [r["err_pt"] for r in x["marks"]], mk, color=c, ms=7 if mk != "." else 8,
                label=f"{x['n_div']}等分の目盛り（いちばん外れる {x['worst']['max_abs_err_pt']:.3f}ポイント）")
    ax.plot(btw["h_at_max_cm"], btw["max_err_pt"], "v", color=INK, ms=7)
    ax.annotate(f"高さ{btw['h_at_max_cm']:.1f}cm で\n{btw['max_err_pt']:+.3f}ポイント", (btw["h_at_max_cm"], btw["max_err_pt"]),
                xytext=(btw["h_at_max_cm"] + 14, btw["max_err_pt"] + 0.6), fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(0, 200); ax.set_ylim(-7.8, 7.8); ax.set_xticks(range(0, 201, 20))
    ax.set_xlabel("液の高さ（cm）"); ax.set_ylabel("読み−本当（満杯に対するポイント）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("5・10・20等分とも、いちばん外れるのは高さ40cm と160cm の目盛り")
    save(fig, f"a{NO}_between_marks.png", SRC + "。目盛りの間は、高さ÷直径を割合と読むとした")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
