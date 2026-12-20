"""2444 底の丸い槽を、平らな底の円い柱として読むと、量が少ないときに何%多く見るのか？（容器の目盛り）

企画137の共通の場（場の種2433）の底の丸い槽：立てた円い槽、半径1.0m、底は深さ0.3m の球の一部、
その上に高さ3.0m の円い柱。高さはいちばん低い所から測る。読む量＝π×1²×h（vol_dome_flat）、
本当の量＝vol_dome(h)。主な値は高さ0.5m。乱数は使わない（場の確かめだけ流す）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, FIELD_EXPECTED, vol_dome, vol_dome_flat, DOME_R, DOME_A, DOME_HC, FINE_DH,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2444）。企画137の底の丸い槽の式（乱数は使わない）"
HEIGHTS = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.3)


def over_pct(h, R=DOME_R, a=DOME_A):
    t = vol_dome(h, R=R, a=a)
    return float((vol_dome_flat(h, R) - t) / t * 100)


def vol_dome_fine(h, R=DOME_R, a=DOME_A, Hc=DOME_HC, dh=FINE_DH):
    """細かく刻んだ足し算：0〜h を dh ずつに切り、各切れの真ん中の高さの断面積×dh を足す（m³）"""
    S = (R * R + a * a) / (2 * a)
    n = int(np.floor(h / dh + 1e-9))
    y = (np.arange(n) + 0.5) * dh
    r2 = np.where(y < a, S * S - (S - y) ** 2, R * R)
    v = float((np.pi * r2).sum() * dh)
    rest = h - n * dh
    if rest > 1e-12:
        ym = n * dh + rest / 2
        v += np.pi * (S * S - (S - ym) ** 2 if ym < a else R * R) * rest
    return v


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = (DOME_R ** 2 + DOME_A ** 2) / (2 * DOME_A)
    rows = []
    for h in HEIGHTS:
        t = float(vol_dome(h)); r = float(vol_dome_flat(h))
        rows.append({"h_m": h, "true_L": t * 1000, "flat_L": r * 1000, "over_L": (r - t) * 1000,
                     "over_pct": over_pct(h)})
    cap_L = float(vol_dome(DOME_A) * 1000)
    out["main"] = {
        "sphere_radius_m": S, "cap_L": cap_L, "cylinder_part_of_cap_height_L": float(np.pi * DOME_R ** 2 * DOME_A * 1000),
        "over_L_above_cap_formula": float((np.pi * DOME_R ** 2 * DOME_A - vol_dome(DOME_A)) * 1000),
        "full_true_L": float(vol_dome(DOME_A + DOME_HC) * 1000), "full_flat_L": float(vol_dome_flat(DOME_A + DOME_HC) * 1000),
        "by_height": rows,
        "h_where_over_below_10pct_m": None, "h_where_over_below_5pct_m": None,
    }
    hh = np.round(np.arange(0.01, 3.3001, 0.01), 2)
    op = np.array([over_pct(h) for h in hh])
    for thr, key in ((10, "h_where_over_below_10pct_m"), (5, "h_where_over_below_5pct_m")):
        idx = np.where(op < thr)[0]
        out["main"][key] = float(hh[idx[0]]) if len(idx) else None
    # 細かく刻んだ足し算
    out["fine_check"] = {str(h): {"formula_L": float(vol_dome(h) * 1000), "fine_L": vol_dome_fine(h) * 1000,
                                  "fine_over_pct": float((vol_dome_flat(h) - vol_dome_fine(h)) / vol_dome_fine(h) * 100)}
                         for h in (0.1, 0.3, 0.5, 3.3)}
    # 確かめ：底の深さ・半径
    robust = []
    for R, a in ((1.0, 0.2), (1.0, 0.3), (1.0, 0.4), (0.5, 0.3), (1.5, 0.3)):
        r = {"R_m": R, "a_m": a, "sphere_radius_m": (R * R + a * a) / (2 * a),
             "over_L_above_cap": float((np.pi * R * R * a - vol_dome(a, R=R, a=a)) * 1000)}
        for h in (0.1, 0.3, 0.5, 1.0):
            r[f"over_pct_h{h}"] = over_pct(h, R, a)
        r["over_pct_full"] = over_pct(a + DOME_HC, R, a)   # 満杯（高さ＝底の深さ＋3.0m）
        robust.append(r)
    out["robust"] = robust

    with open(RES / "a2444_main.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_height.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 6) for k, v in r.items()})
    with open(RES / "robust.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(robust[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in robust:
            w.writerow({k: round(v, 6) for k, v in r.items()})
    with open(DATA / "curve_1cm.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["h_m", "true_L", "flat_L", "over_L", "over_pct"])
        for h, o in zip(hh, op):
            t = float(vol_dome(h)) * 1000; r = float(vol_dome_flat(h)) * 1000
            w.writerow([h, round(t, 4), round(r, 4), round(r - t, 4), round(o, 6)])

    # 図1：高さと%多く見る割合
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(hh, op, color=ORANGE, lw=2)
    ax.set_yscale("log")
    ax.axvline(DOME_A, color=GRAY, lw=0.8, ls="--")
    ax.text(DOME_A + 0.03, 300, "丸い底の\nいちばん上（0.3m）", fontsize=9, color=GRAY, va="center")
    for h in (0.1, 0.5, 1.0, 3.3):
        v = over_pct(h)
        ax.plot([h], [v], "o", color=ORANGE)
        ax.annotate(f"{h}m：+{v:.3f}%", (h, v), xytext=(8, 6), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("読んだ高さ（m、いちばん低い所から）")
    ax.set_ylabel("平らな底として読んだ量の多さ（%、対数の目盛り）")
    ax.set_xlim(0, 3.4)
    ax.set_title("平らな底として読むと、量が少ないときほど割合で多く見る")
    save(fig, "a2444_over_pct_by_height.png", SRC)

    # 図2：0〜1m の本当の量と読む量
    fig, ax = plt.subplots(figsize=(8, 4.6))
    h1 = hh[hh <= 1.0]
    ax.plot(h1, [float(vol_dome(h)) * 1000 for h in h1], color=BLUE, lw=2, label="本当の量（底の丸い槽）")
    ax.plot(h1, [float(vol_dome_flat(h)) * 1000 for h in h1], color=ORANGE, lw=2, ls="--", label="平らな底の円い柱として読んだ量")
    ax.axvline(DOME_A, color=GRAY, lw=0.8, ls=":")
    ov = out["main"]["over_L_above_cap_formula"]
    ax.annotate(f"0.3m より上では差は一定\n（{ov:,.3f}L）", (0.75, (float(vol_dome(0.75)) + float(vol_dome_flat(0.75))) / 2 * 1000),
                xytext=(0.45, 2700), fontsize=9, arrowprops=dict(arrowstyle="->", color=GRAY))
    ax.set_xlabel("読んだ高さ（m）")
    ax.set_ylabel("量（L）")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, None)
    ax.set_title("高さ1m までの量：差は丸い底の中で広がり、その上では一定")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2444_volume_0_to_1m.png", SRC)

    # 図3：底の深さを変えたとき（高さ0.5m）
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    labels = [f"底の深さ{r['a_m']}m\n半径{r['R_m']}m" for r in robust]
    vals = [r["over_pct_h0.5"] for r in robust]
    cols = [ORANGE if (r["R_m"] == 1.0 and r["a_m"] == 0.3) else LIGHT for r in robust]
    bars = ax.bar(labels, vals, color=cols, edgecolor=GRAY)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1, f"+{v:.3f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("高さ0.5m で多く見る割合（%）")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title("高さ0.5m で読んだとき：底が深いほど多く見る")
    save(fig, "a2444_variants_h05.png", SRC)

    print(json.dumps({"all_equal": out["field_check"]["all_equal"], "sec": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
