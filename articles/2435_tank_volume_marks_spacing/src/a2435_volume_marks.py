"""2435 量を10等分した位置に目盛りを引くと、目盛りの間隔は真ん中と底とで何倍違うのか？（容器の目盛り）

企画137の共通の場（場の種2433）の既定の槽（直径2.0m・長さ6.0m・両端が平ら）。
目盛りの高さ＝h_from_vol(満杯×k/10)（k＝0〜10）。「底」＝0〜10%の間隔、「真ん中」＝40〜50%の間隔。
主な量＝底÷真ん中。
確かめ：20等分、直径1m・3m、目盛りの高さを cm に丸めて引いたときの量のずれ（read_cm）。
この場面は乱数を使わない（場の確かめだけ field_check() を流す）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (vol_hcyl, h_from_vol, read_cm, field_check, FIELD_EXPECTED, D_TANK, L_TANK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2435
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の寝かせた円い槽（直径2.0m・長さ6.0m・両端が平ら）"


def vol_marks(n, D=D_TANK, L=L_TANK):
    full = float(vol_hcyl(D, D, L))
    k = np.arange(n + 1)
    h = h_from_vol(full * k / n, D, L)
    h[0], h[-1] = 0.0, D
    gaps = np.diff(h)
    return h, gaps, full


def summary(n, D=D_TANK, L=L_TANK):
    h, gaps, full = vol_marks(n, D, L)
    mid = n // 2 - 1                    # 真ん中の下側の間隔（10等分なら40〜50%）
    return {"n_div": n, "D_m": D, "L_m": L, "mark_h_cm": [float(x * 100) for x in h],
            "gap_cm": [float(x * 100) for x in gaps],
            "bottom_gap_cm": float(gaps[0] * 100), "middle_gap_cm": float(gaps[mid] * 100),
            "middle_gap_upper_cm": float(gaps[mid + 1] * 100),
            "ratio_bottom_over_middle": float(gaps[0] / gaps[mid]),
            "bottom_over_D": float(gaps[0] / D), "middle_over_D": float(gaps[mid] / D)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ：10等分 ----
    m10 = summary(10)
    out["main"] = m10
    # 間隔の表
    rows = []
    for k in range(10):
        rows.append({"from_pct": k * 10, "to_pct": (k + 1) * 10, "h_from_cm": m10["mark_h_cm"][k],
                     "h_to_cm": m10["mark_h_cm"][k + 1], "gap_cm": m10["gap_cm"][k],
                     "gap_over_middle": m10["gap_cm"][k] / m10["middle_gap_cm"]})
    out["gaps_10"] = rows

    # ---- 確かめ1：20等分 ----
    out["div20"] = summary(20)
    # ---- 確かめ2：直径1m・3m ----
    out["by_diameter"] = [summary(10, D) for D in (1.0, 2.0, 3.0)]
    # ---- 確かめ3：目盛りの高さを cm に丸めて引く ----
    h, _, full = vol_marks(10)
    hr = read_cm(h)
    vr = vol_hcyl(hr) / full * 100
    cm_rows = []
    for k in range(11):
        cm_rows.append({"k": k, "target_pct": k * 10.0, "mark_h_cm": float(h[k] * 100), "rounded_h_cm": float(hr[k] * 100),
                        "vol_at_rounded_pct": float(vr[k]), "err_pt": float(vr[k] - k * 10),
                        "err_L": float((vr[k] - k * 10) / 100 * full * 1000)})
    out["rounded_cm"] = {"rows": cm_rows,
                         "max_abs_err_L": max(abs(r["err_L"]) for r in cm_rows),
                         "max_abs_err_pt": max(abs(r["err_pt"]) for r in cm_rows)}
    # 丸めた目盛りの間隔（cm）
    out["rounded_cm"]["bottom_gap_cm"] = float((hr[1] - hr[0]) * 100)
    out["rounded_cm"]["middle_gap_cm"] = float((hr[5] - hr[4]) * 100)

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(DATA / "gaps_10.csv", rows)
    wcsv(RES / "rounded_cm_marks.csv", cm_rows)
    wcsv(RES / "checks.csv",
         [{"check": f"{x['n_div']}等分・直径{x['D_m']:.0f}m", "bottom_gap_cm": x["bottom_gap_cm"],
           "middle_gap_cm": x["middle_gap_cm"], "ratio_bottom_over_middle": x["ratio_bottom_over_middle"]}
          for x in [out["main"], out["div20"]] + [d for d in out["by_diameter"] if d["D_m"] != D_TANK]])

    # ---- 図1：断面に目盛りを引いた図 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.add_patch(plt.Circle((0, 100), 100, fill=False, ec=INK, lw=1.5, zorder=3))
    for k, hh in enumerate(m10["mark_h_cm"]):
        w = 2 * np.sqrt(max(hh * (200 - hh), 0))
        ax.plot([-w / 2, w / 2], [hh, hh], color=BLUE if 0 < k < 10 else GRAY, lw=1.1)
        ax.plot([100, 112], [hh, hh], color=BLUE if 0 < k < 10 else GRAY, lw=1.1)
        ax.text(115, hh, f"{k * 10}%：{hh:.2f}cm", va="center", fontsize=9)
    for k, col in ((0, ORANGE), (4, GREEN)):
        a, b = m10["mark_h_cm"][k], m10["mark_h_cm"][k + 1]
        ax.plot([-125, -125], [a, b], color=col, lw=1.6)
        ax.plot([-133, -117], [a, a], color=col, lw=1.6); ax.plot([-133, -117], [b, b], color=col, lw=1.6)
        ax.text(-138, (a + b) / 2, f"{'底' if k == 0 else '真ん中'}の間隔 {b - a:.3f}cm", ha="right", va="center", fontsize=10, color=col)
    ax.set_aspect("equal"); ax.set_xlim(-245, 205); ax.set_ylim(-5, 205); ax.axis("off")
    ax.set_title("量を10%ずつに分ける線：底の間隔は真ん中の1.984倍", fontsize=12.5)
    save(fig, f"a{NO}_marks_on_section.png", SRC + "。槽の端から見た断面。右の数字は目盛りの高さ")

    # ---- 図2：間隔の棒 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(10)
    g = [r["gap_cm"] for r in rows]
    cols = [ORANGE if k in (0, 9) else (GREEN if k in (4, 5) else LIGHT) for k in x]
    ax.bar(x, g, 0.62, color=cols)
    for xi, v in zip(x, g):
        ax.text(xi, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['from_pct']}〜\n{r['to_pct']}%" for r in rows], fontsize=8.5)
    ax.set_ylim(0, 36); ax.set_ylabel("目盛りの間隔（cm）")
    ax.set_xlabel("量の範囲（満杯に対する%）")
    ax.set_title("同じ10%の量でも、目盛りの間隔は15.77cm から31.30cm まで変わる")
    save(fig, f"a{NO}_gap_by_interval.png", SRC + "。目盛りの高さは量から2つに分けて狭めて出した")

    # ---- 図3：cm に丸めた目盛りのずれ ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    kk = [r["k"] for r in cm_rows]; e = [r["err_L"] for r in cm_rows]
    ax.bar(kk, e, 0.6, color=[ORANGE if v > 0 else BLUE for v in e])
    for k, v, r in zip(kk, e, cm_rows):
        if 0 < k < 10:
            ax.text(k, v + (3 if v >= 0 else -3), f"{v:+.1f}L\n({r['rounded_h_cm']:.0f}cm)", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(1, 10)); ax.set_xticklabels([f"{k * 10}%" for k in range(1, 10)])
    ax.set_xlim(0.4, 9.6)
    lim = max(map(abs, e)) * 1.6
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("目盛り（満杯に対する%）。かっこは cm に丸めて引いた高さ")
    ax.set_ylabel("丸めた高さの量−目盛りの量（L）")
    ax.set_title("目盛りを1cm 単位で引くと、量は目盛りから最大26.8L ずれる")
    save(fig, f"a{NO}_rounded_marks.png", SRC + "。満杯は18,849.556L")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
