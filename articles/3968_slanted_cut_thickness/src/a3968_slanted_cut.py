"""3968 縞にななめの切り口で見かけの厚さを測ると、切る向きが空間の中ででたらめなとき、本当の厚さの1.5倍・2倍を超えるのは何%ずつなのか？（地層の縞）

答えは式で出る。見かけの厚さ＝本当の厚さ÷sin（切り口と縞の面の角度）。
でたらめな向き＝切り口に垂直な矢印が、球の面のどこを指すのも同じ割合。100万回の確かめを、別の種で2回並べる。
"""
import csv
import json
from math import acos, asin, asinh, degrees, pi, radians, sin, sqrt
import numpy as np
import matplotlib.pyplot as plt
from common import FIELD_EXPECTED, field_check, rounded, mean_ci, save, RES, DATA, BLUE, LIGHT, GRAY, INK

RNG = np.random.default_rng
SRC = "出典：作成者が置いた式の値（記事3968）"
N = 1_000_000


def space(k):
    """でたらめな向き：k倍を超える割合（%）"""
    return 100 * (1 - sqrt(1 - 1 / k ** 2))


def even_angle(k):
    """角度が0〜90度で均しい"""
    return 100 * degrees(asin(1 / k)) / 90


def cliff(k, dip):
    """まっすぐ立つがけ（がけの向きはまわりのどちらも同じ割合）、縞の傾き dip 度"""
    c, s = sqrt(1 - 1 / k ** 2), sin(radians(dip))
    return 100 * 2 / pi * acos(c / s) if s > c else 0.0


def count(f):
    return {"over1.5": list(mean_ci(100.0 * (f > 1.5))), "over2": list(mean_ci(100.0 * (f > 2))), "median": float(np.median(f)), "min": float(f.min())}


def ball(rng, n=N):
    v = rng.standard_normal((n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    return v


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["formula"] = {"space": {"over1.5": space(1.5), "over2": space(2), "over3": space(3), "over1.1": space(1.1), "median": 1 / sqrt(.75), "mean": pi / 2, "q90": 1 / sqrt(1 - .9 ** 2)},
                      "even_angle": {"over1.5": even_angle(1.5), "over2": even_angle(2), "median": 1 / sin(radians(45))},
                      "angle_for_1.5": degrees(asin(1 / 1.5)), "angle_for_2": degrees(asin(.5)),
                      "cliff_dip_limit_1.5": degrees(acos(1 / 1.5)), "cliff_dip_limit_2": degrees(acos(.5)),
                      "cliff": {str(d): {"over1.5": cliff(1.5, d), "over2": cliff(2, d), "max_times": 1 / sin(radians(90 - d)) if d < 90 else None} for d in (0, 15, 30, 45, 60, 75, 90)},
                      "thinnest_of": {str(k): {"over1.5": 100 * (space(1.5) / 100) ** k, "over2": 100 * (space(2) / 100) ** k} for k in (1, 2, 3, 5)}}
    v = ball(RNG(3968)); a = count(1 / np.sqrt(1 - v[:, 2] ** 2)); v = ball(RNG([3968, 10])); b = count(1 / np.sqrt(1 - v[:, 2] ** 2))
    # 縞の傾きを変えても同じか：でたらめな向きの切り口を、60度傾いた縞に当てる
    n60 = np.array([sin(radians(60)), 0.0, .5]); c = count(1 / np.sqrt(1 - (v @ n60) ** 2))
    out["count"] = {"space_seed_3968": a, "space_seed_3968_10": b, "space_layers_tilted_60": c,
                    "even_angle": count(1 / np.sin(np.deg2rad(RNG([3968, 1]).uniform(0, 90, N))))}
    out["count"]["cliff"] = {str(d): count(1 / np.sqrt(1 - (np.sin(np.deg2rad(d)) * np.cos(RNG([3968, 2, d]).uniform(0, 2 * pi, N))) ** 2)) for d in (30, 45, 60, 75, 90)}
    out["count"]["thinnest_of"] = {}
    for k in (2, 3, 5):
        f = (1 / np.sqrt(1 - RNG([3968, 3, k]).random((200_000, k)) ** 2)).min(1); out["count"]["thinnest_of"][str(k)] = count(f)
    (RES / "a3968_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(RES / "by_cut.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["cut", "layer_dip_deg", "formula_over_1.5_pct", "formula_over_2_pct", "count_over_1.5_pct", "count_over_2_pct"])
        q = out["count"]; w.writerow(["空間の中ででたらめ", ""] + [round(x, 4) for x in (space(1.5), space(2), a["over1.5"][0], a["over2"][0])])
        w.writerow(["角度が0〜90度で均しい", ""] + [round(x, 4) for x in (even_angle(1.5), even_angle(2), q["even_angle"]["over1.5"][0], q["even_angle"]["over2"][0])])
        for d in (30, 45, 60, 75, 90):
            w.writerow(["まっすぐ立つがけ", d] + [round(x, 4) for x in (cliff(1.5, d), cliff(2, d), q["cliff"][str(d)]["over1.5"][0], q["cliff"][str(d)]["over2"][0])])
    ks = np.round(np.arange(1, 5.001, .05), 2)
    with open(DATA / "over_by_times.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["times", "space_pct", "even_angle_pct", "cliff_dip60_pct", "cliff_dip75_pct"])
        for k in ks: w.writerow([k] + [round(x, 4) for x in (space(k), even_angle(k), cliff(k, 60), cliff(k, 75))])

    # ---- 図1：角度と見かけの厚さ ----
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0))
    for ax, ang in zip(axes, (90, 60, 41.8103, 30)):
        th = radians(ang)
        for k, col in enumerate(("white", LIGHT, "white")):
            ax.fill_between([-3, 3], k - 1.5, k - .5, color=col, ec="none")
        ax.hlines([-.5, .5], -3, 3, color=INK, lw=.8)
        dx, dy = np.cos(th), np.sin(th); L = .5 / dy
        ax.plot([-1.4 / dy * dx, 1.4 / dy * dx], [-1.4, 1.4], color=GRAY, lw=2.2); ax.plot([-L * dx, L * dx], [-.5, .5], color=INK, lw=4.5, solid_capstyle="butt")
        ax.annotate("", (-1.75, .5), (-1.75, -.5), arrowprops=dict(arrowstyle="<->", color=INK, lw=1, shrinkA=0, shrinkB=0)); ax.text(-1.65, 0, "1", va="center", fontsize=11)
        ax.set_xlim(-2.4, 2.4); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal"); ax.axis("off"); t = 1 / dy
        ax.set_title(f"角度{ang:.0f}度\n見かけは{t:.4g}倍", fontsize=11.5)
    fig.suptitle("切り口がななめになるほど、同じ縞が厚く見える", y=1.06, fontsize=13)
    save(fig, "a3968_angle_and_thickness.png", SRC + "。青い帯が1枚の縞、灰色の線が切り口、黒く太い所が切り口に出た縞の幅（縞の線と直角の向きに切った図）。角度42度は、くわしくは41.8103度", y=.04)

    # ---- 図2：何倍を超えるか ----
    fig, ax = plt.subplots(figsize=(8.5, 5)); x = np.linspace(1.0001, 4, 1200)
    for d in (45, 60, 75, 90):
        y = np.array([cliff(k, d) for k in x]); y[y == 0] = np.nan; ax.plot(x, y, color=LIGHT, lw=2, label="まっすぐ立つがけ（縞の傾きごと）" if d == 45 else None)
    for (tx, ty), d in zip(((1.43, 1.5), (1.72, 5), (2.42, 14), (3.3, 22)), (45, 60, 75, 90)): ax.text(tx, ty, f"傾き{d}度", fontsize=9, color=INK)
    ax.plot(x, [even_angle(k) for k in x], "--", color=GRAY, lw=2, label="角度が0〜90度で均しい"); ax.plot(x, [space(k) for k in x], "-", color=INK, lw=2.4, label="空間の中ででたらめな向き")
    for k in (1.5, 2): ax.plot(k, space(k), "o", color=INK); ax.annotate(f"{k:g}倍超\n{space(k):.1f}%", (k, space(k)), (1.04 if k == 1.5 else 2.12, 7 if k == 1.5 else 1.5), fontsize=10, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.set_xlim(1, 4); ax.set_ylim(0, 100); ax.set_xlabel("見かけの厚さは、本当の厚さの何倍か"); ax.set_ylabel("その倍を超える割合（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("何倍を超えるかの割合は、「でたらめ」の決め方で変わる"); save(fig, "a3968_share_over.png", SRC)

    # ---- 図3：縞の傾き ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); d = np.linspace(0, 90, 1801)
    ax.plot(d, [cliff(1.5, q) for q in d], color=LIGHT, lw=3, label="まっすぐ立つがけで1.5倍超"); ax.plot(d, [cliff(2, q) for q in d], color=LIGHT, lw=3, ls=":", label="まっすぐ立つがけで2倍超")
    ax.axhline(space(1.5), color=INK, lw=1.8, label="でたらめな向きで1.5倍超"); ax.axhline(space(2), color=INK, lw=1.8, ls=":", label="でたらめな向きで2倍超")
    ax.set_xlim(0, 90); ax.set_xticks(range(0, 91, 15)); ax.set_ylim(0, 60); ax.set_xlabel("縞の傾き（度。0は水平）"); ax.set_ylabel("その倍を超える割合（%）"); ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("まっすぐ立つがけでは、縞の傾きが約48度までなら1.5倍を超えない"); save(fig, "a3968_cliff_by_dip.png", SRC)


if __name__ == "__main__":
    main()
