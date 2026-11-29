"""1629 展示会の区画の広さを、仕切りの板の内側で測るか、板の厚みの真ん中で測るか（広さの測り方）

企画70の共通の場：区画群A（架空の展示会の会場の区画40個、3m×3m〜6m×4m の長方形、仕切りの板の厚み6cm）。
区画の大きさは板の厚みの真ん中を結んだ線（真ん中の線）で置く。板の内側の広さは、四方の板の厚みの半分ずつを除いた長方形。
巻き尺は1mm単位で読み、1回ごとの誤差は標準偏差2mm。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1629
T = 0.06          # 板の厚み（m）
TAPE_SD = 0.002   # 巻き尺の1回ごとの誤差（m）
N_MEAS = 1000     # 巻き尺で測り直す回数
SRC = "出典：架空の展示会の区画（作成者が置いた寸法と巻き尺の誤差からの乱数、seed 1629）"


def inside_area(w, d, t, sides=4):
    """真ん中の線で w×d の区画の、板の内側の広さ。sides=3 は前（通路側）に板がない区画"""
    wi = w - t
    di = d - t if sides == 4 else d - t / 2
    return wi * di


def formula_gap(w, d, t, sides=4):
    """真ん中−内側の式：4方は t(w+d)−t²、3方は t·d + (t/2)·w − t²/2"""
    if sides == 4:
        return t * (w + d) - t * t
    return t * d + t / 2 * w - t * t / 2


def tape(rng, x, n):
    """巻き尺で長さ x を n 回測る（誤差 sd 2mm、1mm 単位で読む）"""
    return np.round((x + rng.normal(0, TAPE_SD, n)) * 1000) / 1000


def r4(x):
    return float(round(float(x), 4))


def r2(x):
    return float(round(float(x), 2))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # ---- 区画群A：40区画 ----
    ws = np.arange(3.0, 6.01, 0.5)
    ds = np.array([3.0, 3.5, 4.0])
    W = rng.choice(ws, 40)
    D = rng.choice(ds, 40)
    ids = [f"A{i + 1:02d}" for i in range(40)]
    center = W * D
    inside = inside_area(W, D, T)
    gap = center - inside
    gap_f = formula_gap(W, D, T)
    ratio = gap / center * 100
    per = 2 * (W + D)

    # 巻き尺で内側の縦横を1回ずつ測る（1,000回）
    meas_mean, meas_sd, meas_over = [], [], []
    for i in range(40):
        mw = tape(rng, W[i] - T, N_MEAS)
        md = tape(rng, D[i] - T, N_MEAS)
        a = mw * md
        meas_mean.append(a.mean())
        meas_sd.append(a.std())
        meas_over.append(float(np.mean(a >= center[i])))
    meas_mean = np.array(meas_mean); meas_sd = np.array(meas_sd)

    booths = pd.DataFrame({
        "booth": ids, "w_center_m": W, "d_center_m": D,
        "area_center_m2": np.round(center, 4), "area_inside_m2": np.round(inside, 4),
        "gap_m2": np.round(gap, 4), "gap_pct": np.round(ratio, 2),
        "perimeter_center_m": per, "tape_area_mean_m2": np.round(meas_mean, 4),
        "tape_area_sd_m2": np.round(meas_sd, 4),
    })
    booths.to_csv(DATA / "booths.csv", index=False)

    # ---- 同じ広さで形を変える（場面で足すもの） ----
    shapes = []
    for area in (9.0, 12.0, 24.0):
        for k in (1, 1.5, 2, 4, 8):
            d = np.sqrt(area / k); w = area / d
            g = formula_gap(w, d, T)
            g_calc = area - inside_area(w, d, T)
            shapes.append({"area_center_m2": area, "long_to_short": k,
                           "w_center_m": r4(w), "d_center_m": r4(d),
                           "gap_m2": r4(g_calc), "gap_pct": r2(g_calc / area * 100),
                           "formula_gap_m2": r4(g)})
    shapes = pd.DataFrame(shapes)
    shapes.to_csv(RES / "by_shape.csv", index=False)

    # 正方形で大きさを変える（3m×3m より小さい区画は場面で足したもの）
    squares = []
    for s in (2.0, 2.5, 3.0, 4.0, 5.0, 6.0):
        g = s * s - inside_area(s, s, T)
        squares.append({"side_m": s, "area_center_m2": s * s, "gap_m2": r4(g), "gap_pct": r2(g / (s * s) * 100)})
    squares = pd.DataFrame(squares)
    squares.to_csv(RES / "by_square.csv", index=False)

    # ---- 確かめ：板の厚み・前が開いている区画 ----
    rob = []
    for t in (0.03, 0.06, 0.10):
        for sides in (4, 3):
            ins = inside_area(W, D, t, sides)
            g = center - ins
            gf = formula_gap(W, D, t, sides)
            rr = g / center * 100
            rob.append({"board_m": t, "sides_with_board": sides,
                        "total_center_m2": r4(center.sum()), "total_inside_m2": r4(ins.sum()),
                        "total_gap_pct": r2(g.sum() / center.sum() * 100),
                        "booth_gap_pct_min": r2(rr.min()), "booth_gap_pct_max": r2(rr.max()),
                        "booth_gap_m2_min": r4(g.min()), "booth_gap_m2_max": r4(g.max()),
                        "formula_match_within_1e-9_m2": bool(np.abs(g - gf).max() < 1e-9)})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    # 比の近似：(t/2)×周り÷広さ と比べる
    approx = T / 2 * per / center * 100
    small = W * D == center.min()
    big = W * D == center.max()

    main_res = {
        "booths_n": 40, "board_m": T,
        "area_center_min_m2": r4(center.min()), "area_center_max_m2": r4(center.max()),
        "gap_pct_min": r2(ratio.min()), "gap_pct_max": r2(ratio.max()),
        "gap_m2_min": r4(gap.min()), "gap_m2_max": r4(gap.max()),
        "gap_pct_smallest_booth": r2(ratio[small].mean()), "gap_pct_largest_booth": r2(ratio[big].mean()),
        "formula_match_within_1e-9_m2": bool(np.abs(gap - gap_f).max() < 1e-9),
        "booth_sizes": {f"{w:g}x{d:g}": int(n) for (w, d), n in pd.Series(list(zip(W, D))).value_counts().sort_index().items()},
        "max_abs_approx_diff_pctpt": r2(np.abs(ratio - approx).max()),
        "total_center_m2": r4(center.sum()), "total_inside_m2": r4(inside.sum()),
        "total_gap_m2": r4(gap.sum()), "total_gap_pct": r2(gap.sum() / center.sum() * 100),
        "mean_booth_gap_pct": r2(ratio.mean()),
        "tape_area_sd_m2_min": r4(meas_sd.min()), "tape_area_sd_m2_max": r4(meas_sd.max()),
        "tape_bias_max_abs_m2": r4(np.abs(meas_mean - inside).max()),
        "tape_reach_center_share": float(np.mean(meas_over)),
        "gap_over_tape_sd_min": r2((gap / meas_sd).min()),
        "shape_12m2_pct": {str(k): r4(v) for k, v in zip(shapes[shapes.area_center_m2 == 12].long_to_short,
                                                         shapes[shapes.area_center_m2 == 12].gap_pct)},
        "run_note": "巻き尺は区画ごとに内側の縦横を1回ずつ、1,000回測り直した",
    }
    (RES / "a1629_main.json").write_text(json.dumps(main_res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：40区画の差の割合と広さ ----
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    kk = np.maximum(W, D) / np.minimum(W, D)
    sc = ax.scatter(center, ratio, c=kk, cmap="viridis", s=42, edgecolor="white", zorder=3)
    xs = np.linspace(8.5, 25, 100)
    ax.plot(xs, (T * 2 * np.sqrt(xs) - T * T) / xs * 100, color=GRAY, lw=1, ls="--", label="正方形のときの式")
    cb = fig.colorbar(sc, ax=ax); cb.set_label("長い辺÷短い辺")
    ax.set_xlabel("真ん中の線で測った広さ（㎡）")
    ax.set_ylabel("内側が真ん中より小さい割合（%）")
    ax.set_ylim(0, 4.5)
    ax.set_title("板6cm：40区画の内側は真ん中より何%小さいか")
    ax.legend(loc="lower left", frameon=False)
    save(fig, "a1629_booths.png", SRC)

    # ---- 図2：同じ広さで細長さを変える ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ks = [1, 1.5, 2, 4, 8]
    wbar = 0.26
    for j, (area, col) in enumerate(zip((9.0, 12.0, 24.0), (ORANGE, BLUE, GREEN))):
        sub = shapes[shapes.area_center_m2 == area]
        xpos = np.arange(5) + (j - 1) * wbar
        ax.bar(xpos, sub.gap_pct, width=wbar, color=col, label=f"{area:g}㎡")
        for x, v in zip(xpos, sub.gap_pct):
            ax.text(x, v + 0.08, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels([f"{k:g}:1" for k in ks])
    ax.set_xlabel("長い辺：短い辺（真ん中の線）")
    ax.set_ylabel("内側が真ん中より小さい割合（%）")
    ax.set_ylim(0, max(shapes.gap_pct) * 1.15)
    ax.set_title("同じ広さでも、細長いほど差の割合は大きい（板6cm）")
    ax.legend(frameon=False, title="真ん中の広さ")
    save(fig, "a1629_shape.png", SRC)

    # ---- 図3：板の厚み・前が開いた区画 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labs = []
    vals = []
    cols = []
    for _, r in rob.iterrows():
        labs.append(f"{r.board_m * 100:g}cm・{'4方' if r.sides_with_board == 4 else '前なし'}")
        vals.append(r.total_gap_pct)
        cols.append(BLUE if r.sides_with_board == 4 else LIGHT)
    ax.bar(range(len(vals)), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.08, f"{v:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("40区画の合計で内側が小さい割合（%）")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("板の厚みと前の板の有無で、40区画の合計の差")
    save(fig, "a1629_robust.png", SRC)

    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print(rob.to_string()); print(shapes.to_string()); print(squares.to_string())
    print(f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
