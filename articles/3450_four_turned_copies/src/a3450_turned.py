"""3450 粒125個の枝を4つの向きに回して重ねた模様は、500個分の粒のうち何%が重なって消えるのか？（枝模様の育て方）

始めの125個の模様を、真ん中の粒を中心に0・90・180・270度に回して重ね、残ったマスを数える。
回す中心からの離れ、粒の数、くっつく決まりを変えた場合、違う4枚を重ねた場合、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (grow, far, mean_band, ratio_band, q_inv, field_check, rounded, round_half_up, save, FIELD_EXPECTED, RES, DATA,
                    BLUE, ORANGE, GREEN, INK)

SRC = "出典：作成者が置いた架空の枝模様（記事3450。乱数の種 3441）"
SRC2 = "出典：作成者が置いた架空の枝模様（記事3450。乱数の種 3441、くっつく決まりを変えた分は 3450）"
SEED = 3450
REMAKE = [344101, 344102, 344103, 344104, 344105]


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def check_field(f=None):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(v, nd=2):
    return f"{round_half_up(v, nd):,.{nd}f}"


def bars(ax, at, bands, faces, edges=None, hatches=None, width=0.6, nd=1, gap=0.02, unit=""):
    """棒と95%の幅と値"""
    high = max(b[2] for b in bands)
    for i, (p, b) in enumerate(zip(at, bands)):
        ax.bar(p, b[0], width, color=faces[i], edgecolor=(edges or faces)[i], linewidth=1.2, hatch=(hatches or [None] * len(bands))[i])
        ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
        ax.text(p, b[2] + high * gap, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def cells(ax, x, y, color, **kw):
    """粒のあるマスを四角で塗る"""
    from matplotlib.patches import Rectangle
    for a, b in zip(x, y):
        ax.add_patch(Rectangle((a - 0.5, b - 0.5), 1, 1, facecolor=color, **{"edgecolor": "none", **kw}))


def stack(xs, ys):
    """重ねたときの、粒のあるマスと、そこにある粒の数"""
    code, n = np.unique(np.asarray(xs, np.int64) * 100000 + np.asarray(ys) + 50000, return_counts=True)
    return code // 100000, code % 100000 - 50000, n


def turned(x, y):
    """0・90・180・270度に回して重ねる"""
    return stack(np.concatenate([x, -y, -x, y]), np.concatenate([y, x, -y, -x]))


def lost(x, y):
    return 100 * (1 - len(turned(x, y)[2]) / (4 * len(x)))


def lost_all(f, n, shift=0):
    return np.array([lost(x[:n] + shift, y[:n]) for x, y in zip(f["x"], f["y"])])


def main():
    t0 = time.time()
    f = grow(); out = {"field_check": check_field(f)}
    X, Y = f["x"][:, :125], f["y"][:, :125]; v = lost_all(f, 125); r = np.hypot(X, Y)
    layers = np.array([[(turned(x, y)[2] == k).sum() for k in (1, 2, 3, 4)] for x, y in zip(X, Y)])
    near = np.array([(lost(x[a <= 8], y[a <= 8]) * (a <= 8).sum() * 4 / 100, lost(x, y) * 5) for x, y, a in zip(X, Y, r)])
    others = np.array([100 * (1 - len(stack(X[i:i + 4].ravel(), Y[i:i + 4].ravel())[2]) / 500) for i in range(0, 200, 4)])
    out["main"] = {"lost_pct": mean_band(v), "cells_left": float(layers.sum(1).mean()), "cells_by_grains_1_to_4": layers.mean(0),
                   "q10": q_inv(v, .1), "q50": q_inv(v, .5), "q90": q_inv(v, .9), "min": v.min(), "max": v.max(),
                   "center_only_lost_pct_formula": 100 * 3 / 500, "radius_125": float(far(f, 125).mean()),
                   "lost_inside_8_share_pct": 100 * ratio_band(near[:, 0], near[:, 1])[0], "grains_inside_8_pct": 100 * (r <= 8).mean(),
                   "four_other_sheets": mean_band(others)}
    rows = [{"name": "main", "grains": 125, "shift": 0, "lost": mean_band(v)}]
    for n in (30, 60, 250, 500):
        rows.append({"name": f"grains{n}", "grains": n, "shift": 0, "lost": mean_band(lost_all(f, n))})
    for c in (5, 10, 15):
        rows.append({"name": f"shift{c}", "grains": 125, "shift": c, "lost": mean_band(lost_all(f, 125, c))})
    for name, k in (("stick10", {"stick": .1}), ("slant", {"slant": True})):
        rows.append({"name": name, "grains": 125, "shift": 0, "lost": mean_band(lost_all(grow(SEED, grains=125, **k), 125))})
    out["variants"] = {a["name"]: a for a in rows}
    again = [{"seed": s, "lost_pct": float(lost_all(grow(s, grains=125), 125).mean())} for s in REMAKE]
    out["remake"] = [min(a["lost_pct"] for a in again), max(a["lost_pct"] for a in again)]
    with open(RES / "a3450_main.json", "w", encoding="utf-8") as g:
        json.dump(r4(out), g, ensure_ascii=False, indent=1)
    write_csv(RES / "variants.csv", [{"name": a["name"], "grains": a["grains"], "shift": a["shift"], "lost_pct": a["lost"][0],
                                      "low": a["lost"][1], "high": a["lost"][2]} for a in rows])
    write_csv(RES / "remake.csv", again)
    write_csv(DATA / "per_sheet.csv", [{"sheet": i + 1, "lost_pct": a, "cells_left": int(b.sum())} for i, (a, b) in enumerate(zip(v, layers))])

    # 図1：1枚目
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.1)); x, y, n = turned(X[0], Y[0]); lim = np.abs(np.r_[x, y]).max() + 1.5
    cells(axes[0], X[0], Y[0], BLUE)
    cells(axes[1], x[n == 1], y[n == 1], BLUE); cells(axes[1], x[n > 1], y[n > 1], "white", edgecolor=BLUE, linewidth=.9, hatch="//////")
    for ax, name in ((axes[0], "もとの枝（125個）"), (axes[1], f"4つの向きに回して重ねた模様（{len(n)}マス）")):
        ax.plot(0, 0, "o", color=INK, ms=4); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False); ax.set_title(name, fontsize=12)
    fig.legend(handles=[Patch(color=BLUE, label="粒が1個だけのマス"), Patch(facecolor="white", edgecolor=BLUE, hatch="//////", label="2個以上重なったマス"),
                        Line2D([], [], color=INK, marker="o", ls="", ms=4, label="始めの粒（回す中心）")],
               loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"1枚目：500個分のうち{show(v[0], 1)}%が重なって消える（200枚の平均は{show(v.mean(), 1)}%）", y=0.99)
    save(fig, "a3450_sample.png", SRC)

    # 図2：200枚の散らばり
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(v, bins=np.arange(16, 45, 2), color=BLUE, edgecolor="white", label="模様の枚数")
    ax.axvline(v.mean(), color=INK, lw=1.2, label=f"200枚の平均（{show(v.mean(), 1)}%）")
    ax.set_xlabel("500個分のうち重なって消える割合（%）"); ax.set_ylabel("枚数（200枚のうち）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"消える割合は、枚ごとに{show(v.min(), 1)}〜{show(v.max(), 1)}%と違う")
    save(fig, "a3450_spread.png", SRC)

    # 図3：離れ・粒の数・決まり
    w = out["variants"]; fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), sharey=True, gridspec_kw={"width_ratios": [4, 5, 3]})
    sets = ((["main", "shift5", "shift10", "shift15"], ["0", "5", "10", "15"], "始めの粒の、回す中心からの離れ（マス）", [BLUE] * 4),
            (["grains30", "grains60", "main", "grains250", "grains500"], ["30", "60", "125", "250", "500"], "1つの枝の粒の数（個）", [BLUE] * 5),
            (["main", "stick10", "slant"], ["100%\n上下左右", "10%\n上下左右", "100%\n斜めも"], "くっつく割合と隣", [BLUE, ORANGE, GREEN]))
    for ax, (names, ticks, label, color) in zip(axes, sets):
        bars(ax, np.arange(len(names)), [w[a]["lost"] for a in names], color); ax.set_xticks(np.arange(len(names)), ticks); ax.set_xlabel(label); ax.set_ylim(0, 54)
    axes[0].set_ylabel("重なって消える割合（%、200枚の平均）")
    fig.legend(handles=[Patch(color=BLUE, label="もとの決まり"), Patch(color=ORANGE, label="くっつく割合10%"), Patch(color=GREEN, label="斜めの隣も"),
                        Line2D([], [], color=INK, lw=1, label="95%の幅")], loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("回す中心から離すと、重なりは小さくなる", y=1.0); fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "a3450_by_setting.png", SRC2)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
