"""3449 半径30の円の内側へ真ん中から粒を出して育てると、空いた真ん中の半径が半分になるのは何個目で、出口がふさがるのは何個目なのか？（枝模様の育て方）

真ん中から30マス以上離れたマスを全部、始めの粒とみなし、真ん中のマスから出した粒を内側へくっつけていく。
円の半径、くっつく割合、隣の決まりを変えた場合と、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (grow, mean_band, ratio_band, q_inv, field_check, rounded, round_half_up, save, FIELD_EXPECTED, RES, DATA,
                    BROWN, ORANGE, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空の枝模様（記事3449。乱数の種 3449）"
SEED = 3449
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


def hollow(f, size):
    """空いた真ん中の半径が半分以下に初めてなった粒の番号と、出口がふさがった粒の番号"""
    d = np.hypot(f["x"], f["y"]); d = np.where(np.arange(d.shape[1])[None] < f["got"][:, None], d, np.inf)
    low = np.minimum.accumulate(d, 1)
    assert (low.min(1) == 0).all(), "ふさがっていない模様がある"
    return (low <= size / 2).argmax(1) + 1, f["got"], d


def free_cells(size):
    q = np.arange(-size, size + 1)
    return int((q[:, None] ** 2 + q[None] ** 2 < size * size).sum())


def one(half, plug):
    return {"half": mean_band(half), "plug": mean_band(plug), "after_half": mean_band(plug - half), "plug_per_half": ratio_band(plug, half)}


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    f = grow(SEED, start="ring", grains=900); half, plug, d = hollow(f, 30)
    q = lambda v: {"min": int(v.min()), "q10": int(q_inv(v, .1)), "q50": int(q_inv(v, .5)), "q90": int(q_inv(v, .9)), "max": int(v.max())}
    order = np.arange(d.shape[1])[None]
    late = (order >= half[:, None]) & (order < plug[:, None])
    out["main"] = {**one(half, plug), "half_spread": q(half), "plug_spread": q(plug), "free_cells": free_cells(30),
                   "cells_filled_pct": 100 * plug.mean() / free_cells(30),
                   "after_half_share_pct": 100 * (plug - half).sum() / plug.sum(),
                   "inner_half_area_pct_formula": 25.0,
                   "after_half_inside_15_pct": 100 * (late & (d <= 15)).sum() / late.sum()}
    rows = [{"name": "main", "size": 30, "stick": 1.0, "slant": 0, **one(half, plug)}]
    for name, k in (("size15", {"size": 15}), ("size20", {"size": 20}), ("size40", {"size": 40}), ("stick10", {"stick": .1}),
                    ("stick3", {"stick": .03}), ("slant", {"slant": True})):
        a, b, _ = hollow(grow(SEED, start="ring", grains=1800, **k), k.get("size", 30))
        rows.append({"name": name, "size": k.get("size", 30), "stick": k.get("stick", 1.0), "slant": int(k.get("slant", False)), **one(a, b)})
        print(name, round(time.time() - t0, 1), flush=True)
    for r in rows:
        r["cells_filled_pct"] = 100 * r["plug"][0] / free_cells(r["size"])
    out["variants"] = {r["name"]: r for r in rows}
    again = []
    for s in REMAKE:
        a, b, _ = hollow(grow(s, start="ring", grains=900), 30)
        again.append({"seed": s, "half": float(a.mean()), "plug": float(b.mean()), "after_half": float((b - a).mean())})
    out["remake"] = {k: [min(r[k] for r in again), max(r[k] for r in again)] for k in ("half", "plug", "after_half")}
    with open(RES / "a3449_main.json", "w", encoding="utf-8") as g:
        json.dump(r4(out), g, ensure_ascii=False, indent=1)
    flat = [{"name": r["name"], "size": r["size"], "stick": r["stick"], "slant": r["slant"],
             **{f"{k}{e}": r[k][i] for k in ("half", "plug", "after_half", "plug_per_half") for i, e in enumerate(("", "_low", "_high"))},
             "cells_filled_pct": r["cells_filled_pct"]} for r in rows]
    write_csv(RES / "variants.csv", flat); write_csv(RES / "remake.csv", again)
    write_csv(DATA / "per_sheet.csv", [{"sheet": i + 1, "half": int(a), "plug": int(b)} for i, (a, b) in enumerate(zip(half, plug))])

    # 図1：1枚目の、半分になったときとふさがったとき
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.1))
    gy, gx = np.mgrid[-33:34, -33:34]; wall = gy ** 2 + gx ** 2 >= 900; ang = np.linspace(0, 2 * np.pi, 400)
    for ax, n, name in ((axes[0], half[0], "空いた真ん中の半径が半分"), (axes[1], plug[0], "出口がふさがる")):
        cells(ax, gx[wall], gy[wall], INK); cells(ax, f["x"][0, :n], f["y"][0, :n], BROWN)
        ax.plot(15 * np.cos(ang), 15 * np.sin(ang), color=INK, ls=":", lw=1.4)
        ax.plot(0, 0, "o", color=INK, mfc="none", ms=11, mew=1.4)
        ax.set_xlim(-33.5, 33.5); ax.set_ylim(-33.5, 33.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.spines[:].set_visible(False); ax.set_title(f"{name}：{n}個目", fontsize=12)
    fig.legend(handles=[Patch(color=INK, label="始めの円（半径30マス以上）"), Patch(color=BROWN, label="くっついた粒"),
                        Line2D([], [], color=INK, ls=":", label="半分の円（半径15マス）"),
                        Line2D([], [], color=INK, marker="o", mfc="none", ls="", ms=9, label="粒を出す真ん中（丸の中）")],
               loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"円の内側へ育てた1枚目の模様（200枚の平均は{show(half.mean(), 1)}個目と{show(plug.mean(), 1)}個目）", y=0.99)
    save(fig, "a3449_sample.png", SRC)

    # 図2：200枚の散らばり
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, sharey=True)
    bins = np.arange(140, 541, 20)
    for ax, v, name in ((axes[0], half, "空いた真ん中の半径が半分になる粒"), (axes[1], plug, "出口がふさがる粒")):
        ax.hist(v, bins=bins, color=BROWN, edgecolor="white", label="模様の枚数")
        ax.axvline(v.mean(), color=INK, lw=1.2, label="200枚の平均")
        ax.set_title(f"{name}：平均{show(v.mean(), 1)}個目（{v.min()}〜{v.max()}個目）", fontsize=11.5); ax.set_ylabel("枚数（200枚のうち）")
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[1].set_xlabel("くっついた順の何個目か"); fig.tight_layout()
    save(fig, "a3449_spread.png", SRC)

    # 図3：円の半径
    v = out["variants"]; names = ["size15", "size20", "main", "size40"]
    fig, ax = plt.subplots(figsize=(8, 4.4)); at = np.arange(4)
    bars(ax, at - .2, [v[n]["half"] for n in names], ["white"] * 4, [BROWN] * 4, width=.38)
    bars(ax, at + .2, [v[n]["plug"] for n in names], [BROWN] * 4, width=.38)
    ax.set_xticks(at, [f"半径{v[n]['size']}マス" + ("\n（主な場）" if n == "main" else "") for n in names]); ax.set_ylim(0, 720)
    ax.set_ylabel("くっついた順の何個目か（200枚の平均）")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=BROWN, label="空いた真ん中の半径が半分"), Patch(color=BROWN, label="出口がふさがる"),
                       Line2D([], [], color=INK, lw=1, label="95%の幅")], frameon=False, fontsize=9, loc="upper left")
    ax.set_title("何個目かは、始めの円の大きさで大きく変わる")
    save(fig, "a3449_by_size.png", SRC)

    # 図4：くっつく決まり
    names = ["main", "stick10", "stick3", "slant"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, k, name in ((axes[0], "half", "空いた真ん中の半径が半分"), (axes[1], "plug", "出口がふさがる")):
        bars(ax, np.arange(4), [v[n][k] for n in names], [BROWN, ORANGE, "white", GREEN], [BROWN, ORANGE, ORANGE, GREEN], [None, None, "xx", None])
        ax.set_xticks(np.arange(4), ["100%\n上下左右", "10%\n上下左右", "3%\n上下左右", "100%\n斜めも"]); ax.set_title(name, fontsize=12); ax.set_ylim(0, 1400)
    axes[0].set_ylabel("くっついた順の何個目か（200枚の平均）")
    fig.supxlabel("くっつく割合と、くっつく隣（細い線は95%の幅）", fontsize=10.5); fig.tight_layout()
    fig.legend(handles=[Patch(color=BROWN, label="主な決まり"), Patch(color=ORANGE, label="割合10%"),
                        Patch(facecolor="white", edgecolor=ORANGE, hatch="xx", label="割合3%"), Patch(color=GREEN, label="斜めの隣も")],
               loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.06))
    save(fig, "a3449_by_rule.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
