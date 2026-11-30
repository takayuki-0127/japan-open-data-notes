"""1769 棚を壁から20cm離して置くと、丸い機械が届かない所はどれだけ増え、床の何%になるのか？（自動の床掃除）

企画81の共通の場（場の種1761）。棚の y を壁ぎわ（95〜99）から g マス下げる（g＝0・1・2・3）。
届かないマスは乱数を使わずに数える。確かめに、60分の掃けた割合を場面の種1769で200回（置き方ごとに生成器を作り直す）。
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import (save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, W, H, TICKS_PER_MIN, ISLANDS, SHELF_W,
                    make_field, make_floor, placeable_of, reach_from_dock, cross_of, walk_random,
                    run_field_check, quantile, r)

SEED = 1769
REPS = 200
GAPS = (0, 1, 2, 3)
FLOOR_ALL = W * H
SRC = "出典：架空の事務所の床と機械の動き（作成者が置いた値。共通の場は乱数 seed 1761、場面は seed 1769）"


def build(shelf_x, g):
    y0, y1 = 95 - g, 99 - g
    block, shelf, leg = make_floor(shelf_x, ISLANDS, shelf_y=(y0, y1))
    P = placeable_of(block)
    hops = reach_from_dock(P)
    reach = hops >= 0
    sw = cross_of(reach) & ~block
    free = ~block
    unr = free & ~sw
    behind = np.zeros((W, H), bool)       # 棚と上の壁の間（棚の x の範囲で、棚より上）
    for x0 in shelf_x:
        behind[x0:x0 + SHELF_W, y1 + 1:] = True
    behind &= free
    # 届かないマスの場所の分け方：棚の裏・部屋の四隅の1マス・それ以外（棚の横の壁ぎわと角）
    corner = np.zeros((W, H), bool)
    for cx, cy in ((0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)):
        corner[cx, cy] = True
    return {"g": g, "y0": y0, "y1": y1, "block": block, "P": P, "sweepable": sw, "unr": unr, "behind": behind,
            "n_sweep": int(sw.sum()), "n_free": int(free.sum()), "n_unr": int(unr.sum()),
            "unr_behind": int((unr & behind).sum()), "unr_corners4": int((unr & corner & ~behind).sum()),
            "unr_shelf_side": int((unr & ~corner & ~behind).sum()), "behind_cells": int(behind.sum()),
            "behind_sweepable": int((behind & sw).sum()), "max_hops": int(hops.max()),
            "reach_centers": int(reach.sum())}


def main():
    t0 = time.time()
    f = make_field()
    fc = run_field_check(f)
    fl = {g: build(f["shelf_x"], g) for g in GAPS}
    out = {"field_check": fc, "settings": {"scene_seed": SEED, "field_seed": 1761, "reps": REPS, "gaps_cells": list(GAPS),
                                           "floor_all_cells": FLOOR_ALL, "shelf_x": f["shelf_x"]}}
    rows = []
    for g in GAPS:
        b = fl[g]
        rows.append({"gap_cells": g, "gap_cm": g * 10, "shelf_y": f"{b['y0']}-{b['y1']}", "free_cells": b["n_free"],
                     "sweepable": b["n_sweep"], "unreachable": b["n_unr"],
                     "unreachable_pct_of_floor20000": b["n_unr"] / FLOOR_ALL * 100,
                     "unreachable_pct_of_free": b["n_unr"] / b["n_free"] * 100,
                     "unreachable_behind_shelves": b["unr_behind"], "unreachable_room_corner_cells": b["unr_corners4"],
                     "unreachable_beside_shelves": b["unr_shelf_side"],
                     "behind_cells": b["behind_cells"], "behind_sweepable": b["behind_sweepable"],
                     "reach_centers": b["reach_centers"], "max_hops": b["max_hops"]})
    out["unreachable"] = rows
    # 確かめ：60分の掃けた割合（棚の裏が掃けるマスになる g=3 では、その帯がどれだけ掃けるかも）
    cov = {}
    for g in GAPS:
        b = fl[g]
        rng = np.random.default_rng(SEED)
        per, beh, freq = [], [], np.zeros((W, H), np.int32)
        for _ in range(REPS):
            c, counts, _ = walk_random(rng, b["P"], 60 * TICKS_PER_MIN, minute_counts=True)
            cm = np.frombuffer(bytes(c), np.uint8).reshape(W, H).astype(bool) & b["sweepable"]
            freq += cm
            per.append(cm.sum() / b["n_sweep"] * 100)
            if b["behind_sweepable"]:
                beh.append((cm & b["behind"]).sum() / b["behind_sweepable"] * 100)
        per = np.array(per)
        cov[g] = {"mean": float(per.mean()), "sd": float(per.std(ddof=1)), "q50": float(quantile(per, 0.5)),
                  "q10": float(quantile(per, 0.1)), "swept_cells_mean": float(per.mean() / 100 * b["n_sweep"]),
                  "swept_pct_of_free": float(per.mean() / 100 * b["n_sweep"] / b["n_free"] * 100)}
        if beh:
            beh = np.array(beh)
            cov[g]["behind_mean_pct"] = float(beh.mean())
            cov[g]["behind_q50_pct"] = float(quantile(beh, 0.5))
            cov[g]["behind_reps_zero_pct"] = float((beh == 0).mean() * 100)
        b["freq"] = freq
    out["coverage60"] = cov
    pd.DataFrame(rows).to_csv(RES / "unreachable_by_gap.csv", index=False)
    pd.DataFrame([{"gap_cells": g, **v} for g, v in cov.items()]).to_csv(RES / "coverage60_by_gap.csv", index=False)
    # 届かないマスの一覧
    ur = []
    for g in GAPS:
        xs, ys = np.nonzero(fl[g]["unr"])
        for x, y in zip(xs, ys):
            ur.append({"gap_cells": g, "x": int(x), "y": int(y), "behind_shelf": int(fl[g]["behind"][x, y])})
    pd.DataFrame(ur).to_csv(DATA / "unreachable_cells.csv", index=False)

    # 図1：届かないマスの数（棒、0から）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labs = [f"{g * 10}cm" + ("\n（壁ぎわ・共通の場）" if g == 0 else "") for g in GAPS]
    vals = [fl[g]["n_unr"] for g in GAPS]
    bars = ax.bar(labs, vals, color=[GRAY, LIGHT, BLUE, LIGHT])
    for b_, g, v in zip(bars, GAPS, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 3, f"{v:,}マス\n（{r(v / FLOOR_ALL * 100, 2):.2f}%）",
                ha="center", fontsize=9.5)
    ax.set_ylim(0, max(vals) * 1.35)
    ax.set_xlabel("棚と上の壁のすき間")
    ax.set_ylabel("機械が届かないマスの数")
    ax.set_title("棚を壁から離すと、届かないマス（%は床20,000マスに対して）")
    save(fig, "a1769_unreachable_by_gap.png", SRC, y=-0.07)

    # 図2：上の壁ぎわの拡大図（すき間0・2・3マス）
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 6.4), sharex=True)
    cmap = ListedColormap(["white", INK, ORANGE, LIGHT])
    for ax, g in zip(axes, (0, 2, 3)):
        b = fl[g]
        img = np.zeros((W, H))
        img[b["block"]] = 1
        img[b["unr"]] = 2
        if g == 3:
            img[b["behind"] & b["sweepable"]] = 3
        ax.imshow(img[:, 84:].T, origin="lower", cmap=cmap, vmin=0, vmax=3, interpolation="nearest",
                  extent=(-0.5, W - 0.5, 83.5, H - 0.5), aspect="auto")
        ax.set_title(f"すき間{g * 10}cm：黒＝棚、橙＝届かないマス（{b['n_unr']}マス）"
                     + ("、水色＝棚の裏の届くマス" if g == 3 else ""), fontsize=10)
        ax.set_ylabel("y")
    axes[-1].set_xlabel("x（マス、10cm）")
    fig.tight_layout()
    save(fig, "a1769_top_wall_zoom.png", SRC)

    # 図3：60分で掃けた割合（棒、0から）と、30cm のときの棚の裏
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    vals = [cov[g]["mean"] for g in GAPS]
    labs2 = [f"{g * 10}cm" for g in GAPS] + ["30cm の\n棚の裏の帯"]
    vals2 = vals + [cov[3].get("behind_mean_pct", 0.0)]
    bars = ax.bar(labs2, vals2, color=[GRAY, LIGHT, BLUE, LIGHT, ORANGE])
    for b_, v in zip(bars, vals2):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{r(v, 2):.2f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("60分で掃けた割合（%、200回の平均）")
    ax.set_xlabel("棚と上の壁のすき間")
    ax.set_title("床全体の掃けた割合はほぼ変わらず、30cm の棚の裏はあまり掃けない")
    save(fig, "a1769_coverage60.png", SRC, y=-0.07)

    run_sec = round(time.time() - t0, 1)
    with open(RES / "a1769_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1, default=float)
    for row in rows:
        print(row)
    print(json.dumps(cov, ensure_ascii=False))
    print(fc["match"], run_sec)


if __name__ == "__main__":
    main()
