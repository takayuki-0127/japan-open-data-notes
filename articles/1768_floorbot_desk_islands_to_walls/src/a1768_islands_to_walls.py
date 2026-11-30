"""1768 机の島を壁ぎわに寄せて床の真ん中を空けると、60分で掃けた割合はどれだけ変わるのか？（自動の床掃除）

企画81の共通の場（場の種1761）。置き方A＝共通の場の島6つ、置き方B＝下の島を y=0、上の島を y=79 に寄せる（x はそのまま）。
場面の乱数は記事番号1768の生成器を、置き方ごとに作り直して使う（同じ乱数の列を当てる）。
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import (save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, W, H, TICKS_PER_MIN, ISLANDS,
                    make_field, make_floor, placeable_of, reach_from_dock, cross_of, walk_random,
                    run_field_check, quantile, r)

SEED = 1768
REPS = 200
SRC = "出典：架空の事務所の床と機械の動き（作成者が置いた値。共通の場は乱数 seed 1761、場面は seed 1768）"
LAYOUTS = {
    "A": ISLANDS,
    "B": [(x, 0 if y == 20 else 79) for x, y in ISLANDS],
    "B_low_only": [(x, 0 if y == 20 else y) for x, y in ISLANDS],
    "B_up_only": [(x, 79 if y == 60 else y) for x, y in ISLANDS],
}
NAMES = {"A": "置き方A（共通の場）", "B": "置き方B（壁ぎわに寄せる）",
         "B_low_only": "下の島だけ寄せる", "B_up_only": "上の島だけ寄せる"}


def near_mask(obst, k):
    pad = np.ones((W + 2 * k, H + 2 * k), bool)
    pad[k:k + W, k:k + H] = obst
    out = np.zeros((W, H), bool)
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            out |= pad[k + dx:k + dx + W, k + dy:k + dy + H]
    return out


def build(shelf_x, islands):
    block, shelf, leg = make_floor(shelf_x, islands)
    P = placeable_of(block)
    hops = reach_from_dock(P)
    reach = hops >= 0
    sw = cross_of(reach) & ~block
    return {"block": block, "leg": leg, "P": P, "sweepable": sw, "hops": hops,
            "n_sweep": int(sw.sum()), "n_free": int((~block).sum()), "unreach": int((~block).sum() - sw.sum()),
            "max_hops": int(hops.max()), "near2": near_mask(block, 2) & sw}


def run(fl, minutes, seed):
    rng = np.random.default_rng(seed)
    S = fl["n_sweep"]
    per = []
    freq60 = np.zeros((W, H), np.int32)
    for _ in range(REPS):
        cov, counts, _ = walk_random(rng, fl["P"], minutes * TICKS_PER_MIN, snaps=(60 * TICKS_PER_MIN,))
        per.append(counts)
        snap = np.frombuffer(walk_random.snap[60 * TICKS_PER_MIN], np.uint8).reshape(W, H).astype(bool)
        freq60 += snap & fl["sweepable"]
    return np.array(per) / S * 100, freq60


def stats(v):
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "q50": float(quantile(v, 0.5)),
            "q10": float(quantile(v, 0.1)), "q90": float(quantile(v, 0.9)), "min": float(v.min()), "max": float(v.max())}


def main():
    t0 = time.time()
    f = make_field()
    fc = run_field_check(f)
    fl = {k: build(f["shelf_x"], v) for k, v in LAYOUTS.items()}
    out = {"field_check": fc, "settings": {"scene_seed": SEED, "field_seed": 1761, "reps": REPS,
                                           "layouts": {k: v for k, v in LAYOUTS.items()}}}
    out["layout_cells"] = {k: {"sweepable": v["n_sweep"], "free": v["n_free"], "unreachable": v["unreach"],
                               "max_hops": v["max_hops"], "near2_cells": int(v["near2"].sum()),
                               "open_cells": int((v["sweepable"] & ~v["near2"]).sum()),
                               "near2_share_pct": float(v["near2"].sum() / v["n_sweep"] * 100)} for k, v in fl.items()}
    cov, freq = {}, {}
    for k in ("A", "B"):
        cov[k], freq[k] = run(fl[k], 120, SEED)
    for k in ("B_low_only", "B_up_only"):      # A・B と同じく1回を120分回して60分で読む（同じ乱数の列をそろえる。レビューで直した）
        cov[k], freq[k] = run(fl[k], 120, SEED)
    res_t = {}
    rows = []
    for k in LAYOUTS:
        mins = (15, 30, 60, 120) if k in ("A", "B") else (15, 30, 60)
        res_t[k] = {str(m): stats(cov[k][:, m - 1]) for m in mins}
        p = freq[k] / REPS
        sw, n2 = fl[k]["sweepable"], fl[k]["near2"]
        res_t[k]["zone60"] = {"near2_mean_pct": float(p[n2].mean() * 100), "open_mean_pct": float(p[sw & ~n2].mean() * 100)}
        for m in mins:
            rows.append({"layout": k, "minutes": m, **{kk: vv for kk, vv in res_t[k][str(m)].items()}})
    out["coverage"] = res_t
    diff = {}
    for k in ("B", "B_low_only", "B_up_only"):
        diff[k] = {}
        for m in ((15, 30, 60, 120) if k == "B" else (15, 30, 60)):
            a, b = cov["A"][:, m - 1], cov[k][:, m - 1]
            d = b.mean() - a.mean()
            se = float(np.sqrt(a.var(ddof=1) / REPS + b.var(ddof=1) / REPS))
            diff[k][str(m)] = {"diff_pt": float(d), "two_se_pt": 2 * se}
    out["diff_vs_A"] = diff
    # 掃いたマスの数（割合でなくマスの数）で比べる
    out["swept_cells_60"] = {k: float(cov[k][:, 59].mean() / 100 * fl[k]["n_sweep"]) for k in LAYOUTS}
    pd.DataFrame(rows).to_csv(RES / "coverage_by_layout.csv", index=False)
    pd.DataFrame([{"layout": k, "minutes": int(m), **v} for k in diff for m, v in diff[k].items()]).to_csv(RES / "diff_vs_A.csv", index=False)
    per = []
    for k in ("A", "B"):
        for i in range(REPS):
            per.append({"layout": k, "rep": i + 1, **{f"cov_{m}min_pct": cov[k][i, m - 1] for m in (15, 30, 60, 120)}})
    pd.DataFrame(per).to_csv(DATA / "reps_A_B.csv", index=False, float_format="%.6f")

    # 図1：床の地図（置き方A・B、60分でマスが掃けた回の割合）
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 8.6))
    for ax, k in zip(axes, ("A", "B")):
        img = np.full((W, H), np.nan)
        sw = fl[k]["sweepable"]
        img[sw] = freq[k][sw] / REPS * 100
        im = ax.imshow(img.T, origin="lower", cmap="Blues", vmin=0, vmax=100, interpolation="nearest",
                       extent=(-0.5, W - 0.5, -0.5, H - 0.5))
        bl = np.ma.masked_where(~fl[k]["block"], np.ones((W, H)))
        ax.imshow(bl.T, origin="lower", cmap=ListedColormap([ORANGE]), interpolation="nearest",
                  extent=(-0.5, W - 0.5, -0.5, H - 0.5))
        for (x, y) in LAYOUTS[k]:
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 16, 16, fill=False, ec=ORANGE, lw=1))
        ax.plot([5], [5], marker="*", color=INK, ms=10)
        ax.set_title(f"{NAMES[k]}：60分で掃けた回の割合（200回）", fontsize=11)
        ax.set_xlabel("x（マス、10cm）"); ax.set_ylabel("y（マス）")
        fig.colorbar(im, ax=ax, shrink=0.8, label="%")
    fig.tight_layout()
    save(fig, "a1768_maps.png", SRC)

    # 図2：時間ごとの掃けた割合（A・B）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    mins = np.arange(1, 121)
    ax.plot(mins, cov["A"].mean(0), color=GRAY, lw=2, label=NAMES["A"])
    ax.plot(mins, cov["B"].mean(0), color=BLUE, lw=1.5, ls="--", label=NAMES["B"])
    ax.set_ylim(0, 100); ax.set_xlim(0, 120)
    ax.set_xlabel("回った時間（分）"); ax.set_ylabel("掃けた割合（%、200回の平均）")
    ax.set_title("島を寄せても、掃けた割合の線はほぼ重なる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1768_curve.png", SRC)

    # 図3：60分の掃けた割合（4つの置き方、棒は0から）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ks = list(LAYOUTS)
    vals = [res_t[k]["60"]["mean"] for k in ks]
    bars = ax.bar([NAMES[k].replace("（", "\n（") for k in ks], vals, color=[GRAY, BLUE, LIGHT, LIGHT])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{r(v, 2):.2f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel("60分で掃けた割合（%、200回の平均）")
    ax.set_title("机の島の置き方と60分で掃けた割合")
    ax.tick_params(axis="x", labelsize=9)
    save(fig, "a1768_bars60.png", SRC)

    run_sec = round(time.time() - t0, 1)
    with open(RES / "a1768_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(out["layout_cells"], ensure_ascii=False))
    for k in LAYOUTS:
        print(k, {m: round(v["mean"], 3) for m, v in res_t[k].items() if m != "zone60"}, res_t[k]["zone60"])
    print(json.dumps(diff, ensure_ascii=False))
    print(out["swept_cells_60"], fc["match"], run_sec)


if __name__ == "__main__":
    main()
