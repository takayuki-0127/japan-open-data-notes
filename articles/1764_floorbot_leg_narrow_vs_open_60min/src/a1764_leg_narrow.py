"""1764 机の脚のまわりの細い所は、広い所と比べて、60分で掃けた割合がどれだけ低いのか？（自動の床掃除）
企画81の共通の場（種1761）＋場面の種1764。"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, run_field_check, walk_random, quantile, r, save, legs_of, ISLANDS, W, H,
                    TICKS_PER_MIN, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

T0 = time.time()
SEED = 1764
RUNS = 200
SRC = "出典：作成者が置いた架空の事務所の床（企画81の共通の場 seed 1761、場面 seed 1764）"

f = make_field()
fc = run_field_check(f)
assert fc["match"], fc
sweep = f["sweepable"]
S = int(sweep.sum())

# ---- 距離（縦横の差の大きいほう） ----
xx, yy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
legs = legs_of(ISLANDS)
d_leg = np.full((W, H), 10 ** 6, dtype=np.int64)
for lx, ly in legs:
    d_leg = np.minimum(d_leg, np.maximum(np.abs(xx - lx), np.abs(yy - ly)))
d_out = np.minimum.reduce([xx + 1, W - xx, yy + 1, H - yy])      # 床の外（x＝−1・200、y＝−1・100）まで
sx, sy = np.nonzero(f["shelf"])
d_shelf = np.full((W, H), 10 ** 6, dtype=np.int64)
for a, b in zip(sx, sy):
    d_shelf = np.minimum(d_shelf, np.maximum(np.abs(xx - a), np.abs(yy - b)))
d_wall = np.minimum(d_out, d_shelf)            # 床の外・棚まで
d_any = np.minimum(d_wall, d_leg)              # 床の外・棚・脚まで

narrow = sweep & (d_leg <= 2)
wide = sweep & (d_any >= 6)
assert int(narrow.sum()) == 912 and int(wide.sum()) == 13263, (narrow.sum(), wide.sum())

# 掃けるマスごとに、十字でそのマスを掃ける中心（充電台から届く中心）の数
reach = f["reach"]
ncen = reach.astype(np.int64).copy()
ncen[1:, :] += reach[:-1, :]
ncen[:-1, :] += reach[1:, :]
ncen[:, 1:] += reach[:, :-1]
ncen[:, :-1] += reach[:, 1:]

# ---- 本文：種1764で200回、60分 ----
rng = np.random.default_rng(SEED)
T60 = 60 * TICKS_PER_MIN
hit = np.zeros((W, H), dtype=np.int64)
run_narrow, run_wide, run_all = [], [], []
for i in range(RUNS):
    cov, counts, _ = walk_random(rng, f["P"], T60)
    c = np.frombuffer(bytes(cov), dtype=np.uint8).reshape(W, H).astype(bool)
    hit += c
    run_narrow.append(c[narrow].mean()); run_wide.append(c[wide].mean()); run_all.append(counts[-1] / S)
rate = hit / RUNS
run_narrow, run_wide, run_all = map(np.array, (run_narrow, run_wide, run_all))


def grp(mask, rt=rate):
    return float(rt[mask].mean())


main = {"narrow_cells": int(narrow.sum()), "wide_cells": int(wide.sum()),
        "narrow_rate_pct": grp(narrow) * 100, "wide_rate_pct": grp(wide) * 100,
        "all_rate_pct": float(run_all.mean() * 100),
        "gap_points": (grp(wide) - grp(narrow)) * 100, "ratio_narrow_over_wide": grp(narrow) / grp(wide),
        "runs_narrow_q10_q50_q90_pct": [float(quantile(run_narrow, q) * 100) for q in (0.1, 0.5, 0.9)],
        "runs_wide_q10_q50_q90_pct": [float(quantile(run_wide, q) * 100) for q in (0.1, 0.5, 0.9)],
        "runs_narrow_below_wide": int((run_narrow < run_wide).sum()),
        "runs_gap_q10_q50_q90_points": [float(quantile((run_wide - run_narrow) * 100, q)) for q in (0.1, 0.5, 0.9)],
        "runs_gap_sd_points_ddof1": float(np.std((run_wide - run_narrow) * 100, ddof=1))}

# 細い所の中を、脚からの距離で分ける（1・2）。広い所は中心5つでいつも掃ける
by_d_narrow = []
for d in (1, 2):
    m = narrow & (d_leg == d)
    by_d_narrow.append({"d_leg": d, "cells": int(m.sum()), "rate_pct": grp(m) * 100,
                        "centers_mean": float(ncen[m].mean())})
centers = {"narrow_centers_mean": float(ncen[narrow].mean()), "wide_centers_mean": float(ncen[wide].mean())}
by_centers = []
for k in range(1, 6):
    m = sweep & (ncen == k)
    if m.sum():
        by_centers.append({"centers": k, "cells": int(m.sum()), "narrow_cells": int((m & narrow).sum()),
                           "rate_pct": grp(m) * 100})

# 脚からの距離ごとの掃けた割合（床の外・棚から6マス以上のマスだけ。壁ぎわの分を混ぜない）
profile = []
for d in range(1, 16):
    m = sweep & (d_leg == d) & (d_wall >= 6)
    if m.sum():
        profile.append({"d_leg": d, "cells": int(m.sum()), "rate_pct": grp(m) * 100})

# 島の中（机の下：島の16×16）と外
under = np.zeros((W, H), dtype=bool)
for lx, ly in ISLANDS:
    under[lx:lx + 16, ly:ly + 16] = True
island_split = {"under_desk_not_narrow": {"cells": int((sweep & under & ~narrow).sum()),
                                          "rate_pct": grp(sweep & under & ~narrow) * 100},
                "wall_or_shelf_within2_not_narrow": {"cells": int((sweep & (d_wall <= 2) & ~narrow).sum()),
                                                     "rate_pct": grp(sweep & (d_wall <= 2) & ~narrow) * 100}}

# ---- 確かめ1：細い所・広い所の物差しを変える（同じ200回） ----
sens = []
for a in (1, 2, 3):
    for b in (4, 6, 8):
        mn = sweep & (d_leg <= a); mw = sweep & (d_any >= b)
        sens.append({"narrow_within": a, "wide_from": b, "narrow_cells": int(mn.sum()), "wide_cells": int(mw.sum()),
                     "narrow_pct": grp(mn) * 100, "wide_pct": grp(mw) * 100,
                     "gap_points": (grp(mw) - grp(mn)) * 100, "ratio": grp(mn) / grp(mw)})

# ---- 確かめ2：回る時間（種1764の生成器を作り直し、200回を120分ずつ回して30・60・120分で読む） ----
rng2 = np.random.default_rng(SEED)
snaps = [30 * TICKS_PER_MIN, 60 * TICKS_PER_MIN, 120 * TICKS_PER_MIN]
hit_t = {s: np.zeros((W, H), dtype=np.int64) for s in snaps}
for i in range(RUNS):
    walk_random(rng2, f["P"], 120 * TICKS_PER_MIN, minute_counts=False, snaps=snaps)
    for s in snaps:
        hit_t[s] += np.frombuffer(walk_random.snap[s], dtype=np.uint8).reshape(W, H)
by_time = []
for s in snaps:
    rt = hit_t[s] / RUNS
    by_time.append({"minutes": s // TICKS_PER_MIN, "narrow_pct": grp(narrow, rt) * 100, "wide_pct": grp(wide, rt) * 100,
                    "gap_points": (grp(wide, rt) - grp(narrow, rt)) * 100, "ratio": grp(narrow, rt) / grp(wide, rt),
                    "narrow_d1_pct": grp(narrow & (d_leg == 1), rt) * 100})

out = {"field_check": fc, "seed_field": 1761, "seed_scene": SEED, "runs": RUNS, "minutes": 60,
       "main": main, "narrow_by_leg_distance": by_d_narrow, "centers": centers, "by_centers": by_centers,
       "profile_far_from_walls": profile, "other_areas": island_split,
       "sensitivity_thresholds": sens, "sensitivity_time_regen": by_time}

# 丸めた値（本文用）
rounded = {"narrow_pct": r(main["narrow_rate_pct"], 2), "wide_pct": r(main["wide_rate_pct"], 2),
           "all_pct": r(main["all_rate_pct"], 2), "gap_points": r(main["gap_points"], 2),
           "ratio": r(main["ratio_narrow_over_wide"], 3),
           "d1_pct": r(by_d_narrow[0]["rate_pct"], 2), "d2_pct": r(by_d_narrow[1]["rate_pct"], 2),
           "sens_gap_range": [r(min(s["gap_points"] for s in sens), 2), r(max(s["gap_points"] for s in sens), 2)],
           "sens_ratio_range": [r(min(s["ratio"] for s in sens), 3), r(max(s["ratio"] for s in sens), 3)]}
out["rounded"] = rounded
(RES / "a1764_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

with open(RES / "profile_by_leg_distance.csv", "w", encoding="utf-8") as fh:
    fh.write("d_leg,cells,rate_pct\n")
    for p in profile:
        fh.write(f"{p['d_leg']},{p['cells']},{p['rate_pct']!r}\n")
with open(RES / "sensitivity_thresholds.csv", "w", encoding="utf-8") as fh:
    fh.write("narrow_within,wide_from,narrow_cells,wide_cells,narrow_pct,wide_pct,gap_points,ratio\n")
    for s in sens:
        fh.write(",".join(repr(s[k]) for k in ("narrow_within", "wide_from", "narrow_cells", "wide_cells",
                                                "narrow_pct", "wide_pct", "gap_points", "ratio")) + "\n")
with open(RES / "runs_narrow_wide.csv", "w", encoding="utf-8") as fh:
    fh.write("run,narrow_pct,wide_pct,all_pct\n")
    for i in range(RUNS):
        fh.write(f"{i + 1},{run_narrow[i] * 100!r},{run_wide[i] * 100!r},{run_all[i] * 100!r}\n")
# data：マスごとの値（掃けるマスだけ）
with open(DATA / "cells_rate_60min.csv", "w", encoding="utf-8") as fh:
    fh.write("x,y,d_leg,d_wall_shelf,narrow,wide,centers,rate_60min\n")
    for x, y in zip(*np.nonzero(sweep)):
        fh.write(f"{x},{y},{d_leg[x, y]},{d_wall[x, y]},{int(narrow[x, y])},{int(wide[x, y])},{ncen[x, y]},{rate[x, y]!r}\n")

# ---- 図1：細い所と広い所（棒、0から） ----
fig, ax = plt.subplots(figsize=(7.2, 4.2))
labels = ["細い所\n（脚から2マス以内）", "　うち脚の隣\n（1マス）", "　うち2マス", "広い所\n（壁・棚・脚から6マス以上）", "掃けるマス全体"]
vals = [main["narrow_rate_pct"], by_d_narrow[0]["rate_pct"], by_d_narrow[1]["rate_pct"], main["wide_rate_pct"],
        main["all_rate_pct"]]
cols = [ORANGE, "#f2a07f", "#f2a07f", BLUE, GRAY]
bars = ax.bar(range(5), vals, color=cols, width=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{r(v, 2):.2f}%", ha="center", va="bottom", fontsize=10)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 100); ax.set_ylabel("60分で掃けた割合（200回の平均, %）")
ax.set_title("60分で掃けた割合：脚のまわりの細い所と広い所")
save(fig, "a1764_narrow_vs_wide.png", SRC)

# ---- 図2：脚からの距離ごと ----
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ds = [p["d_leg"] for p in profile]; vs = [p["rate_pct"] for p in profile]
ax.plot(ds, vs, "o-", color=BLUE)
for d, v in zip(ds[:4], vs[:4]):
    ax.text(d + 0.2, v - 6.0, f"{r(v, 2):.2f}%", fontsize=9, color=INK)
ax.axhline(main["wide_rate_pct"], color=GRAY, ls="--", lw=1)
ax.text(15, main["wide_rate_pct"] + 3.5, f"広い所 {r(main['wide_rate_pct'], 2):.2f}%", ha="right", fontsize=9, color=GRAY)
ax.set_ylim(0, 100); ax.set_xlim(0.5, 15.5)
ax.set_xlabel("いちばん近い脚からの距離（縦横の差の大きいほう, マス）")
ax.set_ylabel("60分で掃けた割合（%）")
ax.set_title("脚からの距離ごとの掃けた割合（壁・棚から6マス以上のマス）")
save(fig, "a1764_by_leg_distance.png", SRC)

# ---- 図3：島1のまわりのマスごとの掃けた割合 ----
lx, ly = ISLANDS[0]
x0, x1, y0, y1 = lx - 5, lx + 21, ly - 5, ly + 21
sub = np.where(sweep[x0:x1, y0:y1], rate[x0:x1, y0:y1] * 100, np.nan)
fig, ax = plt.subplots(figsize=(6.4, 5.6))
im = ax.imshow(sub.T, origin="lower", extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5), cmap="Blues", vmin=0, vmax=100)
for a, b in legs:
    if x0 <= a < x1 and y0 <= b < y1:
        ax.add_patch(Rectangle((a - 0.5, b - 0.5), 1, 1, color=INK))
ax.add_patch(Rectangle((lx - 0.5, ly - 0.5), 16, 16, fill=False, ec=ORANGE, lw=1.2, ls="--"))
cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("60分で掃けた割合（%）")
ax.set_xlabel("x（マス）"); ax.set_ylabel("y（マス）")
ax.set_title("島1のまわり：マスごとの掃けた割合\n（黒は脚、破線は机の島）", fontsize=12)
save(fig, "a1764_island_map.png", SRC)

print(json.dumps(rounded, ensure_ascii=False))
print(json.dumps(main, ensure_ascii=False, default=float))
print(by_d_narrow, centers, by_centers, island_split, by_time, sep="\n")
print("sec", round(time.time() - T0, 1))
