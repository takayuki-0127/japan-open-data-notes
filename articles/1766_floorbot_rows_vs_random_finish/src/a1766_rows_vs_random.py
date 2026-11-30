"""1766 決まった列を往復する動き方と、でたらめに跳ね返る動き方は、終わるまでの時間と掃き残しでどちらがよいのか？（自動の床掃除）
企画81の共通の場（種1761）＋場面の種1766（でたらめの動き方だけで使う）。"""
import json, time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import (make_field, run_field_check, walk_random, walk_rows, make_floor, placeable_of, reach_from_dock,
                    cross_of, quantile, r, save, W, H, TICKS_PER_MIN, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

T0 = time.time()
SEED = 1766
RUNS = 200
SRC = "出典：作成者が置いた架空の事務所の床（企画81の共通の場 seed 1761、場面 seed 1766）"
T60 = 60 * TICKS_PER_MIN

f = make_field()
fc = run_field_check(f)
assert fc["match"], fc
P, sweep, block = f["P"], f["sweepable"], f["block"]
S = int(sweep.sum())


def as_grid(cov):
    return np.frombuffer(bytes(cov), dtype=np.uint8).reshape(W, H).astype(bool)


def largest_patch(left):
    """掃き残し（真偽の配列）の、上下左右でつながったかたまりのうち、いちばん大きいもののマス数と、かたまりの数"""
    seen = np.zeros_like(left)
    best, n = 0, 0
    xs, ys = np.nonzero(left)
    for x0, y0 in zip(xs, ys):
        if seen[x0, y0]:
            continue
        n += 1
        q = deque([(x0, y0)]); seen[x0, y0] = True; size = 0
        while q:
            x, y = q.popleft(); size += 1
            for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= a < W and 0 <= b < H and left[a, b] and not seen[a, b]:
                    seen[a, b] = True; q.append((a, b))
        best = max(best, size)
    return best, n


def floor_variant(with_shelves=True, with_desks=True):
    b, _, _ = make_floor(f["shelf_x"], with_shelves=with_shelves, with_desks=with_desks)
    Pv = placeable_of(b)
    sw = cross_of(reach_from_dock(Pv) >= 0) & ~b
    return b, Pv, sw


# ---- 往復（場の床） ----
cov_rows, cnt_rows, end_rows, path_rows = walk_rows(P, T60)
g_rows = as_grid(cov_rows)
left_rows = sweep & ~g_rows
rows_main = {"end_tick": end_rows, "end_min": end_rows / TICKS_PER_MIN, "end_cell": list(path_rows[-1]),
             "pct60": cnt_rows[-1] / S * 100, "left_cells": int(left_rows.sum())}
patch_rows = largest_patch(left_rows)
rows_main["largest_left_patch_cells"], rows_main["left_patches"] = patch_rows
# 掃き残しの場所：島1・島4の左端（x＝40）より右か左か
rows_main["left_share_x_ge_40_pct"] = float(left_rows[40:, :].sum() / left_rows.sum() * 100)
# 最後に通った列（中心の y）と、そこで向きを変えた所の x
turns = []
for i in range(1, len(path_rows) - 1):
    (x0, y0), (x1, y1), (x2, y2) = path_rows[i - 1], path_rows[i], path_rows[i + 1]
    if y1 == y0 and y2 == y1 + 1:
        turns.append((x1, y1))
rows_main["turns"] = len(turns)
rows_main["turn_x_le_60_rows"] = int(sum(1 for x, y in turns if x <= 60))

# ---- でたらめ（種1766で200回、60分。往復が終わった刻みでも読む） ----
rng = np.random.default_rng(SEED)
rand = []
at_end = []
patches = []
n_left = []
for i in range(RUNS):
    cov, counts, _ = walk_random(rng, P, T60, snaps=[end_rows])
    rand.append(counts)
    at_end.append(np.frombuffer(walk_random.snap[end_rows], dtype=np.uint8).sum() / S * 100)
    g = as_grid(cov)
    lf = sweep & ~g
    n_left.append(int(lf.sum()))
    patches.append(largest_patch(lf))
rand = np.array(rand) / S * 100
at_end = np.array(at_end)
reach_rows = []      # 往復の66.19%に初めて届いた分（60分で届かなければ None）
for row in rand:
    hit = np.nonzero(row >= rows_main["pct60"])[0]
    reach_rows.append(int(hit[0] + 1) if hit.size else None)
reached = np.array([x for x in reach_rows if x is not None])
lp = np.array([p[0] for p in patches]); npch = np.array([p[1] for p in patches])
rand_main = {"pct60_mean": float(rand[:, -1].mean()),
             "pct60_q10_q50_q90": [float(quantile(rand[:, -1], q)) for q in (0.1, 0.5, 0.9)],
             "pct60_min": float(rand[:, -1].min()),
             "pct_at_rows_end_mean": float(at_end.mean()),
             "pct_at_rows_end_q10_q50_q90": [float(quantile(at_end, q)) for q in (0.1, 0.5, 0.9)],
             "runs_above_rows_at_rows_end": int(np.sum(at_end > rows_main["pct60"])),
             "runs_above_rows_at_60": int(np.sum(rand[:, -1] > rows_main["pct60"])),
             "reach_rows_pct_runs": int(reached.size),
             "reach_rows_min_mean": float(reached.mean()),
             "reach_rows_min_q10_q50_q90": [int(quantile(reached, q)) for q in (0.1, 0.5, 0.9)],
             "left_cells_mean": float(np.mean(n_left)),
             "largest_left_patch_mean": float(lp.mean()), "largest_left_patch_max": int(lp.max()),
             "largest_left_patch_q50": int(quantile(lp, 0.5)), "left_patches_mean": float(npch.mean())}

# ---- 確かめ：床を変える（往復は乱数なし。でたらめは種1766の生成器を床ごとに作り直して200回） ----
variants = []
for name, ws, wd in (("場の床（棚と机）", True, True), ("棚だけ（机なし）", True, False),
                     ("机だけ（棚なし）", False, True), ("棚も机もない床", False, False)):
    bv, Pv, swv = floor_variant(ws, wd)
    Sv = int(swv.sum())
    cv, cn, en, _ = walk_rows(Pv, T60)
    rows_v = {"floor": name, "sweepable": Sv, "rows_end_tick": en, "rows_end_min": None if en is None else en / TICKS_PER_MIN,
              "rows_pct60": cn[-1] / Sv * 100}
    rg = np.random.default_rng(SEED)
    vals = []
    vals_end = []
    snap = [en] if en is not None else []
    for i in range(RUNS):
        _, counts, _ = walk_random(rg, Pv, T60, snaps=snap)
        vals.append(counts[-1] / Sv * 100)
        if snap:
            vals_end.append(np.frombuffer(walk_random.snap[en], dtype=np.uint8).sum() / Sv * 100)
    vals = np.array(vals)
    rows_v["random_pct60_mean"] = float(vals.mean())
    rows_v["random_pct60_q10"] = float(quantile(vals, 0.1))
    rows_v["random_pct_at_rows_end_mean"] = float(np.mean(vals_end)) if vals_end else None
    variants.append(rows_v)

# 往復で上へ進む数を2マス（列が1マス重なる）にした場合（場の床）
cv2, cn2, en2, _ = walk_rows(P, T60, up=2)
rows_up2 = {"up": 2, "end_tick": en2, "end_min": None if en2 is None else en2 / TICKS_PER_MIN, "pct60": cn2[-1] / S * 100}

out = {"field_check": fc, "seed_field": 1761, "seed_scene": SEED, "runs": RUNS,
       "rows": rows_main, "random": rand_main, "floor_variants": variants, "rows_up2": rows_up2,
       "kbrief_check": {"rows_field_end_tick": 4373, "rows_field_pct": 66.19, "rows_empty_end_tick": 6803,
                        "rows_empty_pct": 99.68,
                        "match": bool(end_rows == 4373 and r(rows_main["pct60"], 2) == 66.19
                                      and variants[3]["rows_end_tick"] == 6803 and r(variants[3]["rows_pct60"], 2) == 99.68)}}
assert out["kbrief_check"]["match"], out["kbrief_check"]
out["rounded"] = {"rows_end_min": r(rows_main["end_min"], 1), "rows_pct": r(rows_main["pct60"], 2),
                  "rand60": r(rand_main["pct60_mean"], 2), "rand_at_end": r(rand_main["pct_at_rows_end_mean"], 2),
                  "reach_min_mean": r(rand_main["reach_rows_min_mean"], 1),
                  "rows_left": rows_main["left_cells"], "rand_left_mean": r(rand_main["left_cells_mean"], 3)}
(RES / "a1766_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

with open(RES / "floor_variants.csv", "w", encoding="utf-8") as fh:
    keys = ["floor", "sweepable", "rows_end_tick", "rows_end_min", "rows_pct60", "random_pct_at_rows_end_mean",
            "random_pct60_mean", "random_pct60_q10"]
    fh.write(",".join(keys) + "\n")
    for v in variants:
        fh.write(",".join("" if v[k] is None else (v[k] if isinstance(v[k], str) else repr(v[k])) for k in keys) + "\n")
with open(RES / "random_runs.csv", "w", encoding="utf-8") as fh:
    fh.write("run,pct_at_rows_end,pct60,reach_rows_min,left_cells,largest_left_patch,left_patches\n")
    for i in range(RUNS):
        fh.write(f"{i + 1},{at_end[i]!r},{rand[i, -1]!r},{'' if reach_rows[i] is None else reach_rows[i]},"
                 f"{n_left[i]},{patches[i][0]},{patches[i][1]}\n")
with open(DATA / "minute_curves.csv", "w", encoding="utf-8") as fh:
    fh.write("minute,rows_pct,random_mean,random_q10,random_q90\n")
    for m in range(1, 61):
        col = rand[:, m - 1]
        fh.write(f"{m},{cnt_rows[m - 1] / S * 100!r},{float(col.mean())!r},{float(quantile(col, 0.1))!r},{float(quantile(col, 0.9))!r}\n")
with open(DATA / "rows_path.csv", "w", encoding="utf-8") as fh:
    fh.write("tick,x,y\n")
    for t, (x, y) in enumerate(path_rows):
        fh.write(f"{t},{x},{y}\n")

# ---- 図1：分ごとの掃けた割合 ----
fig, ax = plt.subplots(figsize=(7.4, 4.3))
mins = np.arange(1, 61)
ax.fill_between(mins, [quantile(rand[:, j], 0.1) for j in range(60)], [quantile(rand[:, j], 0.9) for j in range(60)],
                color=LIGHT, alpha=0.6, label="でたらめの10%点〜90%点")
ax.plot(mins, rand.mean(axis=0), color=BLUE, lw=2, label="でたらめに跳ね返る（200回の平均）")
ax.plot(mins, np.array(cnt_rows) / S * 100, color=ORANGE, lw=2, label="決まった列を往復")
ax.axvline(rows_main["end_min"], color=ORANGE, lw=0.8, ls=":")
ax.text(rows_main["end_min"] + 0.8, 92, f"往復が止まる {r(rows_main['end_min'], 1):.1f}分", color=ORANGE, fontsize=9)
ax.set_xlim(0, 60); ax.set_ylim(0, 100)
ax.set_xlabel("回った時間（分）"); ax.set_ylabel("掃けた割合（%）")
ax.set_title("往復は速いが途中で止まり、でたらめは遅いが伸び続ける")
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
save(fig, "a1766_curves.png", SRC)

# ---- 図2：掃き残しの地図（往復と、でたらめの60分の50%点に近い1回） ----
rng_m = np.random.default_rng(SEED)
med = float(quantile(rand[:, -1], 0.5))
k_med = int(np.argmin(np.abs(rand[:, -1] - med)))
cov_med = None
for i in range(k_med + 1):
    cov_med, _, _ = walk_random(rng_m, P, T60)
fig, axes = plt.subplots(2, 1, figsize=(7.6, 7.6))
cmap = ListedColormap(["#eeeeee", ORANGE, INK, "#bbbbbb"])
for ax, cov, ttl in ((axes[0], cov_rows, f"決まった列を往復：{r(rows_main['end_min'], 1):.1f}分で止まり{r(rows_main['pct60'], 2):.2f}%"),
                     (axes[1], cov_med, f"でたらめ（{k_med + 1}回目、60分で{r(rand[k_med, -1], 2):.2f}%）")):
    g = as_grid(cov).astype(float)
    img = np.where(block, 2.0, g)
    img = np.where(~block & ~sweep, 3.0, img)
    ax.imshow(img.T, origin="lower", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax.set_title(ttl + "（オレンジが掃いたマス、黒は棚と脚）", fontsize=10)
    ax.set_xticks([0, 50, 100, 150, 199]); ax.set_yticks([0, 50, 99])
axes[1].set_xlabel("x（マス）")
fig.tight_layout()
save(fig, "a1766_maps.png", SRC)

# ---- 図3：床ごとの比べ（棒、0から） ----
fig, ax = plt.subplots(figsize=(7.8, 4.3))
x = np.arange(len(variants))
a = [v["rows_pct60"] for v in variants]
b = [v["random_pct_at_rows_end_mean"] for v in variants]
c = [v["random_pct60_mean"] for v in variants]
ax.bar(x - 0.27, a, width=0.27, color=ORANGE, label="往復（止まるまで）")
ax.bar(x, b, width=0.27, color=LIGHT, label="でたらめ（往復が止まった時刻）")
ax.bar(x + 0.27, c, width=0.27, color=BLUE, label="でたらめ（60分）")
for xi, (aa, bb, cc) in enumerate(zip(a, b, c)):
    for dx, v in ((-0.27, aa), (0, bb), (0.27, cc)):
        ax.text(xi + dx, v + 1, f"{r(v, 2):.2f}", ha="center", fontsize=7)
labels = [f"{v['floor']}\n往復 {r(v['rows_end_min'], 1):.1f}分で止まる" for v in variants]
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, 112); ax.set_ylabel("掃けた割合（%、でたらめは200回の平均）")
ax.set_title("床ごとの往復とでたらめ")
ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
save(fig, "a1766_floors.png", SRC)

print(json.dumps(out["rounded"], ensure_ascii=False))
print(json.dumps(rows_main, ensure_ascii=False, default=float))
print(json.dumps(rand_main, ensure_ascii=False, default=float))
print(variants, rows_up2, sep="\n")
print("sec", round(time.time() - T0, 1))
