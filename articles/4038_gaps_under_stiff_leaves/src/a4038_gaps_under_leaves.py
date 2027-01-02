"""記事4038：積もった落ち葉の高さのうち、すき間が何割かを、しならない葉と半分しなる葉で数える"""
import csv, json, time
from common import *
NO, OUT = 4038, {}
COUNTS, BENDS = (200, 400, 800), (0.0, 0.5)


def tidy(v, nd=4):
    """表・json に書く前に、小数4桁へ四捨五入する"""
    if isinstance(v, dict): return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, nd)
    return v


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([tidy(list(r)) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def one_ground(rng, n, bends=BENDS, grid=GRID, gather=False, big_first=False, **kw):
    """1枚の地面。[枚数の平均, 葉のある所の割合]＋しなりごとに[高さの平均, いちばん高い所, 場所ごとの標準偏差, 葉のある所だけの高さの平均]"""
    leaves = drop(rng, n, **kw)
    if gather: leaves[:, :2] = (50 + rng.normal(0, 25, (n, 2))) % SIDE          # 真ん中に寄って落ちる（縦横の標準偏差25cm。端を出たら反対側へ）
    if big_first: leaves[:200, 2:4] = 4.0; leaves[200:, 2:4] = 1.0              # 始めの200枚は半径4cm、そのあとは半径1cm
    cells = cells_of(leaves, grid); on = np.bincount(np.concatenate(cells), minlength=grid * grid) > 0; v = [sum(map(len, cells)) / grid ** 2, on.mean()]
    for b in bends: h = pile_height(cells, b, grid); v += [h.mean(), h.max(), h.std(), h[on].mean()]
    return v


def count(n, k, remake=0, **kw):
    return np.array([one_ground(ground_rng(NO, g, remake), n, **kw) for g in range(k)], float)


def gap(a, i):
    """すき間の割合（%）：地面を全部合わせて、（高さの合計−葉の枚数ぶんの合計）÷高さの合計"""
    return 100 * (1 - a[:, 0].sum() / a[:, 2 + 4 * i].sum())


def summary(a, bends=BENDS):
    k = len(a); s = {"grounds": k, "layers_mean": a[:, 0].mean(), "covered_pct": 100 * a[:, 1].mean(), "layers_on_covered": a[:, 0].sum() / a[:, 1].sum()}
    for i, b in enumerate(bends):
        h = a[:, 2 + 4 * i]; q = gap(a, i); d = 100 * (h - a[:, 0]) - q * h
        s[f"bend{b:g}"] = {"gap_pct": q, "gap_pm": 1.96 * d.std(ddof=1) / np.sqrt(k) / h.mean(), "gap_mean_of_grounds": (100 * (1 - a[:, 0] / h)).mean(), "height_mean": h.mean(),
                           "top_mean": a[:, 3 + 4 * i].mean(), "height_sd_by_place": a[:, 4 + 4 * i].mean(), "height_on_covered": a[:, 5 + 4 * i].mean()}
    return s


def slow_check(n, bend):
    """別の作り：ますの真ん中が入る葉を形の式で選び、葉を1枚ずつ、ますを1つずつ積む。高さがちがったますの数を返す"""
    leaves = drop(ground_rng(NO, 0), n); at = np.arange(GRID ** 2); px, py = (at // GRID + .5) * SIDE / GRID, (at % GRID + .5) * SIDE / GRID; h = [0.0] * GRID ** 2
    for leaf in leaves:
        mine = np.nonzero(covers(leaf[None], px, py)[0])[0].tolist(); high = max(h[c] for c in mine)
        for c in mine: h[c] = (1 - bend) * high + bend * h[c] + 1
    return {"leaves": n, "bend": bend, "cells": GRID ** 2, "different": int((np.abs(np.array(h) - pile_height(cells_of(leaves), bend)) > 1e-9).sum())}


T0 = time.time()
got = rounded(field_check()); assert got == FIELD_EXPECTED
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

# ---- 数える ----
OUT["main"], OUT["other_seed"], raw = {}, {}, {}
for n in COUNTS:
    a = raw[n] = count(n, 100); s = summary(a); s["layers_formula"] = mean_layers(n); z = [count(n, 100, r) for r in range(1, 6)]
    for i, b in enumerate(BENDS):
        w = [gap(x, i) for x in z]; q = s[f"bend{b:g}"]; q["remake"] = [min(w), max(w)]; q["remake_inside"] = min(w) <= q["gap_pct"] <= max(w)
    OUT["main"][n] = s; OUT["other_seed"][n] = summary(count(n, 500, 9))
OUT["leaves_1600"] = summary(count(1600, 40))
MORE = (0.0, .25, .5, .75, .9, 1.0)
OUT["bend"] = {n: {f"{b:g}": v for b, v in zip(MORE, [summary(x, MORE)[f"bend{b:g}"] for x in [count(n, 100, bends=MORE)] for b in MORE])} for n in COUNTS}
WAYS = [("縦横4対1の細長い葉", dict(kind="long")), ("半径2cmと4cmが半分ずつ", dict(kind="mixed")), ("葉の半径2cm", dict(radii=(2.,))), ("葉の半径4cm", dict(radii=(4.,))), ("真ん中に寄って落ちる", dict(gather=True))]
rows = [(w, n, summary(count(n, 100, **kw))) for w, kw in WAYS for n in COUNTS]
OUT["variants"] = [{"way": w, "leaves": n, **s} for w, n, s in rows]


def big_then_small(k, remake=0, grid=GRID):
    """逆の例：大きい葉200枚のあとに小さい葉。すき間の割合と、200枚の時からの変わり（同じ地面どうしで±を出す）"""
    r = {n: count(n, k, remake, big_first=True, grid=grid) for n in COUNTS}; out = {n: {f"bend{b:g}": gap(r[n], i) for i, b in enumerate(BENDS)} for n in COUNTS}
    for i, b in enumerate(BENDS):
        part = {n: (100 * (r[n][:, 2 + 4 * i] - r[n][:, 0]) - gap(r[n], i) * r[n][:, 2 + 4 * i]) / r[n][:, 2 + 4 * i].mean() for n in COUNTS}; d = part[800] - part[200]
        out[f"change_200_to_800_bend{b:g}"] = {"points": gap(r[800], i) - gap(r[200], i), "pm": 1.96 * d.std(ddof=1) / np.sqrt(k)}
    return out


OUT["big_then_small"] = {"main_100": big_then_small(100), "cell_1.25mm_40": big_then_small(40, grid=800), "cell_2.5mm_40": big_then_small(40)}
z = [big_then_small(100, r) for r in range(1, 6)]
OUT["big_then_small"]["remake_change"] = {f"bend{b:g}": [f(x[f"change_200_to_800_bend{b:g}"]["points"] for x in z) for f in (min, max)] for b in BENDS}
OUT["cell_size_40"] = {f"{1000 / g:g}mm": {n: summary(count(n, 40, grid=g)) for n in COUNTS} for g in (200, 400, 800)}
OUT["slow_check"] = [slow_check(200, 0.0), slow_check(400, 0.5)]
P = ["gap_pct", "gap_pm", "height_mean", "top_mean", "height_sd_by_place", "height_on_covered"]
line = lambda w, n, s: [w, n, s["grounds"], s["layers_mean"]] + [s[f"bend{b:g}"][p] for b in BENDS for p in P]
write_csv(RES / "gap_by_way.csv", ["way", "leaves", "grounds", "layers_mean"] + [f"{t}_{p}" for t in ("stiff", "half_bend") for p in P],
          [line("主な置き方", n, OUT["main"][n]) for n in COUNTS] + [line("主な置き方", 1600, OUT["leaves_1600"])] + [line("主な置き方・別の種", n, OUT["other_seed"][n]) for n in COUNTS] + [line(*r) for r in rows])
write_csv(DATA / "gap_by_ground.csv", ["leaves", "ground", "layers_mean", "height_mean_stiff", "height_mean_half_bend"], [[n, g, raw[n][g, 0], raw[n][g, 2], raw[n][g, 6]] for n in COUNTS for g in range(100)])

# ---- 図1：すき間の割合 ----
SOURCE = "作成者が置いた架空の地面（記事4038。乱数の種 4038。地面100枚）"
r1 = lambda v: f"{round_half_up(v, 1):.1f}"
fig, ax = plt.subplots(figsize=(7.4, 4.3)); at = np.arange(3)
for dx, b, c, lab in ((-.2, "bend0", BLUE, "しならない葉"), (.2, "bend0.5", PURPLE, "半分しなる葉")):
    v = [OUT["main"][n][b]["gap_pct"] for n in COUNTS]; ax.bar(at + dx, v, .38, color=c, label=lab)
    for i, q in enumerate(v): ax.text(i + dx, q + 1.2, r1(q) + "%", ha="center", fontsize=11, fontweight="bold")
ax.set_xticks(at, [f"{n}枚" for n in COUNTS]); ax.set_xlabel("1m四方に積もった葉"); ax.set_ylabel("高さのうち、すき間の割合（%）"); ax.set_ylim(0, 100); ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("半径3cmの葉では、葉が増えるほど、すき間の割合も増える", fontsize=12.5)
save(fig, "a4038_gap_share.png", SOURCE)

# ---- 図2：しなりを変える ----
fig, ax = plt.subplots(figsize=(7.4, 4.4)); xs = [100 * b for b in MORE]
for n, ls in zip(COUNTS, (":", "--", "-")):
    v = [OUT["bend"][n][f"{b:g}"]["gap_pct"] for b in MORE]; ax.plot(xs, v, ls=ls, color=INK, lw=1.4, label=f"{n}枚", zorder=1); ax.scatter(xs, v, color=[BLUE, GRAY, PURPLE, GRAY, GRAY, GRAY], s=44, zorder=3)
ax.annotate("しならない", (0, OUT["bend"][200]["0"]["gap_pct"]), (3, 31), color=BLUE, fontsize=11); ax.text(51.5, 49.5, "半分しなる", color=PURPLE, fontsize=11)
ax.set_xlabel("しなりの強さ（0＝しならない、100＝下にぴったり沿う）"); ax.set_ylabel("高さのうち、すき間の割合（%）"); ax.set_ylim(0, 80); ax.set_xticks(xs); ax.legend(frameon=False, title="積もった葉", loc="upper right")
ax.set_title("すき間の割合は、しなりの置き方しだいで0%まで動く", fontsize=12.5)
save(fig, "a4038_gap_by_bend.png", SOURCE)

# ---- 図3：横から見た切り口 ----
m = OUT["main"][400]; far = [abs(100 * (1 - x[0] / x[2]) - m["bend0"]["gap_pct"]) + abs(100 * (1 - x[0] / x[6]) - m["bend0.5"]["gap_pct"]) for x in raw[400]]; g = int(np.argmin(far)); OUT["example_ground"] = g
cells = cells_of(drop(ground_rng(NO, g), 400)); row = GRID // 2; fig, axes = plt.subplots(2, 1, figsize=(9.4, 5.4), sharex=True, sharey=True)
for ax, b, c, lab in ((axes[0], 0.0, BLUE, "しならない葉"), (axes[1], .5, PURPLE, "半分しなる葉")):
    h = np.zeros(GRID ** 2)
    for q in cells:
        under = h[q]; h[q] = (1 - b) * under.max() + b * under + 1; k = q[q % GRID == row]
        if len(k):
            x = k // GRID; o = np.argsort(x); x, y = x[o], h[k][o]
            for part in np.split(np.arange(len(x)), np.nonzero(np.diff(x) > 1)[0] + 1):
                left = np.r_[x[part], x[part][-1] + 1] * SIDE / GRID; top = np.r_[y[part], y[part][-1]]
                ax.fill_between(left, top - 1, top, step="post", fc=c, ec="white", lw=.5)
    ax.set_ylabel("高さ（葉の枚数ぶん）"); ax.set_title(lab, fontsize=12, loc="left")
axes[1].set_xlabel("地面の横の場所（cm）"); axes[1].set_xlim(0, 100); axes[1].set_ylim(0, None)
fig.suptitle("400枚の地面の切り口：色の帯が葉、白い所がすき間と葉の上", fontsize=12.5, y=.97)
save(fig, "a4038_side_view.png", "作成者が置いた架空の地面（記事4038。乱数の種 4038）。すき間の割合が100枚の平均にいちばん近い地面の、縦50cmの所。\n帯の厚さは見やすく大きくした。浮いて見える葉は、切り口の手前か奥で下の葉に乗っている", y=.02)
(RES / f"a{NO}_main.json").write_text(json.dumps(tidy(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("秒", round(time.time() - T0))
