"""記事4037：葉の積もった地面に新しく落ちた1枚が、上から見えている葉の何枚にふれるかを数える"""
import csv, json, time
from common import *
NO, NEW, OUT = 4037, 20, {}
COUNTS = (100, 400, 1600)
KEYS = ["touch", "touch_1cm2", "touch_any", "with_hidden", "none_pct"]        # 0.25平方cm以上・1平方cm以上・少しでも・隠れた葉も入れた重なり・どの葉とも重ならない割合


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


def meet(new, old):
    """新しい丸い葉と積もった丸い葉が重なるか（新しい葉×積もった葉の真偽）"""
    dx, dy = apart(old[:, 0][None] - new[:, 0][:, None]), apart(old[:, 1][None] - new[:, 1][:, None])
    return dx ** 2 + dy ** 2 < (new[:, 2][:, None] + old[:, 2][None]) ** 2


def lay(rng, n, place="どこも同じ", radii_by_order=None, **kw):
    """積もった葉と、別々に落とす新しい葉20枚"""
    old = drop(rng, n, **kw); new = drop(rng, NEW, **kw)
    if place == "真ん中寄り":                                   # 縦横の標準偏差25cm。端を出たら反対側へ。新しい葉も同じ落ち方
        for a in (old, new): a[:, :2] = (50 + rng.normal(0, 25, (len(a), 2))) % SIDE
    if radii_by_order:                                        # 始めの（枚数, 半径）と、そのあとの半径。新しい葉は半径3cm
        k, first, later = radii_by_order; r = np.where(np.arange(n) < k, first, later); old[:, 2] = old[:, 3] = r
    return old, new


def one_ground(rng, n, grid=GRID, **kw):
    """1枚の地面。新しい葉ごとの KEYS（20×5）"""
    old, new = lay(rng, n, **kw); top = look_down(cells_of(old, grid), grid)[0]; ca = (SIDE / grid) ** 2; v = []
    round_only = np.allclose(old[:, 2], old[:, 3])
    hid = meet(new, old).sum(1) if round_only else overlaps(np.vstack([old, new]))[n:, :n].sum(1) if n <= 400 else np.full(NEW, np.nan)
    for q, h in zip(cells_of(new, grid), hid):
        t = top[q]; c = np.unique(t[t >= 0], return_counts=True)[1] * ca
        v.append([(c >= .25).sum(), (c >= 1).sum(), len(c), h, 100. * (h == 0)])
    return v


def count(n, k, remake=0, **kw):
    return np.array([one_ground(ground_rng(NO, g, remake), n, **kw) for g in range(k)], float)


def summary(a):
    """平均と、地面1枚を1つの単位にした1.96×標準誤差"""
    m = a.mean(1); return {"grounds": len(a), **{k: m[:, i].mean() for i, k in enumerate(KEYS)}, **{k + "_pm": 1.96 * m[:, i].std(ddof=1) / np.sqrt(len(a)) for i, k in enumerate(KEYS)}}


def slow_check(n, grounds):
    """別の作り：新しい葉のますの真ん中を1点ずつ、上の葉から順に「この葉の中か」を調べ、最初に当たった葉を数える"""
    bad = total = 0
    for g in range(grounds):
        old, new = lay(ground_rng(NO, g), n); fast = np.array(one_ground(ground_rng(NO, g), n))
        for j, q in enumerate(cells_of(new)):
            seen = {}
            on = covers(old, (q // GRID + .5) * SIDE / GRID, (q % GRID + .5) * SIDE / GRID)
            for p in range(len(q)):
                for i in range(n - 1, -1, -1):
                    if on[i, p]: seen[i] = seen.get(i, 0) + 1; break
            total += 1; bad += [sum(c >= 4 for c in seen.values()), sum(c >= 16 for c in seen.values()), len(seen)] != list(fast[j, :3])
    return {"leaves": n, "new_leaves": total, "different": int(bad)}


T0 = time.time()
got = rounded(field_check()); assert got == FIELD_EXPECTED
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

# ---- 数える ----
OUT["main"], OUT["other_seed"], raw, big = {}, {}, {}, {}
for n in COUNTS:
    a = raw[n] = count(n, 100); s = summary(a); z = [summary(count(n, 100, r)) for r in range(1, 6)]
    s["remake"] = {k: [min(x[k] for x in z), max(x[k] for x in z)] for k in KEYS}
    s["remake_inside"] = s["remake"]["touch"][0] <= s["touch"] <= s["remake"]["touch"][1]
    p = meet_share(3, 3, 3, 3); s["with_hidden_formula"] = n * p; s["none_formula_pct"] = 100 * (1 - p) ** n
    OUT["main"][n] = s; big[n] = count(n, 1000, 9); OUT["other_seed"][n] = summary(big[n])
OUT["between"] = {n: summary(count(n, k)) for n, k in ((200, 100), (800, 100), (3200, 100))}
hist = {n: np.bincount(big[n][:, :, 0].astype(int).ravel(), minlength=16) / big[n][:, :, 0].size * 100 for n in COUNTS}
OUT["spread_other_seed_pct"] = {n: hist[n] for n in COUNTS}
OUT["p10_median_p90_other_seed"] = {n: [np.quantile(big[n][:, :, 0], q, method="inverted_cdf") for q in (.1, .5, .9)] for n in COUNTS}
WAYS = [("縦横4対1の細長い葉", dict(kind="long")), ("半径2cmと4cmが半分ずつ", dict(kind="mixed")), ("葉の半径2cm（新しい葉も）", dict(radii=(2.,))), ("葉の半径4cm（新しい葉も）", dict(radii=(4.,))), ("真ん中に寄って落ちる", dict(place="真ん中寄り"))]
rows = [(w, n, summary(count(n, 100, **kw))) for w, kw in WAYS for n in COUNTS]
REV = "始めの1600枚は半径2cm、あとは半径4cm"
rows += [(REV, n, summary(count(n, 100, radii_by_order=(1600, 2., 4.)))) for n in (800, 1600, 3200)]
OUT["variants"] = [{"way": w, "leaves": n, **s} for w, n, s in rows]
GRIDS = ((200, 100), (400, 100), (800, 100), (1600, 10))
OUT["cell_size"] = {f"{1000 / g:g}mm": {n: summary(count(n, k, grid=g)) for n in COUNTS} for g, k in GRIDS}
OUT["slow_check"] = [slow_check(100, 10), slow_check(400, 5)]
HEAD = ["grounds"] + [x for k in KEYS for x in (k, k + "_pm")]
allrows = [("主な置き方", n, OUT["main"][n]) for n in COUNTS] + [("主な置き方", n, s) for n, s in OUT["between"].items()] + [("主な置き方・別の種", n, OUT["other_seed"][n]) for n in COUNTS] + rows
write_csv(RES / "touch_by_way.csv", ["way", "leaves"] + HEAD, [[w, n] + ["" if isinstance(s[h], float) and np.isnan(s[h]) else s[h] for h in HEAD] for w, n, s in allrows])
for r in OUT["variants"]:
    for k in list(r):
        if isinstance(r[k], float) and np.isnan(r[k]): del r[k]
write_csv(DATA / "touch_spread_pct.csv", ["touched_leaves"] + [f"leaves_{n}_pct" for n in COUNTS], [[i] + [hist[n][i] for n in COUNTS] for i in range(16)])

# ---- 図1：枚数とふれる葉 ----
SOURCE = "作成者が置いた架空の地面（記事4037。乱数の種 4037。地面100枚×新しい葉20枚）"
fig, ax = plt.subplots(figsize=(7.6, 4.4)); xs = [100, 200, 400, 800, 1600, 3200]; every = {**OUT["main"], **OUT["between"]}; at = np.arange(6)
ax.plot(at[:5], [n * p for n in xs[:5]], ls=":", color=INK, lw=1.3, label="隠れた葉も入れた重なり（式）")
ax.plot(at[:5], [every[n]["with_hidden"] for n in xs[:5]], "o", color=BROWN, ms=7, label="隠れた葉も入れた重なり（数えた値）")
ax.bar(at, [every[n]["touch"] for n in xs], .6, color=BLUE, label="ふれる、見えている葉（0.25平方cm以上）")
for i, n in enumerate(xs): ax.text(i, .1 if n < 400 else every[n]["touch"] / 2, f"{round_half_up(every[n]['touch'], 1):.1f}", ha="center", fontsize=11.5, fontweight="bold", color="white")
ax.text(5, 18.2, f"3,200枚では\n約{round_half_up(3200 * p, 0):.0f}枚（枠の外）", ha="center", color=BROWN, fontsize=10)
ax.set_xticks(at, [f"{n:,}枚" for n in xs]); ax.set_xlabel("1m四方に積もった葉（1目盛りごとに2倍）"); ax.set_ylabel("新しい葉1枚あたり（枚）"); ax.set_ylim(0, 20); ax.set_yticks(range(0, 21, 5))
ax.legend(frameon=False, loc="upper left"); ax.set_title("下に重なる葉は増え続けるが、見えている葉は6枚台で頭打ち", fontsize=12.5)
save(fig, "a4037_touch_by_leaves.png", SOURCE)

# ---- 図2：新しい葉ごとの散らばり ----
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for ax, n in zip(axes, COUNTS):
    ax.bar(range(14), hist[n][:14], color=BLUE, width=.85); m = OUT["other_seed"][n]["touch"]; ax.axvline(m, color=INK, lw=1.3, ls="--"); ax.text(m + .3, 41.5, f"平均 {round_half_up(m, 2):.2f}枚", fontsize=10.5)
    ax.set_title(f"{n:,}枚の地面", fontsize=12); ax.set_xlabel("ふれる、見えている葉（枚）"); ax.set_xticks(range(0, 14, 2)); ax.set_ylim(0, 45)
axes[0].set_ylabel("新しい葉の割合（%）")
save(fig, "a4037_spread.png", "作成者が置いた架空の地面（記事4037。乱数の種 4037、回数を増やした別の組。地面1,000枚×新しい葉20枚）", y=-.04)

# ---- 図3：1枚の例 ----
found = None
for g in range(100):                                          # 400枚の地面で、ふれる葉がちょうど3枚（平均を丸めた数）、下で重なる葉が5枚の、真ん中寄りの最初の葉
    old, new = lay(ground_rng(NO, g), 400)
    for j in range(NEW):
        if raw[400][g, j, 0] == 3 == raw[400][g, j, 2] and raw[400][g, j, 3] == 5 and all(20 < new[j, :2]) and all(new[j, :2] < 80): found = (g, j); break
    if found: break
t = look_down(cells_of(old))[0][cells_of(new)[j]]; seen = np.unique(t[t >= 0]); under = np.nonzero(meet(new, old)[j])[0]
col = np.array([LIGHT] * 400, object); col[under] = BROWN; col[seen] = BLUE; OUT["example"] = {"ground": g, "new_leaf": j, "seen": len(seen), "under": len(under)}
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9))
for k, ax in enumerate(axes):
    if k == 0: draw_ground(ax, old, col, lw=.9)
    else:
        draw_ground(ax, old[under], [BLUE if i in seen else BROWN for i in under], lw=.9)
        for a in ax.patches: a.set_alpha(.6)
    ax.add_patch(plt.Circle(new[j, :2], 3, fill=False, ec=INK, lw=2.4, zorder=20)); ax.set_xlim(new[j, 0] - 11, new[j, 0] + 11); ax.set_ylim(new[j, 1] - 11, new[j, 1] + 11); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(("上から見た地面", "新しい葉と重なる5枚だけを、すかして描く")[k], fontsize=12)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", mfc="none", mec=INK, mew=2.4, ls="", ms=12, label="新しい葉のふち"), Line2D([], [], marker="o", color=BLUE, ls="", ms=11, label="新しい葉がふれる、見えている葉"),
                    Line2D([], [], marker="o", color=BROWN, ls="", ms=11, label="新しい葉の真下では隠れている葉"), Line2D([], [], marker="o", color=LIGHT, ls="", ms=11, label="重ならない葉")], loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .0))
fig.suptitle("400枚の地面：5枚と重なるが、ふれるのは3枚の例（22cm四方）", fontsize=12.5, y=.98)
save(fig, "a4037_one_leaf.png", "作成者が置いた架空の地面（記事4037。乱数の種 4037）。ふれる葉3枚（平均を丸めた数）・重なる葉5枚になった最初の葉", y=.0)
(RES / f"a{NO}_main.json").write_text(json.dumps(tidy(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("秒", round(time.time() - T0))
