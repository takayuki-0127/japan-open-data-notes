"""記事4039：細い棒で20か所を刺して重なりの枚数を平均したとき、地面全体の平均から2割より大きく外れる割合を、ばらばらと1列で比べる"""
import csv, json, time
from math import acos, lgamma, log
from common import *
NO, TIMES, OUT = 4039, 50, {}                                 # 1枚の地面で50回ずつ刺し直す
A = pi * RADIUS ** 2 / SIDE ** 2                              # 葉1枚の広さ÷地面の広さ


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


def poke_points(rng, way, m, d):
    """刺す所（50回×m か所）の横と縦（cm）"""
    if way == "ばらばら": return rng.uniform(0, SIDE, (2, TIMES, m))
    if way == "1列": o = rng.uniform(0, SIDE, (2, TIMES, 1)); t = rng.uniform(0, 2 * pi, (TIMES, 1)); s = np.arange(m) * d; return np.array([o[0] + s * np.cos(t), o[1] + s * np.sin(t)])
    o = rng.uniform(0, SIDE, (2, TIMES, 1)); return o + rng.uniform(0, d, (2, TIMES, m))          # 縦横 d cm の枠の中


def cell_at(xy, grid=GRID):
    """点の入っているますの番号"""
    i = np.floor(xy / (SIDE / grid)).astype(int) % grid; return i[0] * grid + i[1]


def lay(rng, n, gather=False, **kw):
    leaves = drop(rng, n, **kw)
    if gather: leaves[:, :2] = (50 + rng.normal(0, 25, (n, 2))) % SIDE          # 真ん中に寄って落ちる（縦横の標準偏差25cm。端を出たら反対側へ）
    return leaves


def one_ground(rng, n, ways, grid=GRID, **kw):
    """やり方×50回の、刺した枚数の平均÷地面全体の平均"""
    c = look_down(cells_of(lay(rng, n, **kw), grid), grid)[1]; return [c[cell_at(poke_points(rng, *w), grid)].mean(1) / c.mean() for w in ways]


def count(n, k, ways, remake=0, **kw):
    return np.array([one_ground(ground_rng(NO, g, remake), n, ways, **kw) for g in range(k)])       # 地面×やり方×50回


def same_start(n, k, gaps, remake=9):
    """始めの所と向きを同じにして、間隔だけを変えた1列。終わりにばらばらを足す"""
    out = []
    for g in range(k):
        rng = ground_rng(NO, g, remake); c = look_down(cells_of(drop(rng, n)))[1]; o = rng.uniform(0, SIDE, (2, TIMES, 1)); t = rng.uniform(0, 2 * pi, (TIMES, 1)); v = []
        for d in gaps: s = np.arange(20) * d; v.append(c[cell_at(np.array([o[0] + s * np.cos(t), o[1] + s * np.sin(t)]))].mean(1))
        v.append(c[cell_at(rng.uniform(0, SIDE, (2, TIMES, 20)))].mean(1)); out.append(np.array(v) / c.mean())
    return np.array(out)


def out_of(z, line=.2):
    return np.abs(z - 1) > line + 1e-12


def share(z, line=.2):
    """2割より大きく外れる割合（%）と、地面1枚を1つの単位にした1.96×標準誤差"""
    p = 100 * out_of(z, line).mean(1); return {"pct": p.mean(), "pm": 1.96 * p.std(ddof=1) / np.sqrt(len(p)), "sd_pct": 100 * (z - 1).std()}


def both(z, names): return {w: share(z[:, i]) for i, w in enumerate(names)}


def scattered_formula(n, m):
    """式：ばらばらに m か所刺した枚数の合計を、でたらめに起きる回数の分布と見て、平均から2割より大きく外れる割合（%）"""
    l = mean_layers(n) * m; return 100 * (1 - sum(exp(-l + i * log(l) - lgamma(i + 1)) for i in range(int(3 * l) + 60) if abs(i - l) <= .2 * l + 1e-9))


def common_part(d):
    """式：d cm 離れた2点の一方の上にある葉が、もう一方の上にもある割合（半径3cmの円の重なり÷円の広さ）"""
    x = d / (2 * RADIUS); return 2 / pi * (acos(x) - x * sqrt(1 - x * x)) if x < 1 else 0.0


def row_worth(d, m=20):
    """式：1列に m か所刺した平均の振れが、ばらばらに何か所刺した時と同じか。同じ振れの式から出る、外れの標準偏差（%）は n ごと"""
    f = 1 + 2 * sum((1 - k / m) * common_part(k * d) for k in range(1, m)); return {"worth_places": m / f, **{f"sd_pct_{n}": 100 * sqrt((f - m * A) / (n * A * m)) for n in (400, 800)}}


def same_leaf(n, k, ways):
    """1回（20か所）で当たった葉の、のべの数・ちがう葉の数・2か所以上で刺された葉の割合"""
    v = np.zeros((len(ways), 3))
    for g in range(k):
        rng = ground_rng(NO, g, 20); leaves = drop(rng, n)
        for i, w in enumerate(ways):
            x, y = poke_points(rng, *w); hit = covers(leaves, x.ravel(), y.ravel()).reshape(n, TIMES, -1).sum(2); v[i] += [hit.sum(), (hit > 0).sum(), (hit > 1).sum()]
    v /= k * TIMES; return [{"way": w[0], "gap_cm": w[2], "hits": a[0], "different_leaves": a[1], "leaves_hit_twice_or_more_pct": 100 * a[2] / a[1]} for w, a in zip(ways, v)]


def slow_check(n, grounds, ways):
    """別の作り：重なりの枚数を数えた表を使わず、刺したますの真ん中が中に入る葉を1枚ずつ数える"""
    bad = total = 0
    for g in range(grounds):
        rng = ground_rng(NO, g); leaves = drop(rng, n); fast = one_ground(ground_rng(NO, g), n, ways); mean = sum(map(len, cells_of(leaves))) / GRID ** 2
        for w, f in zip(ways, fast):
            q = cell_at(poke_points(rng, *w)); num = covers(leaves, (q.ravel() // GRID + .5) * SIDE / GRID, (q.ravel() % GRID + .5) * SIDE / GRID).sum(0).reshape(q.shape)
            bad += int((np.abs(num.mean(1) / mean - f) > 1e-9).sum()); total += TIMES
    return {"leaves": n, "tries": total, "different": bad}


T0 = time.time()
got = rounded(field_check()); assert got == FIELD_EXPECTED
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

# ---- 数える ----
M = [("ばらばら", 20, 0), ("1列", 20, 2.), ("1列", 20, 1.), ("1列", 20, 5.), ("枠の中", 20, 20.), ("枠の中", 20, 10.)]
NAMES = ["scattered", "row_2cm", "row_1cm", "row_5cm", "frame_20cm", "frame_10cm"]
JP = dict(zip(NAMES, ["ばらばら", "1列・2cmおき", "1列・1cmおき", "1列・5cmおき", "縦横20cmの枠の中", "縦横10cmの枠の中"]))
OUT["main"], raw = {}, {}
for n in (800, 400):
    a = raw[n] = count(n, 400, M); s = both(a, NAMES); z = [both(count(n, 400, M, r), NAMES) for r in range(1, 6)]
    for w in NAMES: v = [x[w]["pct"] for x in z]; s[w]["remake"] = [min(v), max(v)]; s[w]["remake_inside"] = min(v) <= s[w]["pct"] <= max(v)
    OUT["main"][n] = s
GAPS = (1., 1.5, 2., 2.5, 3., 4., 5., 6.); OUT["other_seed_2000"], fine = {}, {}
for n in (800, 400):
    a = fine[n] = same_start(n, 2000, GAPS); s = {f"{d:g}cm": share(a[:, i]) for i, d in enumerate(GAPS)}; s["scattered"] = share(a[:, -1])
    for i, d in enumerate(GAPS): e = 100 * (out_of(a[:, i]).mean(1) - out_of(a[:, -1]).mean(1)); s[f"{d:g}cm"].update(minus_scattered=e.mean(), minus_scattered_pm=1.96 * e.std(ddof=1) / np.sqrt(len(e)))
    OUT["other_seed_2000"][n] = s
OUT["formula"] = {"scattered": {n: {m: scattered_formula(n, m) for m in (1, 5, 8, 10, 20, 50)} for n in (200, 400, 800, 1600)}, "row_of_20": {f"{d:g}cm": row_worth(d) for d in GAPS}}
OUT["other_line"] = {n: {f"{int(100 * q)}pct": {w: share(raw[n][:, i], q)["pct"] for i, w in enumerate(NAMES[:4]) if w != "row_1cm"} for q in (.1, .2, .3)} for n in (800, 400)}
OUT["other_leaves"] = {n: both(count(n, 400, M[:4]), NAMES[:4]) for n in (200, 1600)}
NUM = [("ばらばら", m, 0) for m in (1, 5, 10, 20, 50)] + [("1列", m, 2.) for m in (5, 10, 20, 50)]
OUT["how_many"] = {n: {f"{'scattered' if w == 'ばらばら' else 'row_2cm'}_{m}": v for (w, m, _), v in zip(NUM, both(count(n, 400, NUM), range(len(NUM))).values())} for n in (800, 400)}
WAYS = [("縦横4対1の細長い葉", dict(kind="long")), ("半径2cmと4cmが半分ずつ", dict(kind="mixed")), ("葉の半径2cm", dict(radii=(2.,))), ("葉の半径4cm", dict(radii=(4.,))), ("真ん中に寄って落ちる", dict(gather=True))]
OUT["variants"] = [{"way": w, "leaves": 800, **both(count(800, 200, M, **kw), NAMES)} for w, kw in WAYS]
OUT["cell_size_100"] = {f"{1000 / g:g}mm": both(count(800, 100, M[:4], grid=g), NAMES[:4]) for g in (200, 400, 800)}
OUT["same_leaf_800"] = same_leaf(800, 100, [("ばらばら", 20, 0), ("1列", 20, 2.), ("1列", 20, 1.), ("1列", 20, 5.), ("1列", 20, 6.)])
OUT["slow_check"] = [slow_check(800, 4, M), slow_check(400, 4, M)]
write_csv(RES / "miss_by_way.csv", ["way", "leaves", "poking", "over_20pct_pct", "plus_minus", "sd_pct"],
          [["主な置き方", n, JP[w], OUT["main"][n][w][q[0]], OUT["main"][n][w][q[1]], OUT["main"][n][w][q[2]]] for q in [("pct", "pm", "sd_pct")] for n in (800, 400) for w in NAMES]
          + [["主な置き方", n, JP[w], v["pct"], v["pm"], v["sd_pct"]] for n, s in OUT["other_leaves"].items() for w, v in s.items()] + [[s["way"], 800, JP[w], s[w]["pct"], s[w]["pm"], s[w]["sd_pct"]] for s in OUT["variants"] for w in NAMES])
write_csv(DATA / "miss_by_gap.csv", ["leaves", "gap_cm", "over_20pct_pct", "plus_minus", "minus_scattered_points", "minus_scattered_plus_minus"],
          [[n, d, *[OUT["other_seed_2000"][n][f"{d:g}cm"][q] for q in ("pct", "pm", "minus_scattered", "minus_scattered_pm")]] for n in (800, 400) for d in GAPS])
edge = np.arange(0, 2.5001, .1); H = {w: 100 * np.histogram(raw[800][:, i], bins=np.r_[-1, edge[1:-1] - 1e-9, 99])[0] / raw[800][:, i].size for i, w in ((0, "scattered"), (1, "row_2cm"))}
write_csv(DATA / "spread_800.csv", ["from_ratio", "scattered_pct", "row_2cm_pct"], [[edge[i], H["scattered"][i], H["row_2cm"][i]] for i in range(25)])

# ---- 図1：刺し方の絵 ----
from matplotlib.lines import Line2D
r1 = lambda v: f"{round_half_up(v, 1):.1f}"
rng = ground_rng(NO, 0, 30); leaves = drop(rng, 200); pts = [rng.uniform(5, 95, (2, 20)), np.array([18 + np.arange(20) * 2 * np.cos(.5), 38 + np.arange(20) * 2 * np.sin(.5)])]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.3)); OUT["picture"] = []
for ax, (x, y), c, lab in zip(axes, pts, (BLUE, PURPLE), ("ばらばらに20か所", "2cmおきの1列に20か所（長さ38cm）")):
    draw_ground(ax, leaves, [LIGHT] * 200, lw=.6); k = covers(leaves, x, y).sum(1); OUT["picture"].append({"leaves_hit": int((k > 0).sum()), "hit_twice_or_more": int((k > 1).sum())})
    for a in leaves[k > 1]: ax.add_patch(plt.Circle(a[:2], 3, fill=False, ec=BROWN, lw=1.8, zorder=8))
    ax.plot(x, y, "o", color=c, ms=5.5, mec="white", mew=.7, zorder=10); ax.set_title(f"{lab}\n2か所以上で刺された葉 {OUT['picture'][-1]['hit_twice_or_more']}枚", fontsize=11.5); ax.set_xticks([]); ax.set_yticks([])
fig.legend(handles=[Line2D([], [], marker="o", color=LIGHT, ls="", ms=11, label="葉（200枚）"), Line2D([], [], marker="o", mfc="none", mec=BROWN, mew=1.8, ls="", ms=11, label="2か所以上で刺された葉（下に隠れた葉も）"), Line2D([], [], marker="o", color=BLUE, ls="", ms=6, label="ばらばら"), Line2D([], [], marker="o", color=PURPLE, ls="", ms=6, label="1列")], loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, -.0))
save(fig, "a4039_two_ways.png", "作成者が置いた架空の地面（記事4039。乱数の種 4039）。見やすいように200枚の地面で、1列は枠の内側に置いて描いた刺し方の例", y=.0)

# ---- 図2：間隔 ----
SOURCE2 = "作成者が置いた架空の地面（記事4039。乱数の種 4039、回数を増やした別の組。地面2,000枚×50回）"
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), sharey=True)
for ax, n in zip(axes, (800, 400)):
    v = [OUT["other_seed_2000"][n][f"{d:g}cm"]["pct"] for d in GAPS]; ax.plot(GAPS, v, "o-", color=PURPLE, label="1列に20か所"); s = OUT["other_seed_2000"][n]["scattered"]["pct"]; ax.axhline(s, color=BLUE, lw=1.8, label="ばらばらに20か所")
    for d, q in zip(GAPS, v):
        if d in (1., 2., 3., 5.): ax.text(d + .1, q + 1.4, r1(q) + "%", fontsize=10.5)
    ax.text(1, s - 4.2, r1(s) + "%", color=BLUE, fontsize=10.5); ax.axvline(6, color=GRAY, lw=1, ls=":"); ax.set_title(f"{n}枚の地面", fontsize=12); ax.set_xlabel("1列に刺す間隔（cm）"); ax.set_xlim(.6, 6.4); ax.set_ylim(0, 75); ax.set_xticks(range(1, 7))
axes[0].set_ylabel("2割より大きく外れる割合（%）"); axes[1].legend(frameon=False, loc="upper right", bbox_to_anchor=(.92, 1)); axes[0].text(5.93, 60, "葉の幅\n6cm", color=GRAY, ha="right", fontsize=10)
save(fig, "a4039_by_gap.png", SOURCE2, y=-.03)

# ---- 図3：散らばり ----
fig, axes = plt.subplots(2, 1, figsize=(7.6, 5.4), sharex=True, sharey=True)
for ax, w, c in zip(axes, ("scattered", "row_2cm"), (BLUE, PURPLE)):
    ax.bar(edge[:-1] + .05, H[w], .092, color=c); ax.axvline(1, color=INK, lw=1.2)
    for q in (.8, 1.2): ax.axvline(q, color=INK, lw=1.2, ls=":")
    ax.set_title(f"{JP[w]}：2割の外 {r1(OUT['main'][800][w]['pct'])}%", fontsize=12, loc="left"); ax.set_ylabel("割合（%）")
axes[1].set_xlabel("20か所の平均÷地面全体の平均（点線は0.8倍と1.2倍）"); axes[1].set_xlim(.2, 2.2); fig.subplots_adjust(hspace=.32)
save(fig, "a4039_spread.png", "作成者が置いた架空の地面（記事4039。乱数の種 4039。800枚の地面400枚×50回。棒の幅は0.1倍）", y=.01)
(RES / f"a{NO}_main.json").write_text(json.dumps(tidy(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("秒", round(time.time() - T0))
