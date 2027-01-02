"""記事4033：地面の1点を出すためにどかす葉の枚数と、その点の真上にある葉の枚数を比べる"""
import csv, json
from math import hypot
import common
from common import *
NO, POINTS, OUT = 4033, 25, {}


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


def checked_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def one_ground(rng, n, loose=1.0, gather=False, side=100.0, **kw):
    """1枚の地面の、点ごとの（真上の枚数, どかす枚数, 真上の葉にじかに乗った葉までの枚数）"""
    leaves = drop(rng, n, **kw)
    if gather:                                              # 真ん中に寄って落ちる（縦横の標準偏差25cm。端を出たら反対側へ）
        leaves[:, :2] = (50 + rng.normal(0, 25, (n, 2))) % 100
    x, y = rng.uniform(0, side, (2, POINTS)); on = covers(leaves, x, y); judge = leaves.copy()
    judge[:, 2:4] *= loose                                  # 半径を縮めて重なりを決める＝浅い重なりは引き抜けると見る
    hit = overlaps(judge); up = np.triu(hit, 1)             # up[i, j]：あとの葉 j が葉 i に乗っている
    direct = on | ((up.T.astype(np.float32) @ on.astype(np.float32)) > 0)
    return on.sum(0), must_move(hit, on).sum(0), direct.sum(0)


def count(n, grounds, remake=0, side=100.0, **kw):
    common.SIDE = side
    a = np.array([one_ground(ground_rng(NO, g, remake), n, side=side, **kw) for g in range(grounds)], float)   # 地面×3×点
    common.SIDE = 100.0
    return a


def times(a):
    return a[:, 1].sum() / a[:, 0].sum()


def summary(a):
    """倍＝どかす枚数の合計÷真上の枚数の合計。±は地面1枚を1つの単位にした1.96×標準誤差"""
    k = len(a); d, m = a[:, 0], a[:, 1]; q = times(a); x, y = d.ravel(), m.ravel(); on = x > 0
    se = lambda v: 1.96 * v.std(ddof=1) / np.sqrt(k)
    return {"grounds": k, "points": x.size, "above_mean": d.mean(), "move_mean": m.mean(), "move_pm": se(m.mean(1)), "times": q,
            "times_pm": se(m.mean(1) - q * d.mean(1)) / d.mean(), "direct_mean": a[:, 2].mean(), "move_median": np.median(y),
            "move_90pct": np.quantile(y, .9, method="inverted_cdf"), "move_max": y.max(), "covered_points_pct": 100 * on.mean(),
            "above_mean_covered": x[on].mean(), "move_mean_covered": y[on].mean(), "move_median_covered": np.median(y[on]),
            "mean_of_point_times": (y[on] / x[on]).mean(), "same_number_pct_of_covered": 100 * (y[on] == x[on]).mean(),
            "ten_times_or_more_pct_of_covered": 100 * (y[on] >= 10 * x[on]).mean()}


def slow_check(n, grounds):
    """別の作り：点の真上の葉を1枚ずつたどり、乗っている葉を先に本当に取り除いていく。食い違った点の数を返す"""
    bad = total = 0
    gap = lambda p, q: min(abs(p - q), 100 - abs(p - q))
    for g in range(grounds):
        rng = ground_rng(NO, g); leaves = drop(rng, n); px, py = rng.uniform(0, SIDE, (2, POINTS))
        fast = one_ground(ground_rng(NO, g), n); spot = [(float(a), float(b)) for a, b in leaves[:, :2]]
        for p in range(POINTS):
            gone = set()

            def lift(i):
                for j in range(i + 1, n):
                    if j not in gone and hypot(gap(spot[i][0], spot[j][0]), gap(spot[i][1], spot[j][1])) < 6: lift(j)
                gone.add(i)
            above = [i for i in range(n) if hypot(gap(spot[i][0], px[p]), gap(spot[i][1], py[p])) <= 3]
            for i in above:
                if i not in gone: lift(i)
            bad += len(above) != fast[0][p] or len(gone) != fast[1][p]; total += 1
    return {"leaves": n, "points": total, "different": int(bad)}


# ---- 数える ----
OUT["field_check"] = checked_field()
COUNTS = (200, 400, 800); main, wide = {}, {}
for n in COUNTS:
    a = count(n, 200); main[n] = a; s = summary(a); s["above_formula"] = mean_layers(n)
    z = [count(n, 200, r) for r in range(1, 6)]
    s["remake_times"] = [min(map(times, z)), max(map(times, z))]; s["remake_move"] = [min(v[:, 1].mean() for v in z), max(v[:, 1].mean() for v in z)]
    s["remake_inside"] = s["remake_times"][0] <= s["times"] <= s["remake_times"][1]
    OUT.setdefault("main", {})[n] = s
    OUT.setdefault("other_seed_1000", {})[n] = summary(count(n, 1000, 9))
x, y = main[400][:, 0].ravel(), main[400][:, 1].ravel()
OUT["by_above_400"] = {v: {"points": int((x == v).sum()), "move_mean": y[x == v].mean(), "same_number_pct": 100 * (y[x == v] == v).mean()} for v in range(1, 6)}
WAYS = [("半径0.9倍で重なりを決める", dict(loose=.9), 100), ("半径0.8倍で重なりを決める", dict(loose=.8), 100), ("半径0.5倍で重なりを決める", dict(loose=.5), 100),
        ("真ん中に寄って落ちる", dict(gather=True), 100), ("4対1の細長い葉", dict(kind="long"), 100), ("半径2cmと4cmが半分ずつ", dict(kind="mixed"), 100)]
rows = []
for name, kw, k in WAYS:
    for n in COUNTS: rows.append((name, n, summary(count(n, k, **kw))))
for side, k in ((50., 200), (200., 30)):
    for n in COUNTS: rows.append((f"地面が{side / 100:g}m四方（1平方mの枚数は同じ）", n, summary(count(int(n * (side / 100) ** 2), k, side=side))))
OUT["variants"] = [{"way": w, "leaves_per_m2": n, **s} for w, n, s in rows]
KEYS = ["grounds", "above_mean", "move_mean", "move_pm", "times", "times_pm", "move_median", "move_90pct", "mean_of_point_times"]
write_csv(RES / "times_by_way.csv", ["way", "leaves_per_m2"] + KEYS,
          [["主な置き方", n] + [OUT["main"][n][q] for q in KEYS] for n in COUNTS] + [["主な置き方・別の種", n] + [OUT["other_seed_1000"][n][q] for q in KEYS] for n in COUNTS]
          + [[w, n] + [s[q] for q in KEYS] for w, n, s in rows])
OUT["slow_check"] = [slow_check(200, 20), slow_check(400, 20)]
write_csv(DATA / "points_400.csv", ["ground", "point", "above", "move"], [[g, p, int(main[400][g, 0, p]), int(main[400][g, 1, p])] for g in range(200) for p in range(POINTS)])

# ---- 図1：平均の枚数 ----
SOURCE = "作成者が置いた架空の地面（記事4033。乱数の種 4033。地面200枚×25点）"
fig, ax = plt.subplots(figsize=(7.4, 4.3)); at = np.arange(3)
for dx, key, c, lab in ((-.2, "above_mean", BLUE, "点の真上にある葉"), (.2, "move_mean", BROWN, "どかす葉（真上の葉も含む）")):
    v = [OUT["main"][n][key] for n in COUNTS]; ax.bar(at + dx, v, .38, color=c, label=lab)
    for i, q in enumerate(v): ax.text(i + dx, q + .3, f"{round_half_up(q, 2):.2f}枚", ha="center", fontsize=10)
for i, n in enumerate(COUNTS): ax.text(i, 21.4, f"{round_half_up(OUT['other_seed_1000'][n]['times'], 1):.1f}倍", ha="center", fontsize=12, fontweight="bold")
ax.set_xticks(at, [f"{n}枚" for n in COUNTS]); ax.set_xlabel("1m四方に落ちた葉"); ax.set_ylabel("1つの点あたりの平均（枚）"); ax.set_ylim(0, 23.5)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, .9)); ax.set_title("どかす葉は、葉が増えるほど、真上の葉より速く増える（倍は別の種1,000枚）", fontsize=12)
save(fig, "a4033_above_and_move.png", SOURCE)

# ---- 図2：どかす枚数の散らばり（400枚） ----
s = OUT["main"][400]; fig, ax = plt.subplots(figsize=(7.4, 4.1)); h = np.bincount(y.astype(int)) / len(y) * 100; ax.bar(range(len(h)), h, color=BROWN, width=.85)
for q, st, lab in ((s["move_median"], ":", f"真ん中の値 {s['move_median']:.0f}枚"), (s["move_mean"], "-", f"平均 {round_half_up(s['move_mean'], 2):.2f}枚"), (s["move_90pct"], "--", f"90%点 {s['move_90pct']:.0f}枚")): ax.axvline(q, color=INK, lw=1.5, ls=st, label=lab)
ax.set_xlabel("1点を出すためにどかす葉（枚）"); ax.set_ylabel("点の割合（%）"); ax.set_xlim(-.8, 38); ax.legend(frameon=False)
ax.set_title("400枚の地面：葉のない点が約3割、20枚を超える点もある", fontsize=12.5)
save(fig, "a4033_spread_400.png", SOURCE + "。5,000点")

# ---- 図3：1つの点の例 ----
found = None
for g in range(200):                                        # 真上1枚・どかす4枚（400枚の平均を丸めた数）で、地面の真ん中寄りにある最初の点
    rng = ground_rng(NO, g); leaves = drop(rng, 400); px, py = rng.uniform(0, SIDE, (2, POINTS)); on = covers(leaves, px, py); go = must_move(overlaps(leaves), on)
    for p in range(POINTS):
        if on[:, p].sum() == 1 and go[:, p].sum() == 4 and 20 < px[p] < 80 and 20 < py[p] < 80: found = (g, p); break
    if found: break
OUT["example"] = {"ground": g, "point": p, "x_cm": px[p], "y_cm": py[p], "above": int(on[:, p].sum()), "move": int(go[:, p].sum())}
fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.9))
for k, ax in enumerate(axes):
    keep = np.ones(400, bool) if k == 0 else ~go[:, p]
    draw_ground(ax, leaves[keep], np.where(go[:, p], BROWN, LIGHT)[keep], lw=.9); ax.set_xlim(px[p] - 13, px[p] + 13); ax.set_ylim(py[p] - 13, py[p] + 13)
    ax.plot(px[p], py[p], "x", color=INK, ms=11, mew=2.5, zorder=20); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(("どかす前", "4枚どかしたあと")[k], fontsize=12)
q = leaves[np.nonzero(on[:, p])[0][0]]; axes[0].add_patch(plt.Circle(q[:2], 3, fill=False, ec=INK, lw=2.2, zorder=19))
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="x", color=INK, ls="", ms=9, mew=2.5, label="出したい点"), Line2D([], [], marker="o", color=BROWN, ls="", ms=11, label="どかす葉"),
                    Line2D([], [], marker="o", mfc="none", mec=INK, mew=2, ls="", ms=11, label="点の真上の葉（どかす葉の1枚）"), Line2D([], [], marker="o", color=LIGHT, ls="", ms=11, label="どかさない葉")],
           loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .0))
fig.suptitle("真上の葉は1枚でも、その上に乗った葉から順に、4枚どかす点の例（26cm四方）", fontsize=12.5, y=.98)
save(fig, "a4033_one_point.png", "作成者が置いた架空の地面（記事4033。乱数の種 4033）。400枚の地面で、真上1枚・どかす4枚（平均を丸めた数）になった最初の点", y=.0)
(RES / "a4033_main.json").write_text(json.dumps(tidy(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
