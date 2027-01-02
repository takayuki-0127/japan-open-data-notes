"""記事4176：3回数えた数のうち近い2つだけを平均するのと、3つ全部を平均するのとで、外れはどちらが大きいか"""
import csv, json
from common import *

NO = 4176
SOURCE = "出典：作成者が置いた架空のデータ（記事4176）。見落としも二重も、置いた割合は300個の平均で0.3%"
OUT = {}


def rng_of(k=0):
    return np.random.default_rng([NO, 1] if k == 0 else [NO * 100 + k, 1])


def nice(x, nd=4):
    if isinstance(x, dict): return {str(k): nice(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [nice(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return round_half_up(x, nd)
    return x


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([nice(r) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert all(len(r) == len(head) for r in csv.reader(f))


def r1(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def closest_two(s):
    """小さい順に並べた3つから、間の狭い方の2つの平均。両側の間が同じなら真ん中の数"""
    lo, hi = s[:, 1] - s[:, 0], s[:, 2] - s[:, 1]
    return np.where(lo < hi, (s[:, 0] + s[:, 1]) / 2, np.where(hi < lo, (s[:, 1] + s[:, 2]) / 2, s[:, 1]))


def three(rng, n, runs=RUNS, mx=1., dx=1.):
    return np.stack([count_error(rng, runs, n, mx, dx) for _ in range(3)], 1)


WAYS = ("one", "mean_of_two", "closest_two", "mean_of_three", "median")
def look(c):
    s = np.sort(c, 1).astype(float); near = closest_two(s)
    a = [np.abs(x) for x in (c[:, 0], (c[:, 0] + c[:, 1]) / 2, near, c.mean(1), s[:, 1])]; df = a[2] - a[3]
    return {**dict(zip(WAYS, [x.mean() for x in a])), "closest_minus_three": df.mean(), "range": half_width(df),
            "closest_worse_pct": (df > 1e-9).mean() * 100, "closest_better_pct": (df < -1e-9).mean() * 100,
            "gap_of_closest_two": np.minimum(s[:, 1] - s[:, 0], s[:, 2] - s[:, 1]).mean(), "gap_of_any_two": np.abs(c[:, 0] - c[:, 1]).mean()}


def exact(n, mx=1., dx=1.):
    """乱数を使わない表。1回の外れの割合から、3つの数の組を全部並べて重みを付けて足す"""
    r = rate(n); p = error_table(r * mx, r * dx); k = np.flatnonzero(p > 1e-9); v, w = (k - 60).astype(float), p[k] / p[k].sum()
    a, b, c = np.meshgrid(v, v, v, indexing="ij"); s = np.sort(np.stack([a.ravel(), b.ravel(), c.ravel()], 1), 1); q = np.einsum("i,j,k->ijk", w, w, w).ravel()
    return {"closest_two": (np.abs(closest_two(s)) * q).sum(), "mean_of_three": (np.abs(s.mean(1)) * q).sum(), "median": (np.abs(s[:, 1]) * q).sum()}


def gap(n, **k):
    e = exact(n, **k); return e["closest_two"] - e["mean_of_three"]


check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]

# 主な値と作り直し
NS = (100, 300, 1000); keep = {}; OUT["main"] = {}
for n in NS:
    c = three(rng_of(), n, RUNS if n < 1000 else RUNS // 2); OUT["main"][str(n)] = {**look(c), "table": exact(n)}
    if n == 300: keep[n] = c
again = {n: [] for n in (300, 1000)}
for j in range(1, 6):
    g = rng_of(j)
    for n in (300, 1000): again[n].append(look(three(g, n, 60000)))
OUT["remake"] = {str(n): {k: [min(x[k] for x in v), max(x[k] for x in v)] for k in ("closest_two", "mean_of_three", "closest_minus_three")} for n, v in again.items()}

# 決まりを変える（各6万回）
RULES = (("割合を3分の1（300個の平均0.1%）", 1 / 3, 1 / 3), ("割合を3分の5倍（300個の平均0.5%）", 5 / 3, 5 / 3), ("見落とし0.4%・二重0.2%", 4 / 3, 2 / 3),
         ("見落とし0.5%・二重0.1%", 5 / 3, 1 / 3), ("見落とし0.6%だけ", 2., 0.))
rows = []
for n in (300, 1000):
    for nm, a, b in RULES:
        v = look(three(rng_of(), n, 60000, a, b)); rows.append([n, nm, *[v[k] for k in WAYS], v["closest_minus_three"], v["range"], gap(n, mx=a, dx=b)])
    for nm, h in (("6%の回だけ10個ずれる", .03), ("20%の回だけ10個ずれる", .1)):
        g = rng_of(); c = three(g, n, 60000); u = g.random(c.shape); c = c + 10 * (u < h) - 10 * (u > 1 - h); v = look(c)
        rows.append([n, nm, *[v[k] for k in WAYS], v["closest_minus_three"], v["range"], "表なし"])
write_csv(RES / "by_rule.csv", ["items", "rule", *[f"{k}_off_mean" for k in WAYS], "closest_minus_three", "range", "closest_minus_three_table"], rows)
OUT["by_rule"] = {f"{r[0]}個・{r[1]}": r[2:] for r in rows}

# 近い2つと3つの平均が並ぶ個数（表）と、その両側（数える）
def border(**k):
    lo, hi = 50, 1000
    while hi - lo > 1:
        m = (lo + hi) // 2
        if gap(m, **k) > 0: hi = m
        else: lo = m
    return hi
OUT["items_when_closest_gets_worse"] = {"平均0.3%": border(), "割合を3分の1": border(mx=1 / 3, dx=1 / 3), "割合を3分の5倍": border(mx=5 / 3, dx=5 / 3)}
b = OUT["items_when_closest_gets_worse"]["平均0.3%"]; OUT["both_sides_of_border"] = {}
for n in (b - 30, b + 30):
    v = [look(three(rng_of(j), n, 100000)) for j in (11, 12, 13)]; OUT["both_sides_of_border"][f"{n}個"] = [[x["closest_minus_three"], x["range"]] for x in v]
ns = [50, 75, 100, 125, 150, 175, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000]
curve = [[n, gap(n, mx=1 / 3, dx=1 / 3), gap(n), gap(n, mx=5 / 3, dx=5 / 3)] for n in ns]
write_csv(DATA / "closest_minus_three_by_items.csv", ["items", "rate_third", "rate_main", "rate_five_thirds"], curve)

# 近い2つの差の大きさごとの外れ（300個）
c = keep[300]; s = np.sort(c, 1).astype(float); d = np.minimum(s[:, 1] - s[:, 0], s[:, 2] - s[:, 1]).astype(int); near, full = np.abs(closest_two(s)), np.abs(s.mean(1)); by = []
for k in (0, 1, 2):
    z = d == k; by.append([str(k), z.mean() * 100, near[z].mean(), full[z].mean()])
z = d >= 3; by.append(["3以上", z.mean() * 100, near[z].mean(), full[z].mean()])
write_csv(RES / "by_gap_300.csv", ["gap_of_closest_two", "share_pct", "closest_two_off_mean", "mean_of_three_off_mean"], by); OUT["by_gap_300"] = by
far = s[:, 2] - s[:, 0]; lone = []
for lab, z in (("3つとも同じ", far == 0), ("離れた1つが2個まで", (far > 0) & (np.maximum(s[:, 1] - s[:, 0], s[:, 2] - s[:, 1]) <= 2)), ("離れた1つが3個以上", np.maximum(s[:, 1] - s[:, 0], s[:, 2] - s[:, 1]) >= 3)):
    lone.append([lab, z.mean() * 100, near[z].mean(), full[z].mean()])
write_csv(RES / "by_far_one_300.csv", ["farthest_gap", "share_pct", "closest_two_off_mean", "mean_of_three_off_mean"], lone); OUT["by_far_one_300"] = lone

NAME = dict(zip(WAYS, ("1回だけ", "2回の平均", "近い2つの平均", "3つの平均", "3つの真ん中"))); COL = dict(zip(WAYS, (BLUE, LIGHT, ORANGE, PURPLE, GREEN)))
# 図1：外れの平均
fig, ax = plt.subplots(figsize=(8.6, 4.8)); w = .16
for i, k in enumerate(WAYS):
    v = [OUT["main"][str(n)][k] for n in NS]; x = np.arange(3) + (i - 2) * w; ax.bar(x, v, w * .94, color=COL[k], label=NAME[k])
    for a, y in zip(x, v): ax.text(a, y + .03, r1(y), ha="center", fontsize=8.5)
ax.set_xticks(range(3), ["100個", "300個", "1,000個"]); ax.set_ylim(0, 2.6); ax.set_ylabel("外れの平均（個）")
ax.set_title("近い2つの平均の外れは、100個では3つの平均より小さく、300個・1,000個では大きい", fontsize=11.5); ax.legend(frameon=False, loc="upper left")
save(fig, "a4176_off_mean.png", SOURCE)

# 図2：差と個数
t = np.array(curve); fig, ax = plt.subplots(figsize=(8.2, 4.7))
for i, ls, c, lw, nm in ((3, "--", GRAY, 1.6, "割合を3分の5倍"), (2, "-", ORANGE, 2.4, "主な場（300個の平均0.3%）"), (1, ":", GRAY, 2, "割合を3分の1")): ax.plot(t[:, 0], t[:, i], color=c, ls=ls, lw=lw, label=nm)
for n in NS: ax.scatter(n, OUT["main"][str(n)]["closest_minus_three"], color=ORANGE, edgecolor=INK, s=44, zorder=3)
ax.axhline(0, color=INK, lw=1); ax.text(1010, .012, "上：近い2つの方が外れる", ha="right", fontsize=9); ax.text(1010, -.045, "下：近い2つの方が外れない", ha="right", fontsize=9)
ax.annotate(f"約{b}個で並ぶ", (b, 0), (70, .17), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
ax.set_xlim(40, 1020); ax.set_xlabel("箱の中の個数"); ax.set_ylabel("外れの平均の差（近い2つ−3つ全部、個）")
ax.set_title("どちらが外れるかは、個数で入れかわる（線は表の値、点は数えた値）", fontsize=12); ax.legend(frameon=False, loc="upper left")
save(fig, "a4176_difference_by_items.png", SOURCE)

# 図3：決まりを変えた差
lab = ["主な場"] + [r[1].replace("（", "\n（").replace("・", "\n") for r in rows[:7]]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 5), sharey=True)
for ax, n, k in zip(axs, (300, 1000), (0, 7)):
    v = [OUT["main"][str(n)]["closest_minus_three"]] + [r[7] for r in rows[k:k + 7]]
    ax.barh(range(8), v, color=[ORANGE] + [GRAY] * 7, height=.64); ax.axvline(0, color=INK, lw=1)
    for i, y in enumerate(v): ax.text(y + (.015 if y > 0 else -.015), i, f"{'+' if y > 0 else '−'}{r1(abs(y))}", va="center", ha="left" if y > 0 else "right", fontsize=9)
    ax.set_xlim(-.86, .86); ax.set_title(f"{n:,}個", fontsize=12); ax.set_xlabel("近い2つ−3つ全部（外れの平均、個）", fontsize=10)
axs[0].set_yticks(range(8), lab, fontsize=9); axs[0].invert_yaxis(); fig.suptitle("決まりを変えると向きが変わる（右へ伸びる棒は、近い2つの方が外れる）", fontsize=12.5, y=.99)
save(fig, "a4176_change_rules.png", SOURCE, y=.01)

(RES / "a4176_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
