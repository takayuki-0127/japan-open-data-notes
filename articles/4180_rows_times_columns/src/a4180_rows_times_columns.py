"""記事4180：12列×25個に並べ、縦と横を1回ずつ数えて掛け、空いた所を数えて引く。
空きが何か所から、1個ずつ数えるより、ぴったり合う回が少なくなるかを数える"""
import csv, json
from common import *

NO = 4180
SOURCE = "出典：作成者が置いた架空のデータ（記事4180）。見落としも二重も、置いた割合は300個の平均で0.3%"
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


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def look(err):
    """数えた回のまとめ：ぴったり%と±、外れの平均と±、5個以上%、10個以上%"""
    e = np.asarray(err); s = summary(e)
    return {"exact_pct": s["exact_pct"], "exact_range": half_width(e == 0) * 100, "mean_off": s["mean_off"],
            "off_range": half_width(np.abs(e)), "off5_pct": s["off5_pct"], "off10_pct": s["off10_pct"]}


def of_table(p):
    """外れの割合の並び（真ん中がぴったり）のまとめ"""
    a = np.abs(np.arange(len(p)) - len(p) // 2)
    return {"exact_pct": p[a == 0].sum() * 100, "mean_off": (a * p).sum(), "off5_pct": p[a >= 5].sum() * 100, "off10_pct": p[a >= 10].sum() * 100}


def halfway(f, lo, hi, turns=40):
    """f が正から負へ変わる所を、半分ずつせばめて探す"""
    for _ in range(turns):
        mid = (lo + hi) / 2
        if f(mid) > 0: lo = mid
        else: hi = mid
    return (lo + hi) / 2


FLAT, GENTLE, STEEP = dict(first=.003, last=.003), dict(first=.002, last=.004), dict(first=.0005, last=.0055)
THIRD, MORE = dict(first=.001 / 3, last=.005 / 3), dict(first=.005 / 3, last=.025 / 3)
RULES = [("割合を3分の1に（平均0.1%）", THIRD), ("主な場（0.1→0.5%、平均0.3%）", {}), ("割合を3分の5倍に（平均0.5%）", MORE),
         ("いつも0.3%", FLAT), ("0.2→0.4%", GENTLE), ("0.05→0.55%", STEEP)]

check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]
from math import comb

RUNS_GRID = 100_000
GAPS = (0, 3, 6, 12, 18, 24, 30, 48)


def grid(rng, gaps, runs=RUNS_GRID, rows=12, cols=25, skip=.02, join=.5, times=1, **kw):
    """空きを gaps か所でたらめに置き、縦と横を1回ずつ数えて掛け、空きを数えて引く。空き1つは skip で見すごす。
    横に続いた空きは、つなぎ目ごとに join の割合で1つに見る。times=2 は空きを2回数えて多い方を使う。（外れ、少なく見た空き）"""
    a = count_error(rng, runs, rows, **kw); b = count_error(rng, runs, cols, **kw); lost = np.zeros((times, runs), int)
    if gaps:
        for s in range(0, runs, 20000):
            t = min(runs, s + 20000); g = np.zeros((t - s, rows * cols), bool)
            np.put_along_axis(g, np.argpartition(rng.random(g.shape), gaps - 1, 1)[:, :gaps], True, 1)
            h = g.reshape(-1, rows, cols); j = (h[:, :, 1:] & h[:, :, :-1]).sum((1, 2))
            for i in range(times): lost[i, s:t] = rng.binomial(j, join)
        for i in range(times): lost[i] += rng.binomial(gaps - lost[i], skip)
    lost = lost.min(0)
    return (rows + a) * (cols + b) - rows * cols + lost, lost


def grid_slow(rng, gaps, runs):
    """別の作り：1か所ずつ見て数える（空きの続きを、列の左から順にたどる）"""
    bad = lost_all = 0; r, c = rate(12), rate(25)
    for _ in range(runs):
        empty = set(rng.choice(300, gaps, replace=False).tolist()); n = [0, 0]
        for i, q in enumerate((r, c)):
            for u, p in zip(rng.random(len(q)), q): n[i] += 0 if u < p else 2 if u < 2 * p else 1
        seen = 0
        for place in sorted(empty):
            if place % 25 and place - 1 in empty and rng.random() < .5: continue   # 左の空きと1つに見た
            if rng.random() >= .02: seen += 1
        bad += n[0] * n[1] - seen != 300 - gaps; lost_all += gaps - seen
    return 100 - bad / runs * 100, lost_all / runs


def joints(gaps, rows, cols):
    """でたらめに置いた空きの、横のつなぎ目の数の割合（並べ方の数え上げ）。jo[j]"""
    ways = {(0, 0): 1}
    row = [(k, k - r, comb(k - 1, r - 1) * comb(cols - k + 1, r)) for k in range(1, min(gaps, cols) + 1) for r in range(1, k + 1)] + [(0, 0, 1)]
    row = [x for x in row if x[2]]
    for _ in range(rows):
        new = {}
        for (k, j), w in ways.items():
            for k2, j2, w2 in row:
                if k + k2 <= gaps: new[k + k2, j + j2] = new.get((k + k2, j + j2), 0) + w * w2
        ways = new
    total = comb(rows * cols, gaps); out = np.zeros(gaps + 1)
    for (k, j), w in ways.items():
        if k == gaps: out[j] += w / total
    return out


def chance(n, p):
    return np.array([comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])


def lost_table(gaps, rows=12, cols=25, skip=.02, join=.5, times=1, tail=False):
    """少なく見た空きの数の割合（乱数を使わない）。tail は、空きが最後の列の終わりに続いている置き方（25か所まで）"""
    if gaps == 0: return np.ones(1)
    if tail: jo = np.zeros(gaps + 1); jo[gaps - 1] = 1
    else: jo = joints(gaps, rows, cols)
    miss = [chance(gaps - a, skip) for a in range(gaps + 1)]; out = np.zeros(gaps + 1)
    for j, w in enumerate(jo):
        if w < 1e-14: continue
        p = np.zeros(gaps + 1)
        for a, q in enumerate(chance(j, join)): p[a:] += q * miss[a]
        if times == 2: s = np.append(p[::-1].cumsum()[::-1], 0) ** 2; p = s[:-1] - s[1:]
        out += w * p
    return out


def grid_table(gaps, rows=12, cols=25, skip=.02, join=.5, times=1, tail=False, lost=None, **kw):
    """ぴったり%、外れの平均、合わない回の外れの平均（乱数を使わない）"""
    a, b = error_table(rate(rows, **kw), rate(rows, **kw), 8), error_table(rate(cols, **kw), rate(cols, **kw), 8); z = np.arange(-8, 9)
    m = ((rows + z)[:, None] * (cols + z)[None, :] - rows * cols).ravel(); w = (a[:, None] * b[None, :]).ravel()
    l = lost_table(gaps, rows, cols, skip, join, times, tail) if lost is None else lost
    e = np.abs(m[:, None] + np.arange(len(l))[None, :]); p = w[:, None] * l[None, :]; hit = p[e == 0].sum(); off = (e * p).sum()
    return {"exact_pct": hit * 100, "mean_off": off, "off_when_wrong": off / (1 - hit), "lost_gaps": float((np.arange(len(l)) * l).sum())}


def one_table(gaps, total=300, **kw):
    r = rate(total - gaps, **kw); return of_table(error_table(r, r))


LOST = {}
def border(lim=70, **kw):
    """1個ずつより、ぴったり合う回が少なくなる空きの数（表）"""
    key = tuple(kw.get(k, d) for k, d in (("rows", 12), ("cols", 25), ("skip", .02), ("join", .5), ("times", 1), ("tail", False))); ra = {k: v for k, v in kw.items() if k in ("first", "last")}
    for g in range(0, 26 if kw.get("tail") else lim + 1):
        if (key, g) not in LOST: LOST[key, g] = lost_table(g, *key)
        if grid_table(g, **{**kw, "lost": LOST[key, g]})["exact_pct"] < one_table(g, kw.get("rows", 12) * kw.get("cols", 25), **ra)["exact_pct"]: return g
    return f"{lim}か所まで少なくならない"


# 主な値
rows = []; keep = {}
for g in GAPS:
    e, l = grid(rng_of(), g); keep[g] = e; v, t = look(e), grid_table(g); o, ot = look(count_error(rng_of(), n=300 - g)), one_table(g); w = np.abs(e[e != 0])
    rows.append([g, v["exact_pct"], v["exact_range"], t["exact_pct"], v["mean_off"], t["mean_off"], w.mean(), l.mean(), t["lost_gaps"], v["off10_pct"], o["exact_pct"], o["exact_range"], ot["exact_pct"], o["mean_off"], ot["mean_off"]])
head = ["gaps", "rows_exact_pct", "rows_exact_range", "rows_exact_table", "rows_mean_off", "rows_off_table", "off_when_wrong", "gaps_missed", "gaps_missed_table", "rows_off10_pct", "one_exact_pct", "one_exact_range", "one_exact_table", "one_mean_off", "one_off_table"]
write_csv(RES / "by_gaps.csv", head, rows); OUT["by_gaps"] = {r[0]: dict(zip(head[1:], r[1:])) for r in rows}
again = [[look(grid(rng_of(k), g)[0]) for g in (0, 12, 24)] for k in range(1, 6)]
OUT["remake_range"] = {g: {h: [min(a[i][h] for a in again), max(a[i][h] for a in again)] for h in ("exact_pct", "mean_off")} for i, g in enumerate((0, 12, 24))}
w = np.abs(keep[0][keep[0] != 0]); OUT["off_sizes_no_gap_pct"] = {"12個": (w == 12).mean() * 100, "25個": (w == 25).mean() * 100, "そのほか": ((w != 12) & (w != 25)).mean() * 100, "いちばん小さい": w.min()}
w = np.abs(keep[24][keep[24] != 0]); OUT["off_sizes_24_gaps_pct"] = {"1〜4個": (w <= 4).mean() * 100, "5個以上": (w >= 5).mean() * 100}
OUT["another_way_20000_runs"] = {g: dict(zip(("exact_pct", "gaps_missed"), grid_slow(np.random.default_rng([NO, 2, g]), g, 20_000))) for g in (0, 12, 24)}

# 境目
near = [[g, grid_table(g)["exact_pct"], one_table(g)["exact_pct"]] for g in range(0, 31)]
write_csv(RES / "near_border_table.csv", ["gaps", "rows_exact_table", "one_exact_table"], near); OUT["near_border"] = {r[0]: r[1:] for r in near if 17 <= r[0] <= 22}
OUT["border_counted"] = {k: {g: look(grid(rng_of(k), g)[0])["exact_pct"] - one_table(g)["exact_pct"] for g in (19, 20)} for k in (0, 1, 2, 3)}
SETS = [("主な場（12列×25個）", {}), ("空きの見すごし0%", dict(skip=0)), ("空きの見すごし1%", dict(skip=.01)), ("空きの見すごし5%", dict(skip=.05)), ("続いた空きは必ず分けて見る", dict(join=0)), ("続いた空きは必ず1つに見る", dict(join=1)),
        ("空きが最後の列の終わりに続く", dict(tail=True)), ("空きを2回数えて多い方", dict(times=2)), ("割合を3分の1に（平均0.1%）", THIRD), ("割合を3分の5倍に（平均0.5%）", MORE), ("いつも0.3%", FLAT),
        ("15列×20個", dict(rows=15, cols=20)), ("6列×50個", dict(rows=6, cols=50)), ("10列×30個", dict(rows=10, cols=30))]
OUT["border"] = {nm: border(**kw) for nm, kw in SETS}

# 決まりを変えた値
rows = []
for nm, kw in SETS:
    ra = {k: v for k, v in kw.items() if k in ("first", "last")}
    for g in (0, 12, 24):
        t = grid_table(g, **kw); o = one_table(g, **ra); c = None if kw.get("tail") else look(grid(rng_of(), g, **kw)[0])
        rows.append([nm, g, c and c["exact_pct"], t["exact_pct"], c and c["mean_off"], t["mean_off"], o["exact_pct"], o["mean_off"]])
head = ["rule", "gaps", "rows_exact_pct", "rows_exact_table", "rows_mean_off", "rows_off_table", "one_exact_table", "one_off_table"]
write_csv(RES / "by_rule.csv", head, rows); OUT["by_rule"] = {f"{r[0]}・空き{r[1]}": dict(zip(head[2:], r[2:])) for r in rows}
ag = [[look(grid(rng_of(k), g, times=2)[0])["exact_pct"] for g in (12, 24)] for k in range(1, 6)]
OUT["gaps_twice_remake"] = {g: [min(a[i] for a in ag), max(a[i] for a in ag)] for i, g in enumerate((12, 24))}
OUT["forget_to_subtract"] = {g: look(keep[0] + g) for g in (6, 12)}

# 図1：並べ方の例
rng = np.random.default_rng([NO, 3])
while True:
    p = np.sort(rng.choice(300, 12, replace=False)); jj = [q for q in p if q % 25 and q - 1 in p]
    if len(jj) == 1: break
fig, ax = plt.subplots(figsize=(9, 4.9)); g = np.zeros(300, bool); g[p] = True; yy, xx = np.divmod(np.arange(300), 25)
ax.scatter(xx[~g], yy[~g], s=62, color=GRAY); ax.scatter(xx[g], yy[g], s=62, facecolors="white", edgecolors=INK, lw=1.1)
q = jj[0]; a, b = q % 25, q // 25; ax.add_patch(plt.Rectangle((a - 1.45, b - .45), 1.9, .9, fill=False, ec=ORANGE, lw=2.2))
ax.set_xticks([0, 4, 9, 14, 19, 24], [1, 5, 10, 15, 20, 25]); ax.set_yticks(range(12), range(1, 13)); ax.invert_yaxis(); ax.set_xlabel("1つの列の中の順（25個）"); ax.set_ylabel("列（12列）"); ax.spines[["left", "bottom"]].set_visible(False); ax.tick_params(length=0)
ax.set_title("12列×25個に並べ、空いた所（白い丸）が12か所ある箱の例\n枠の中は横に続いた空きで、5割の割合で1つに見る", fontsize=12); save(fig, "a4180_layout.png", SOURCE + "。横の続きが1組だけある並びを選んだ", y=0)
write_csv(DATA / "layout_example.csv", ["line", "place"], [[int(v // 25) + 1, int(v % 25) + 1] for v in p])

# 図2：空きの数ごと
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.6)); xs = list(range(0, 49, 2)); ty = [grid_table(g, lost=lost_table(g)) for g in xs]; oy = [one_table(g) for g in xs]; bd = OUT["border"]["主な場（12列×25個）"]
for ax, k, a, b, t in ((axs[0], "exact_pct", "rows_exact_pct", "one_exact_pct", "ぴったり合う回（%）"), (axs[1], "mean_off", "rows_mean_off", "one_mean_off", "外れの平均（個）")):
    ax.plot(xs, [v[k] for v in ty], ":", color=INK, lw=1.2, label="表の値"); ax.plot(xs, [v[k] for v in oy], ":", color=INK, lw=1.2)
    ax.plot(GAPS, [OUT["by_gaps"][g][a] for g in GAPS], "o", color=ORANGE, label="並べて掛け、空きを引く"); ax.plot(GAPS, [OUT["by_gaps"][g][b] for g in GAPS], "o", color=BLUE, label="1個ずつ数える")
    ax.set_title(t, fontsize=12); ax.set_xlabel("空いた所の数（300か所のうち）"); ax.set_xticks(range(0, 49, 6)); ax.set_ylim(0)
axs[0].axvline(bd, color=GRAY, lw=1); axs[0].text(bd + .8, 62, f"{bd}か所から\n1個ずつより少ない", fontsize=10); axs[0].legend(frameon=False, loc="upper right", fontsize=9.5)
fig.suptitle("空きが増えると、ぴったりは入れかわる。外れの平均は、この場では始めから1個ずつの方が小さい", fontsize=12.5); fig.tight_layout(); save(fig, "a4180_by_gaps.png", SOURCE)
write_csv(DATA / "by_gaps_table.csv", ["gaps", "rows_exact_table", "one_exact_table", "rows_off_table", "one_off_table"], [[g, t["exact_pct"], o["exact_pct"], t["mean_off"], o["mean_off"]] for g, t, o in zip(xs, ty, oy)])

# 図3：境目は置き方で動く
fig, ax = plt.subplots(figsize=(8.6, 5.4)); y = np.arange(len(SETS))[::-1]; v = [OUT["border"][nm] for nm, _ in SETS]
ax.barh(y, v, color=[ORANGE] + [GRAY] * (len(SETS) - 1), height=.66); ax.set_yticks(y, [nm for nm, _ in SETS], fontsize=10)
for a, b in zip(v, y): ax.text(a + .5, b, f"{a}か所", va="center", fontsize=10)
ax.set_xlabel("1個ずつより、ぴったり合う回が少なくなる空きの数"); ax.set_xlim(0, max(v) * 1.12); ax.set_title("1個ずつと入れかわる空きの数は、空きの見え方で大きく動く", fontsize=12.5); save(fig, "a4180_border.png", SOURCE)

(RES / "a4180_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
