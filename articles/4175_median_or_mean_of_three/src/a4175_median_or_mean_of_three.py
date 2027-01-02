"""記事4175：3回数えた数の真ん中・平均は、見落としが二重の何倍になると、1回だけよりぴったり合う回が減るか"""
import csv, json
from math import comb
from common import *

NO = 4175
SOURCE = "出典：作成者が置いた架空のデータ（記事4175）。見落としと二重を合わせた割合は、300個の平均で0.6%"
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


def split(q, scale=1.):
    """見落としが二重の q 倍。足した割合は変えない。割合に掛ける倍率を返す"""
    return 2 * q / (1 + q) * scale, 2 / (1 + q) * scale


def three(rng, q, runs=RUNS, n=ITEMS, scale=1.):
    return np.stack([count_error(rng, runs, n, *split(q, scale)) for _ in range(3)], 1)


def written(c):
    """1回だけ・3回の真ん中・3回の平均（四捨五入）の外れ"""
    return c[:, 0], np.median(c, 1).astype(int), np.floor(c.sum(1) / 3 + .5).astype(int)


def look(c):
    w = written(c)
    return [(x == 0).mean() * 100 for x in w] + [np.abs(x).mean() for x in w]


def exact(q, n=ITEMS, scale=1., times=3, flat=False):
    """乱数を使わない表。ぴったり合う割合（%）：1回だけ・times回の真ん中・times回の平均"""
    a, b = split(q, scale); r = np.full(n, .003) if flat else rate(n); p = error_table(r * a, r * b); F = np.cumsum(p); need = times // 2 + 1
    med = sum(comb(times, k) * F ** k * (1 - F) ** (times - k) for k in range(need, times + 1))
    t = p
    for _ in range(times - 1): t = np.convolve(t, p)
    mid = len(t) // 2
    return p[60] * 100, np.diff(np.r_[0, med])[60] * 100, t[mid - need + 1:mid + need].sum() * 100


TOP = 60.
def border(i, **k):
    """1回だけより少なくなる境目（見落とし÷二重）。TOP 倍でも減らなければ None"""
    lo, hi = 1., TOP; e = exact(hi, **k)
    if e[i] > e[0]: return None
    for _ in range(34):
        m = (lo + hi) / 2; e = exact(m, **k)
        if e[i] > e[0]: lo = m
        else: hi = m
    return lo


check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]

# 主な値
QS = (1, 1.5, 2, 2.5, 3, 4, 5, 10); got = {}; rows = []; keep = {}
for q in (*QS, 1 / 5):
    c = three(rng_of(), q); got[q] = look(c); rows.append([q, *got[q], *exact(q)])
    if q in (1, 5): keep[q] = written(c)
    if q in (1, 3, 4, 5):
        w = [(x == 0) * 1. for x in written(c)]
        OUT[f"gap_from_one_count_ratio_{q}"] = {"median": [(w[1] - w[0]).mean() * 100, half_width(w[1] - w[0]) * 100], "mean": [(w[2] - w[0]).mean() * 100, half_width(w[2] - w[0]) * 100]}
HEAD = ["one", "median", "mean"]
write_csv(RES / "by_ratio.csv", ["missed_over_double", *[f"{h}_right_pct" for h in HEAD], *[f"{h}_off_mean" for h in HEAD], *[f"{h}_right_table_pct" for h in HEAD]], rows)
OUT["by_ratio"] = {nice(r[0], 1): r[1:] for r in rows}
again = []
for j in range(1, 6):
    g = rng_of(j); again.append(look(three(g, 1))[:3] + look(three(g, 5))[:3])
OUT["remake_right_pct"] = {f"{q}倍・{h}": [min(c), max(c)] for (q, h), c in zip([(q, h) for q in (1, 5) for h in ("1回", "真ん中", "平均")], zip(*again))}

# 境目（表）
bs = []
for name, k in (("主な場（300個、合わせて0.6%）", {}), ("合わせて0.2%", dict(scale=1 / 3)), ("合わせて0.4%", dict(scale=2 / 3)), ("合わせて1.0%", dict(scale=5 / 3)),
                ("100個", dict(n=100)), ("200個", dict(n=200)), ("500個", dict(n=500)), ("1,000個", dict(n=1000)), ("いつも同じ割合", dict(flat=True)), ("5回数える", dict(times=5))):
    bs.append([name, border(1, **k), border(2, **k), exact(1, **k)[0]])
write_csv(RES / "border.csv", ["rule", "median_border_ratio", "mean_border_ratio", "one_right_pct_at_ratio_1"], [[("60倍でも減らない" if v is None else v) for v in r] for r in bs])
OUT["border"] = {r[0]: r[1:3] for r in bs}
lo, hi = 1., 3.
for _ in range(30):
    m = (lo + hi) / 2; e = exact(m)
    if e[2] > e[1]: lo = m
    else: hi = m
OUT["ratio_when_median_passes_mean"] = lo
five = [exact(q, times=5) for q in (1, 2, 3, 4, 5)]
OUT["five_counts_right_pct"] = {str(q): f for q, f in zip((1, 2, 3, 4, 5), five)}
# 境目の両側を、別の乱数で数えて確かめる（3通り、各20万回）
side = []
for q in (2.8, 3.2, 3.7, 4.4):
    for j in (11, 12, 13):
        w = [(x == 0) * 1. for x in written(three(rng_of(j), q))]
        side.append([q, j, (w[1] - w[0]).mean() * 100, half_width(w[1] - w[0]) * 100, (w[2] - w[0]).mean() * 100, half_width(w[2] - w[0]) * 100])
write_csv(RES / "both_sides_of_border.csv", ["missed_over_double", "remake", "median_minus_one_points", "median_range", "mean_minus_one_points", "mean_range"], side)
OUT["both_sides_of_border"] = side

NAMES = ("1回だけ", "3回の真ん中", "3回の平均（四捨五入）"); COLS = (BLUE, GREEN, PURPLE)
# 図1：比とぴったり
fine = np.linspace(1, 10, 91); line = [[q, *exact(q)] for q in fine]; t = np.array(line)
write_csv(DATA / "right_by_ratio_table.csv", ["missed_over_double", *[f"{h}_right_pct" for h in HEAD]], line)
fig, ax = plt.subplots(figsize=(8.2, 5))
for i, (nm, c) in enumerate(zip(NAMES, COLS)):
    ax.plot(t[:, 0], t[:, i + 1], color=c, lw=2, label=nm); ax.scatter(QS, [got[q][i] for q in QS], color=c, edgecolor=INK, lw=.5, s=34, zorder=3)
for i, (dx, dy, ha) in zip((2, 1), ((.15, 9, "left"), (.5, 5.5, "left"))):
    b = OUT["border"]["主な場（300個、合わせて0.6%）"][i - 1]; y = exact(b)[0]
    ax.annotate(f"{NAMES[i][:6].rstrip('（')}は\n約{r1(b)}倍で逆になる", (b, y), (b + dx, y + dy), ha=ha, fontsize=10, color=COLS[i], arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
ax.set_xlim(.8, 10.2); ax.set_ylim(0, 54); ax.set_xticks(range(1, 11)); ax.set_xlabel("見落としは二重の何倍か（合わせた割合は同じ）"); ax.set_ylabel("ぴったり合う回（%）")
ax.set_title("見落としに片寄るほど、3回数える得は減って逆になる（線は表の値、点は数えた値）", fontsize=12); ax.legend(frameon=False, loc="upper right")
save(fig, "a4175_right_by_ratio.png", SOURCE)

# 図2：書いた数の散らばり
ks = np.arange(-6, 5); fig, axs = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True); rec = []
for ax, q, ti in zip(axs, (1, 5), ("見落としと二重が同じ：3回の方が300個に集まる", "見落としが二重の5倍：3回は、少ない方へずれた所に集まる")):
    for i, (nm, c) in enumerate(zip(NAMES, COLS)):
        v = [(keep[q][i] == k).mean() * 100 for k in ks]; rec += [[q, nm, 300 + int(k), y] for k, y in zip(ks, v)]
        ax.bar(ks + (i - 1) * .27, v, .26, color=c, label=nm)
    ax.set_title(ti, fontsize=11.5); ax.set_ylabel("20万回のうち（%）"); ax.set_ylim(0, 55)
axs[0].legend(frameon=False, loc="upper left", fontsize=10); axs[1].set_xticks(ks, [str(300 + k) for k in ks]); axs[1].set_xlabel("紙に書いた数（本当は300個）")
save(fig, "a4175_written_numbers.png", SOURCE, y=.02)
write_csv(DATA / "written_numbers.csv", ["missed_over_double", "way", "written", "pct"], rec)

# 図3：個数と境目
ns = [150, 175, 200, 225, 250, 275, 300, 350, 400, 500, 600, 700, 800, 900, 1000]; bd = [[n, border(1, n=n), border(2, n=n)] for n in ns]
write_csv(DATA / "border_by_items.csv", ["items", "median_border_ratio", "mean_border_ratio"], [[("60倍でも減らない" if v is None else v) for v in r] for r in bd])
fig, ax = plt.subplots(figsize=(8.2, 4.6))
for i, c, nm in ((1, GREEN, NAMES[1]), (2, PURPLE, NAMES[2])):
    p = [(r[0], r[i]) for r in bd if r[i] is not None and r[i] <= 12]; ax.plot(*zip(*p), color=c, marker="o", ms=4.5, lw=2, label=nm)
ax.axvline(300, color=INK, ls=":", lw=1); ax.text(308, 9.6, "300個", fontsize=10)
ax.set_xlim(100, 1020); ax.set_ylim(0, 10.3); ax.axhline(1, color=GRAY, lw=.8); ax.text(1015, 1.12, "見落としと二重が同じ", ha="right", fontsize=9, color=INK)
ax.set_xlabel("箱の中の個数"); ax.set_ylabel("1回だけより減る境目（見落とし÷二重）")
ax.set_title("個数が多い箱ほど、少しの片寄りで逆になる（表の値）", fontsize=12.5); ax.legend(frameon=False, loc="upper right")
save(fig, "a4175_border_by_items.png", SOURCE)

(RES / "a4175_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
