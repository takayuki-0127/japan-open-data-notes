"""記事4161：糸の長さのぶれ0.5・1・2mmで、60秒のそろい具合と、9割以上そろう列の割合を数える"""
import csv, json
from common import *
from near_formula import near_over_pct

base = lengths_for()


def pct(hit):
    """当てはまる列の割合（%）"""
    return 100 * float(np.mean(hit))


def nice(x, nd=4):
    """json に書く形（四捨五入）"""
    if isinstance(x, dict): return {str(k): nice(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [nice(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return round_half_up(x, nd) if np.isfinite(x) else None
    return x


def write_csv(path, head, rows, nd=4):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([nice(r, nd) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert all(len(r) == len(head) for r in csv.reader(f))


def pair_sync(per, t):
    """別の作り：2個ずつの進み具合の差だけから、時刻 t のそろい具合を出す"""
    n = per.shape[1]; i, j = np.triu_indices(n, 1); f = 1 / per
    c = np.cos(2 * np.pi * (f[:, i] - f[:, j]) * t).sum(1)
    return np.sqrt(np.maximum(n + 2 * c, 0)) / n


def pair_best(per, center=TARGET, half=WINDOW, step=.05):
    return np.max([pair_sync(per, t) for t in times_around(center, half, step)], 0)


def formula(sd, phase=None):
    """式：進み具合（周）のぶれ sd から、ちょうどの時刻の、そろい具合の二乗の平均の平方根。phase はぶれなしの進み具合"""
    w = np.exp(-(2 * np.pi * np.asarray(sd)) ** 2 / 2); z = w * np.exp(2j * np.pi * (0 if phase is None else phase))
    return float(np.sqrt((len(w) + abs(z.sum()) ** 2 - (w ** 2).sum()) / len(w) ** 2))


OUT = {}
check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]
SOURCE = "出典：作成者が置いた架空のデータ（記事4161）。12個の振り子の列、1つのぶれにつき2万列"
N = 20000
ERRS = (.0005, .001, .002)
NAME = {.0005: "0.5mm", .001: "1mm", .002: "2mm"}
COL = {.0005: LIGHT, .001: BLUE, .002: PURPLE}


def line_up(z, e, **k):
    return best_sync(period(base + e * z), **k)


def short(v):
    return {"mean": v.mean(), "over_pct": pct(v >= LINE), "low10": np.quantile(v, .1), "high10": np.quantile(v, .9)}


# 主な値
z = scene_rng(4161).standard_normal((N, 12))
best, when = {}, {}
for e in ERRS:
    best[e], when[e] = line_up(z, e)
OUT["main"] = {NAME[e]: {**short(best[e]), "over_range_pct": 100 * half_range((best[e] >= LINE).mean(), N),
                         "over_count": int((best[e] >= LINE).sum())} for e in ERRS}

# ぶれの大きさを細かく
grid = {}
for e in (.0003, .0005, .0006, .0007, .0008, .0009, .001, .0012, .0015, .002, .003, .005, .01):
    v = best[e] if e in best else line_up(z, e)[0]; grid[e] = v.mean(), pct(v >= LINE)
write_csv(RES / "by_error.csv", ["error_mm", "sync_mean", "over_line_pct"], [[e * 1000, *v] for e, v in grid.items()])
lo, hi = .0005, .001
for _ in range(12):
    mid = (lo + hi) / 2
    if (line_up(z[:8000], mid)[0] >= LINE).mean() >= .5: lo = mid
    else: hi = mid
OUT["half_of_rows_error_mm"] = (lo + hi) / 2 * 1000

# 作り直し5通りと、列を増やした値
again = {e: [] for e in ERRS}
for r in range(1, 6):
    zr = scene_rng(4161, r).standard_normal((N, 12))
    for e in ERRS:
        v = line_up(zr, e)[0]; again[e].append((v.mean(), pct(v >= LINE)))
OUT["remake"] = {NAME[e]: {"mean_range": [min(a[0] for a in again[e]), max(a[0] for a in again[e])],
                           "over_pct_range": [min(a[1] for a in again[e]), max(a[1] for a in again[e])]} for e in ERRS}
OUT["more_rows_200000"] = {}
for e in ERRS:
    g = np.random.default_rng([4161, 9]); m, c = 0., 0
    for _ in range(10):
        v = line_up(g.standard_normal((N, 12)), e)[0]; m += v.sum(); c += int((v >= LINE).sum())
    OUT["more_rows_200000"][NAME[e]] = {"mean": m / (10 * N), "over_pct": 100 * c / (10 * N), "over_count": c}

# 決まりを変える
rules = [["主な場", *sum([[best[e].mean(), pct(best[e] >= LINE)] for e in ERRS], [])]]
for line in (.8, .95):
    rules.append([f"「そろう」の線を{line}にする", *sum([[best[e].mean(), pct(best[e] >= line)] for e in ERRS], [])])


def add(name, f):
    vs = [f(e) for e in ERRS]; rules.append([name, *sum([[v.mean(), pct(v >= LINE)] for v in vs], [])]); return vs


exact = dict(zip(ERRS, add("60秒ちょうどだけを見る", lambda e: sync_at(period(base + e * z), TARGET))))
add("前後0.5秒を見る", lambda e: line_up(z, e, half=.5)[0])
add("前後3秒を見る", lambda e: line_up(z, e, half=3.)[0])
u = scene_rng(4161).uniform(-np.sqrt(3), np.sqrt(3), (N, 12))
add("ぶれの形を平らにする（標準偏差は同じ）", lambda e: line_up(u, e)[0])
# 両端に寄る形：長いか短いかのどちらか（標準偏差は同じ）
two = np.where(scene_rng(4161).random((N, 12)) < .5, -1., 1.)
add("同じだけ長いか短いかのどちらか（標準偏差は同じ）", lambda e: line_up(two, e)[0])
late = []
def shifted(e):
    v, t = best_sync(period(base + .002 + e * z), half=3.); late.append(t.mean()); return v
add("12本とも2mm長いうえにぶれる（前後3秒を見る）", shifted)
OUT["all_2mm_longer_time_mean_s"] = dict(zip([NAME[e] for e in ERRS], late))
write_csv(RES / "by_rule.csv", ["rule"] + [f"{k}_{NAME[e]}" for e in ERRS for k in ("mean", "over_pct")], rules)
OUT["by_rule"] = {r[0]: r[1:] for r in rules}

# 1本だけが外れる列（ほかの11本は正しい。計算1回で決まる値）
one = []
for off in (.003, -.003, .005, -.005):
    v, t = best_sync(period(base + off * np.eye(12))); one.append([off * 1000, v.min(), v.max(), v.mean(), int((v >= LINE).sum())])
write_csv(RES / "one_string_off.csv", ["off_mm", "sync_min", "sync_max", "sync_mean", "over_line_of_12"], one)
OUT["one_string_off"] = one

# 式の見込み
def sd(e): return COUNTS * e / (2 * base)
OUT["formula_rms_at_60"] = {NAME[e]: formula(sd(e)) for e in ERRS}
OUT["counted_rms_at_60"] = {NAME[e]: np.sqrt((exact[e] ** 2).mean()) for e in ERRS}


def near_formula_pct(e):
    """近い式：そろい具合を exp(-進み具合の散らばり÷2) とみて、0.9以上になる割合を出す。
    散らばりの形は、平均と分散を合わせた「二乗の和の分布」で置きかえる"""
    s2 = (2 * np.pi * sd(e)) ** 2; n = 12; a = np.eye(n) - 1 / n
    m = a * s2; mean = np.trace(m) / n; var = 2 * np.trace(m @ m) / n ** 2
    df = 2 * mean ** 2 / var; cut = -2 * np.log(LINE) / mean * df
    x = np.linspace(0, max(cut, df) * 12, 400001)[1:]; d = np.exp((df / 2 - 1) * np.log(x) - x / 2); d /= d.sum()
    return 100 * d[x <= cut].sum()


OUT["near_formula_over_pct_at_60"] = {NAME[e]: near_formula_pct(e) for e in ERRS}
# 近い式：前後1.5秒のいちばんよい所を選べる分も入れる
write_csv(RES / "near_formula.csv", ["error_mm", "line", "near_exact_60s_pct", "near_window_pct", "counted_window_pct"],
          [[e * 1000, l, near_over_pct(sd(e), COUNTS, l, False), near_over_pct(sd(e), COUNTS, l), pct(best[e] >= l)] for e in ERRS for l in (.8, .9, .95)])

# 確かめ：時刻の刻みと、別の作り
OUT["step_check_4000rows"] = {str(s): [pct(line_up(z[:4000], e, step=s)[0] >= LINE) for e in ERRS] for s in (.02, .01, .005)}
g = np.random.Generator(np.random.MT19937(416197))
OUT["other_way_20000rows"] = {}
for e in ERRS:
    v = pair_best(period(base + e * g.standard_normal((N, 12)))); OUT["other_way_20000rows"][NAME[e]] = {"mean": v.mean(), "over_pct": pct(v >= LINE)}
OUT["other_way_same_rows_max_gap"] = float(max(np.abs(pair_best(period(base + e * z[:2000]), step=STEP) - best[e][:2000]).max() for e in ERRS))

# 図1：9割以上そろう列の割合とぶれ
xs = [e * 1000 for e in grid if e <= .003]
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(xs, [grid[e][1] for e in grid if e <= .003], color=GRAY, lw=1.5, zorder=1)
for e in grid:
    if e <= .003: ax.scatter(e * 1000, grid[e][1], s=70 if e in COL else 22, color=COL.get(e, GRAY), edgecolor=INK if e in COL else "none", lw=.6, zorder=3)
for e, (dx, dy) in zip(ERRS, ((.08, 0), (.08, 2), (.0, 7))):
    ax.text(e * 1000 + dx, grid[e][1] + dy, f"{NAME[e]}：{round_half_up(grid[e][1], 1)}%", va="center", ha="left" if dx else "center")
ax.axhline(50, color=INK, lw=.8, ls=":"); ax.text(3.0, 52, "ちょうど半分", ha="right", fontsize=9)
ax.set_xlabel("長さのぶれ（標準偏差、mm）"); ax.set_ylabel("9割以上そろう列（%）"); ax.set_ylim(0, 106); ax.set_xlim(0, 3.1)
ax.set_title("9割以上そろう列は、0.5mmから1mmの間で急に減る")
save(fig, "a4161_over_by_error.png", SOURCE)

# 図2：そろい具合の散らばり
edges = np.linspace(0, 1, 51); hist = {e: np.histogram(best[e], edges)[0] / N * 100 for e in ERRS}
write_csv(DATA / "sync_hist.csv", ["from", "to"] + [f"pct_{NAME[e]}" for e in ERRS], [[edges[i], edges[i + 1], *[hist[e][i] for e in ERRS]] for i in range(50)])
fig, axs = plt.subplots(3, 1, figsize=(8, 6.4), sharex=True)
for ax, e in zip(axs, ERRS):
    ax.bar(edges[:-1], hist[e], width=.02, align="edge", color=COL[e], edgecolor="white", lw=.3)
    ax.axvline(LINE, color=INK, ls="--", lw=1)
    ax.text(.02, .92, f"ぶれ{NAME[e]}：平均{round_half_up(best[e].mean(), 2):.2f}、0.9以上は{round_half_up(pct(best[e] >= LINE), 1)}%", transform=ax.transAxes, va="top")
    ax.set_ylabel("列の割合（%）"); ax.set_ylim(0, hist[e].max() * 1.15)
axs[0].text(.893, hist[.0005].max() * 1.08, "0.9の線", ha="right", va="top", fontsize=9)
axs[-1].set_xlabel("60秒前後のそろい具合（全部同じなら1）"); axs[-1].set_xlim(0, 1)
axs[0].set_title("同じぶれでも、列ごとのそろい具合は広く散らばる（縦の目盛りは段ごとに違う）", fontsize=12)
save(fig, "a4161_spread.png", SOURCE)

# 図3：平均に近い1列の、60秒のゆれの進み具合
fig, axs = plt.subplots(1, 3, figsize=(9, 3.9)); rows = []
for ax, e in zip(axs, ERRS):
    k = int(np.abs(best[e] - best[e].mean()).argmin()); p = when[e][k] / period(base + e * z[k]) % 1
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GRAY, lw=1))
    for a in p: ax.plot([0, np.sin(2 * np.pi * a)], [0, np.cos(2 * np.pi * a)], color=COL[e], lw=1.6, marker="o", ms=5, markevery=[1])
    m = np.exp(2j * np.pi * p).mean(); ax.annotate("", (m.imag, m.real), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.4))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.35)
    ax.set_title(f"ぶれ{NAME[e]}\nそろい具合{round_half_up(best[e][k], 2):.2f}（{round_half_up(when[e][k], 2)}秒）", fontsize=11)
    rows += [[NAME[e], int(c), a, when[e][k]] for c, a in zip(COUNTS, p)]
fig.suptitle("12個の向き。太い矢印がそろい具合（2万列のうち、平均にいちばん近い1列）", fontsize=12, y=1.03)
save(fig, "a4161_arrows.png", SOURCE, y=.1)
write_csv(DATA / "arrows.csv", ["error", "swings_in_60s", "progress_of_swing", "time_s"], rows)

(RES / "a4161_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
