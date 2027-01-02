"""4168 60秒でゆれる回数を30〜41回・51〜62回・70〜81回に選ぶと、同じ1mmのぶれで、そろい具合は平均いくつずつになり、9割以上そろう列は何%ずつか"""
import csv, json, math, random
from common import *
from near_formula import near_over_pct

R4 = lambda x: round_half_up(x, 4)
BASE = lengths_for()
pct = lambda v: 100 * float(np.mean(v))
over = lambda v: pct(v >= LINE)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def rms(cycles):
    """式：進み具合のばらつき（周）から、ちょうどの時刻のそろい具合の二乗平均の平方根"""
    w = np.exp(-(2 * np.pi * np.asarray(cycles, float)) ** 2 / 2); n = len(w)
    return R4(math.sqrt((n + w.sum() ** 2 - (w ** 2).sum()) / n ** 2))


def one_by_one(freq, center, half, step, start=None):
    """別の作り：振り子を1つずつ足して、いちばんよいそろい具合を返す"""
    start = start or [0] * len(freq); m = round(half / step); best = 0
    for i in range(-m, m + 1):
        t = center + step * i; x = y = 0
        for f, s in zip(freq, start):
            a = 2 * math.pi * (t - s) * f; x += math.cos(a); y += math.sin(a)
        best = max(best, math.hypot(x, y) / len(freq))
    return best


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


NO, N = 4168, 10000
FIRST = (30, 51, 70)
SETS = {a: np.arange(a, a + 12) for a in FIRST}
NAME = {a: f"{a}〜{a + 11}回" for a in FIRST}
SRC = "出典：作成者が置いた架空の振り子の列（記事4168。乱数の種 4168）"


def draw(rng, n=N):
    return {a: rng.standard_normal((n, 12)) for a in FIRST}


def go(z, mm, first, **k):
    return best_sync(period(lengths_for(np.arange(first, first + 12)) + mm / 1000 * z), **k)[0]


def half_mm(z, first):
    """9割以上そろう列がちょうど半分になるぶれ（mm）。二分して探す"""
    lo, hi = .1, 6.
    for _ in range(12):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if over(go(z, m, first)) >= 50 else (lo, m)
    return R4((lo + hi) / 2)


def main():
    out = {"field_check": checked()}
    Z = [draw(scene_rng(NO, r)) for r in range(6)]; z = Z[0]
    V = {a: go(z[a], 1, a) for a in FIRST}; A = {a: [go(q[a], 1, a) for q in Z[1:]] for a in FIRST}
    rows = []
    for a in FIRST:
        L, v = lengths_for(SETS[a]), V[a]; p = float((v >= LINE).mean())
        rows.append({"counts": NAME[a], "longest_cm": R4(L[0] * 100), "shortest_cm": R4(L[-1] * 100), "smallest_gap_mm": R4(-np.diff(L).max() * 1000), "mean": R4(v.mean()),
                     "over_pct": R4(100 * p), "over_half_width_pct": R4(100 * half_range(p, N)), "under_count": int((v < LINE).sum()), "min": R4(v.min()),
                     "remake5_mean_low": R4(min(x.mean() for x in A[a])), "remake5_mean_high": R4(max(x.mean() for x in A[a])),
                     "remake5_over_low_pct": R4(min(map(over, A[a]))), "remake5_over_high_pct": R4(max(map(over, A[a]))), "remake5_under_count": int(sum((x < LINE).sum() for x in A[a])),
                     "formula_rms_60s": rms(SETS[a] * .001 / 2 / L), "half_of_rows_mm": half_mm(z[a][:6000], a)})
    near = []                                   # 近い式の見込みと、線を変えた値
    for a in FIRST:
        c = SETS[a] * .001 / 2 / lengths_for(SETS[a])
        near += [{"counts": NAME[a], "line": l, "near_exact_60s_pct": R4(near_over_pct(c, SETS[a], l, False)), "near_window_pct": R4(near_over_pct(c, SETS[a], l)), "counted_window_pct": R4(pct(V[a] >= l))} for l in (.8, .9, .95)]
    wcsv(RES / "near_formula.csv", near)
    wcsv(RES / "near_formula_half.csv", [{"counts": r["counts"], "half_of_rows_mm": r["half_of_rows_mm"], "near_window_pct": R4(near_over_pct(SETS[a] * r["half_of_rows_mm"] / 2000 / lengths_for(SETS[a]), SETS[a]))} for a, r in zip(FIRST, rows)])
    wcsv(RES / "by_counts.csv", rows); out["main"] = {r["counts"]: r for r in rows}
    h = [r["half_of_rows_mm"] for r in rows]; out["half_mm_ratio"] = [R4(h[0] / h[1]), R4(h[1] / h[2])]
    g = np.random.default_rng([NO, 9]); big = {}
    for a in FIRST:
        q = [go(g.standard_normal((20000, 12)), 1, a) for _ in range(10)]
        big[NAME[a]] = {"rows": 200000, "over_pct": R4(np.mean([over(x) for x in q])), "under_count": int(sum((x < LINE).sum() for x in q)), "over_count": int(sum((x >= LINE).sum() for x in q)), "min": R4(min(x.min() for x in q))}
    out["more_rows"] = big
    wins = {}
    for mm in (.5, 1, 2):
        v = V if mm == 1 else {a: go(z[a], mm, a) for a in FIRST}
        wins[f"{mm}mm"] = {"51_beats_30_pct": R4(pct(v[51] > v[30])), "70_beats_51_pct": R4(pct(v[70] > v[51])), "70_beats_30_pct": R4(pct(v[70] > v[30]))}
    out["shorter_row_wins"] = wins
    rule = []
    def add(name, f):
        x = {a: f(a) for a in FIRST}
        rule.append({"case": name, **{f"mean_{a}": R4(x[a].mean()) for a in FIRST}, **{f"over_pct_{a}": R4(over(x[a])) for a in FIRST}})
    add("1mm（主）", lambda a: V[a])
    for mm in (.5, 2): add(f"{mm}mm", lambda a: go(z[a], mm, a))
    for q in (.2, .3, .5): add(f"長さの{q}%ずつぶれる", lambda a: best_sync(period(lengths_for(SETS[a]) * (1 + q / 100 * z[a])))[0])
    add("1mm、60秒ちょうど", lambda a: sync_at(period(lengths_for(SETS[a]) + .001 * z[a]), 60.))
    add("1mm、見る幅を前後3秒に", lambda a: go(z[a], 1, a, half=3.))
    add("1mm、刻み0.02秒（4,000列）", lambda a: go(z[a][:4000], 1, a)); add("1mm、刻み0.01秒（4,000列）", lambda a: go(z[a][:4000], 1, a, step=.01))
    wcsv(RES / "by_rule.csv", rule)
    E = np.round(np.arange(0, 4.01, .2), 1); C = {a: [over(go(z[a], e, a)) for e in E] for a in FIRST}
    wcsv(DATA / "by_error.csv", [{"error_mm": float(e), **{f"over_pct_{a}": R4(C[a][i]) for a in FIRST}} for i, e in enumerate(E)])
    # 始めの回数を変える（同じ乱数の表）
    low = int(math.ceil(60 / period(.40))); S = sorted({*range(30, 71, 2), 51, low}); sw = []
    for a in S:
        v = go(z[51], 1, a); L = lengths_for(np.arange(a, a + 12)); sw.append({"first_count": a, "longest_cm": R4(L[0] * 100), "shortest_cm": R4(L[-1] * 100), "mean": R4(v.mean()), "over_pct": R4(over(v))})
    wcsv(DATA / "by_first_count.csv", sw)
    out["under_40cm"] = {"first_count": low, "length_one_less_cm": R4(lengths_for(low - 1) * 100), **next(r for r in sw if r["first_count"] == low)}
    w = [over(go(q[51], 1, low)) for q in Z[1:]]; out["under_40cm"]["remake5_over_pct"] = [R4(min(w)), R4(max(w))]
    r = random.Random(NO); ow = {}
    for a in FIRST:
        B = [G * (60 / n / (2 * math.pi)) ** 2 for n in range(a, a + 12)]
        v = np.array([one_by_one([1 / (2 * math.pi * math.sqrt((L + r.gauss(0, .001)) / G)) for L in B], 60, 1.5, .05) for _ in range(1000)])
        ow[NAME[a]] = {"rows": 1000, "mean": R4(v.mean()), "over_pct": R4(over(v))}
    out["other_way"] = ow
    dump(out)

    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.4), sharex=True, sharey=True); bins = np.arange(0, 1.0001, .025); hist = {}
    for ax, a in zip(axes, FIRST):
        hh = np.histogram(np.minimum(V[a], .99999), bins)[0] / N * 100; hist[a] = hh; L = lengths_for(SETS[a]) * 100
        ax.bar(bins[:-1], hh, .025, align="edge", color=BLUE, edgecolor="white", lw=.5); ax.axvline(LINE, color=INK, ls="--", lw=1.3); ax.set_ylabel("列の割合（%）")
        ax.text(.02, .80, f"60秒で{NAME[a]}（長さ{round_half_up(L[-1], 0):.0f}〜{round_half_up(L[0], 0):.0f}cm）", transform=ax.transAxes, fontsize=12)
        sh = over(V[a]); ax.text(.02, .60, f"平均{round_half_up(V[a].mean(), 2):.2f}、9割以上は{'1万列の全部' if sh == 100 else str(round_half_up(sh, 2 if sh < 1 else 1)) + '%'}", transform=ax.transAxes)
    axes[1].text(.893, 60, "9割の線", ha="right", fontsize=10)
    axes[2].set_xlim(0, 1); axes[2].set_xlabel("60秒ごろのそろい具合（1なら全部そろう）")
    fig.suptitle("長さのぶれは同じ1mmでも、短い振り子の列ほどそろわない", fontsize=13, y=.95)
    save(fig, "a4168_hist.png", SRC)
    wcsv(DATA / "hist.csv", [{"from": R4(bins[i]), "to": R4(bins[i + 1]), **{f"pct_{a}": R4(hist[a][i]) for a in FIRST}} for i in range(len(bins) - 1)])

    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for a, st in ((30, "o:"), (51, "s-"), (70, "^--")):
        ax.plot(E, C[a], st, color=BLUE, lw=2, ms=5)
    ax.text(3.2, 52, "30〜41回"); ax.text(.85, 54, "51〜62回"); ax.annotate("70〜81回", (.42, 24), (1.15, 20), arrowprops=dict(arrowstyle="-", color=INK, lw=.8), va="center")
    ax.axhline(50, color=GRAY, lw=1); ax.set_xlim(0, 4.05); ax.set_ylim(0, 104); ax.set_xlabel("長さのぶれ（標準偏差、mm）"); ax.set_ylabel("9割以上そろう列（%）")
    ax.set_title("半分の列が9割の線を保てるぶれは、回数の組で大きく違う")
    save(fig, "a4168_by_error.png", SRC)

    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    ax.plot([r["first_count"] for r in sw], [r["over_pct"] for r in sw], "o-", color=BLUE, lw=2, ms=5); ax.axvline(low, color=GRAY, lw=1.2)
    ax.text(low + .5, 88, f"{low}回から上なら\nいちばん長い振り子も40cm以内", fontsize=10.5, va="center"); ax.set_ylim(0, 104); ax.set_xlim(29, 71)
    ax.set_xlabel("いちばん長い振り子が60秒でゆれる回数（そこから1回ずつ増やして12個）"); ax.set_ylabel("9割以上そろう列（%）"); ax.set_title("1mmのぶれでは、40回台から50回台の間で急にそろいにくくなる")
    save(fig, "a4168_by_first_count.png", SRC)


if __name__ == "__main__":
    main()
