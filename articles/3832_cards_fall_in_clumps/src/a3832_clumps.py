"""3832 差しこみ切りで札が平均2枚・3枚ずつかたまって落ちると、残る隣を減らすのに要る回数は1枚ずつ落ちるときの何倍になり、その倍率は、線を20組・10組・5組・3組以下のどこに引くかでどれだけ動くのか？（札の切り混ぜ）

1回切るごとに残る隣を数え、初めて線以下になった回数を、かたまりの大きさと線ごとに比べる。
"""
import csv
import json
from math import log
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, rounded, FIELD_EXPECTED, round_half_up, rng_of, new_decks, riffle, _merge, left_neighbours, times_until,
                    mean_band, ratio_band, q_inv, random_neighbours, RUNS, RES, DATA, save, BLUE, PURPLE, GRAY, INK)

NO = 3832
SRC = "出典：作成者が置いた架空のデータ（記事3832）。架空の絵札48枚の山を20,000回ずつ、乱数の種 3832"
CLUMPS = (1, 2, 3)
LINES = (20, 10, 5, 3)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def r4(v):
    return round_half_up(v, 4)


def b4(band):
    """［値, 幅の下, 幅の上］を小数4桁に"""
    return [r4(v) for v in band]


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        w.writerows([list(r.values()) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def show(x, nd=2):
    """図の文字：四捨五入（ちょうど半分は切り上げ）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def span(rows):
    """作り直し5通りの最小〜最大（列ごと）"""
    a = np.array(rows); return [[r4(lo), r4(hi)] for lo, hi in zip(a.min(0), a.max(0))]


def yerr(bands):
    a = np.array(bands); return [a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]]



def until(seed, line=5, runs=RUNS, clumps=CLUMPS, first=0, cut=None, **kw):
    """かたまりの大きさごとに、残る隣が初めて line 組以下になった回数［回］"""
    make = cut or (lambda d, g, c: riffle(d, g, clump=c, **kw))
    return [times_until(rng_of(seed, first + i), lambda d, g: make(d, g, c), lambda d: left_neighbours(d) <= line, runs) for i, c in enumerate(clumps)]


def first_times(g, c, runs=RUNS):
    """同じ山を切り続け、残る隣が初めて LINES のそれぞれ以下になった回数の平均"""
    d = new_decks(runs); live = np.arange(runs); t = {l: np.zeros(runs, int) for l in LINES}; k = 0
    while len(live):
        d = riffle(d, g, clump=c); k += 1; n = left_neighbours(d)
        for l in LINES:
            hit = live[n <= l]; t[l][hit[t[l][hit] == 0]] = k
        keep = n > LINES[-1]; live, d = live[keep], d[keep]
    return {l: v.mean() for l, v in t.items()}


def exact(d, g, c):
    """かたまりの決め方を変える：山を選ぶたびに、きっちり c 枚を落とす（足りなければ残り全部）"""
    t, n = d.shape; a = g.binomial(n, .5, t); b = n - a; pick = g.random((t, n))
    up, more, now = np.empty((t, n), bool), np.zeros(t, int), np.zeros(t, bool)
    for p in range(n):
        now = np.where(more > 0, now, pick[:, p] * (a + b) < a); more = np.where(more > 0, more, c)
        now = np.where(a == 0, False, np.where(b == 0, True, now))
        a = a - now; b = b - ~now; more = np.where(np.where(now, a, b) == 0, 0, more - 1); up[:, p] = now
    return _merge(d, up)


def slow(c, runs=2000, always=False):
    """別の作り：山を選び、続けて落ちる枚数を先に引いてから、その枚数を落とす。always：いつもきっちり c 枚"""
    g = rng_of(NO, (800 if always else 700) + c); out = []
    for _ in range(runs):
        d, k = list(range(48)), 0
        while True:
            n = g.binomial(48, .5); a, b, o = d[:n], d[n:], []
            while a or b:
                s = a if g.random() * (len(a) + len(b)) < len(a) else b; m = c if always or c == 1 else g.geometric(1 / c); o += s[:m]; del s[:m]
            d = o; k += 1
            if sum(abs(x - y) == 1 for x, y in zip(d, d[1:])) <= 5:
                break
        out.append(k)
    return mean_band(out)


def ratios(x):
    return [b4(ratio_band(v, x[0])) for v in x[1:]]


def times(x):
    return [b4(mean_band(v)) for v in x]


def main():
    out = {"field_check": checked(), "random_formula": r4(random_neighbours())}
    x = until(NO); seeds = [NO * 100 + i for i in range(1, 6)]
    out["main"] = {"かたまり": list(CLUMPS), "回数": times(x), "何倍か": ratios(x), "10〜90%点": [[int(q_inv(v, .1)), int(q_inv(v, .9))] for v in x], "標準偏差": [r4(v.std(ddof=1)) for v in x]}
    z = span([(lambda y: [v.mean() for v in y] + [y[1].mean() / y[0].mean(), y[2].mean() / y[0].mean()])(until(s)) for s in seeds])
    out["remake"] = {"回数": z[:3], "何倍か": z[3:]}
    # 線を変える
    lines = {}
    for l in LINES:
        y = x if l == 5 else until(NO, l); lines[str(l)] = {"回数": times(y), "何倍か": ratios(y)}
    out["lines"] = lines
    # 線ごとの倍率の作り直し（1回の切り足しで、20・10・5・3組の4つの線を順に見る）
    z = []
    for s in seeds:
        f = [first_times(rng_of(s, 90 + i), c) for i, c in enumerate(CLUMPS)]; z.append([f[i][l] / f[0][l] for l in LINES for i in (1, 2)])
    z = span(z); out["lines_remake"] = {str(l): {"平均2枚ずつは何倍か": z[2 * i], "平均3枚ずつは何倍か": z[2 * i + 1]} for i, l in enumerate(LINES)}
    # かたまりの大きさ・決め方・分け方を変える
    other = (1.25, 1.5, 4, 5); y = until(NO, runs=5000, clumps=other)
    out["other_clumps"] = {str(c): {"回数": b4(mean_band(v)), "何倍か": b4(ratio_band(v, x[0]))} for c, v in zip(other, y)}
    y = until(NO, runs=5000, half=.4); out["cut_4_to_6"] = {"回数": times(y), "何倍か": ratios(y)}
    y = until(NO, clumps=(2, 3), first=20, cut=exact); out["exact_clumps"] = {"回数": times(y), "何倍か": [b4(ratio_band(v, x[0])) for v in y]}
    z = span([[v.mean() for v in until(s, clumps=(2, 3), first=20, cut=exact)] for s in seeds]); out["exact_clumps"]["回数の作り直し"] = z
    # きっちり2枚と平均2枚で、始めに上から2枚ずつ区切った組（1と2、3と4…の24組）と、区切りをまたぐ組（2と3、4と5…の23組）の残り方
    pairs = {}
    for n, make, part in (("平均2枚ずつ", lambda d, g: riffle(d, g, clump=2), 80), ("きっちり2枚ずつ", lambda d, g: exact(d, g, 2), 81)):
        g = rng_of(NO, part); d = new_decks(); rows = []
        for k in range(1, 9):
            d = make(d, g); near = np.abs(np.diff(np.argsort(d, 1), axis=1)) == 1
            rows.append({"切った回数": k, "残る隣": r4(near.sum(1).mean()), "2枚の区切りの中の24組": r4(near[:, 0::2].sum(1).mean()), "区切りをまたぐ23組": r4(near[:, 1::2].sum(1).mean())})
        pairs[n] = rows
    out["pairs"] = pairs
    # 1回で離れない組の割合・見た目の続き・見当の式
    one = {}
    for c in CLUMPS:
        d = riffle(new_decks(), rng_of(NO, 50 + c), clump=c); w = (np.diff(d, axis=1) == 1).sum(1)
        keep = 1 - 1 / (2 * c); g = log(47 / 5) / -log(keep)
        one[str(c)] = {"1回で離れない組の割合": r4(w.mean() / 47), "見当の割合": r4(keep), "見た目の続きの平均": r4(48 / (48 - w).mean()), "見当の回数": r4(g), "見当の何倍か": r4(g / (log(47 / 5) / log(2)))}
    out["one_cut"] = one
    # 切る回数ごとの残る隣
    curve = {}
    for i, c in enumerate(CLUMPS):
        g = rng_of(NO, 60 + i); d = new_decks(); curve[c] = [47.0]
        for _ in range(24):
            d = riffle(d, g, clump=c); curve[c].append(r4(left_neighbours(d).mean()))
    out["by_times"] = {str(c): v for c, v in curve.items()}
    out["one_by_one"] = {str(c): b4(slow(c)) for c in CLUMPS}
    out["one_by_one_exact"] = {str(c): b4(slow(c, always=True)) for c in (2, 3)}
    dump(out, "a3832_main.json")

    flat = lambda n, b: {n: b[0], n + "_幅の下": b[1], n + "_幅の上": b[2]}
    wcsv(RES / "lines.csv", [{"線（組以下）": l, "かたまり（枚）": c, **flat("回数", b), **flat("何倍か", ([[1, 1, 1]] + r["何倍か"])[i])} for l, r in lines.items() for i, (c, b) in enumerate(zip(CLUMPS, r["回数"]))])
    allc = {1: (out["main"]["回数"][0], [1, 1, 1]), 2: (out["main"]["回数"][1], out["main"]["何倍か"][0]), 3: (out["main"]["回数"][2], out["main"]["何倍か"][1])} | {float(c): (v["回数"], v["何倍か"]) for c, v in out["other_clumps"].items()}
    wcsv(RES / "clumps.csv", [{"かたまり（枚）": c, **flat("回数", allc[c][0]), **flat("何倍か", allc[c][1])} for c in sorted(allc)])
    top = max(v.max() for v in x)
    wcsv(DATA / "times_counts.csv", [{"回数": k, **{f"{c}枚ずつの山": int((v == k).sum()) for c, v in zip(CLUMPS, x)}} for k in range(1, top + 1)])
    wcsv(DATA / "left_by_times.csv", [{"切った回数": k, **{f"{c}枚ずつ": curve[c][k] for c in CLUMPS}} for k in range(25)])

    # 図1 回数の分布
    sty = {1: dict(color=BLUE), 2: dict(color=PURPLE), 3: dict(facecolor="white", edgecolor=PURPLE, hatch="///", lw=1)}
    nm = {1: "1枚ずつ", 2: "平均2枚ずつ", 3: "平均3枚ずつ"}
    fig, axs = plt.subplots(3, 1, figsize=(8.4, 6.6), sharex=True, sharey=True)
    for ax, c, v in zip(axs, CLUMPS, x):
        ax.bar(np.arange(27), np.bincount(v, minlength=27)[:27] / RUNS * 100, .85, **sty[c]); lo, hi = q_inv(v, .1), q_inv(v, .9)
        ax.axvline(v.mean(), color=INK, lw=1.2); ax.text(26.4, 34, f"{nm[c]}落ちる場\n平均 {show(v.mean())}回・10〜90%点 {lo}〜{hi}回", ha="right", va="top", fontsize=10.5); ax.set_ylabel("山の割合（%）", fontsize=10)
    axs[2].set_xlabel("残る隣が初めて5組以下になった回数（回。縦線は平均）"); axs[2].set_xticks(range(0, 27, 2)); axs[2].set_xlim(.4, 26.6)
    fig.suptitle("かたまって落ちるほど、回数は増え、山ごとの差も広がる", fontsize=13); fig.tight_layout()
    save(fig, "a3832_times.png", SRC)

    # 図2 線を変えたときの倍率
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); k = np.arange(4)
    for i, (c, off) in enumerate(((2, -.2), (3, .2))):
        v = [lines[l]["何倍か"][i] for l in ("20", "10", "5", "3")]
        ax.bar(k + off, [q[0] for q in v], .38, label=nm[c], yerr=yerr(v), ecolor=INK, error_kw=dict(lw=1), **sty[c])
        for j, q in enumerate(v):
            ax.text(j + off, q[0] + .08, show(q[0]), ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=.6))
        m = one[str(c)]["見当の何倍か"]; ax.plot([-.5, 3.5], [m, m], color=INK, lw=.9, zorder=.5); ax.text(3.54, m, f"見当 {show(m)}", va="center", fontsize=9.5)
    ax.set_xticks(k, ["20組以下", "10組以下", "5組以下", "3組以下"]); ax.set_xlim(-.5, 4.1); ax.set_xlabel("残る隣の線"); ax.set_ylabel("1枚ずつ落ちるときの何倍か（倍）"); ax.set_ylim(0, 4.5); ax.legend(frameon=False, loc="upper left")
    ax.set_title("線をきびしくするほど、倍率は上がる（細い線は見当の式）")
    save(fig, "a3832_lines.png", SRC, y=-.06)

    # 図3 切る回数ごとの残る隣
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); q = range(25)
    ax.plot(q, curve[1], "-o", ms=4, color=BLUE, label=nm[1]); ax.plot(q, curve[2], "-s", ms=4, color=PURPLE, label=nm[2]); ax.plot(q, curve[3], "--^", ms=5, mfc="white", color=PURPLE, label=nm[3])
    ax.axhline(5, color=GRAY, lw=1.2, label="線（5組）"); ax.axhline(random_neighbours(), color=INK, ls=":", lw=1.2, label="でたらめな山（式、1.96組）")
    ax.set_xlabel("差しこみ切りの回数（回）"); ax.set_ylabel("残る隣（組、平均）"); ax.set_ylim(0, 48); ax.legend(frameon=False); ax.set_title("切る回数ごとの残る隣（平均）")
    save(fig, "a3832_left_by_times.png", SRC)


if __name__ == "__main__":
    main()
