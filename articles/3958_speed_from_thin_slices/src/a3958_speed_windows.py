"""3958 縞の厚さ1cm・10cm・50cmを、その間の年数で割った「つもる速さ」は、全体の平均の何倍に出るか（地層の縞）

共通の場（場の種3957）の2,000か所で、厚さ1・10・50cm の窓を1か所20個ずつ置き、窓ごとの速さを全体の平均と比べる。
窓を100個に増やした値、年数を先に平均してから割った値、1年を細かく分けた値、増減の形を変えた値も並べる。
"""
import csv
import json
from common import *
from matplotlib.ticker import MaxNLocator

SRC = "出典：作成者が置いた架空のデータ（記事3958、場の乱数の種 3957）"
WIDTHS = ((10_000, "1cm"), (100_000, "10cm"), (500_000, "50cm"))
RNG = np.random.default_rng
KINDS = (("とがった山", "sharp", 10), ("まれに大きく削れる", "rare", 11), ("前の年に似る", "follow", 12))
COLOR = {1.5: GREEN, 3.0: BLUE, 6.0: ORANGE}
NAME = {s: f"{s:g}mm" for s in SPREADS}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[round_half_up(v, 6) if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def lo_hi(v):
    return [float(min(v)), float(max(v))]


def f2(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def naive_kept(x):
    """別の作りの確かめ：縞を1枚ずつ積み、削れた年は上から取りのぞく。1か所分の、年ごとに残った厚さ"""
    left = [0] * len(x); pile = []
    for t, d in enumerate(int(v) for v in x):
        if d > 0:
            left[t] = d; pile.append(t)
        while d < 0 and pile:
            cut = min(-d, left[pile[-1]]); left[pile[-1]] -= cut; d += cut
            if left[pile[-1]] == 0:
                pile.pop()
    return left


def naive_check(z, sites=100):
    """上の作りと、共通の場の作りの、年ごとの厚さの食い違いの数"""
    bad = 0
    for s in SPREADS:
        x = changes(z[:sites], MEAN, s); t = kept(heights(x))
        bad += sum(int((np.array(naive_kept(x[i])) != t[i]).sum()) for i in range(sites))
    return {"sites": sites, "different_years": bad}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def windows(S, n, w, rng):
    """厚さ w（µm）の窓を場所ごとに n 個。窓の速さ÷その場所の全体の平均（同じ年の窓は欠け）と、年数。全部の厚さが w に届かない場所は除く"""
    low = low_after(S); out, years, whole = [], [], []
    for i in range(len(S)):
        H = S[i, -1] - low[i, 0]
        if H <= w:
            continue
        a = low[i, 0] + rng.integers(0, H - w, n)
        d = year_at(low[i], a + w) - year_at(low[i], a)
        years.append(d); whole.append(H / (S.shape[1] - 1))
        out.append(np.where(d > 0, w / np.maximum(d, 1), np.nan) / whole[-1])
    return np.array(out), np.array(years), np.array(whole)


def speeds(S, rng, n=20, cuts=1, keep=False):
    out = {}
    for w, name in WIDTHS:
        v, d, whole = windows(S, n, w, rng); ok = v[~np.isnan(v)]; d = d / cuts
        out[name] = {"median": float(np.median(ok)), "mean": float(ok.mean()), "q10": float(q_inv(ok, .1)), "q90": float(q_inv(ok, .9)),
                     "faster_pct": float(100 * (ok > 1).mean()), "slower_pct": float(100 * (ok < 1).mean()), "over2_pct": float(100 * (ok > 2).mean()),
                     "years_mean": float(d.mean()), "years_median": float(np.median(d)), "years_q10": float(q_inv(d, .1)), "years_q90": float(q_inv(d, .9)),
                     "same_year_pct": float(100 * (d == 0).mean()), "mean_ci_by_site": mean_ci(np.nanmean(v, axis=1)[~np.isnan(np.nanmean(v, axis=1))]),
                     "years_first_ratio": float(w * len(d) / (d.mean(1) * whole * cuts).sum()), "sites_used": len(v)}
        if keep:
            out[name]["_v"] = ok
    return out


def split_field(c, s, sites=500):
    """1年を c 回に分けた高さ。種 [3958, 20, c]"""
    return heights(changes(draw_z(RNG([3958, 20, c]), sites, YEARS * c), MEAN / c, s / np.sqrt(c)))


def main():
    out = {"field_check": check_field()}
    z = make_field(); out["naive_check"] = naive_check(z); S = {s: heights(changes(z, MEAN, s)) for s in SPREADS}
    main_ = {NAME[s]: speeds(S[s], RNG(3958), keep=True) for s in SPREADS}
    vals = {s: main_[NAME[s]]["1cm"]["_v"] for s in SPREADS}
    for d in main_.values():
        for q in d.values():
            q.pop("_v")
    out["main"] = main_
    out["windows100"] = {NAME[s]: speeds(S[s], RNG([3958, 100]), 100) for s in SPREADS}

    redo, big = {}, {}
    for i in [*range(1, 6), *range(101, 111)]:
        q = draw_z(RNG([3958, i]))
        for s in SPREADS:
            (redo if i < 100 else big).setdefault(NAME[s], []).append(speeds(heights(changes(q, MEAN, s)), RNG([3958, i, 1])))
    out["redo_low_high"] = {n: {w: {k: lo_hi([q[w][k] for q in v]) for k in ("median", "mean")} for _, w in WIDTHS} for n, v in redo.items()}
    out["big_20000_mean_of_10"] = {n: {w: {k: float(np.mean([q[w][k] for q in v])) for k in ("median", "mean")} | {k + "_low_high": lo_hi([q[w][k] for q in v]) for k in ("median", "mean")} for _, w in WIDTHS} for n, v in big.items()}

    out["shape"] = {}
    for name, kind, j in KINDS:
        q = draw_z(RNG([3958, j]), kind=kind)
        out["shape"][name] = {NAME[s]: speeds(heights(changes(q, MEAN, s)), RNG([3958, j, 1])) for s in SPREADS}
    out["split"] = {str(c): {NAME[s]: speeds(split_field(c, s), RNG([3958, 20, c, 1]), cuts=c) for s in SPREADS} for c in (1, 2, 4, 12)}
    dump(out, "a3958_main.json")

    cols = ("median", "mean", "q10", "q90", "faster_pct", "same_year_pct", "years_mean", "years_median", "years_first_ratio")
    write_csv(RES / "speed_by_thickness.csv", ["setting", "spread_mm", "thickness", *cols],
              [[n, s, w, *[d[NAME[s]][w][k] for k in cols]] for n, d in [("主な場（窓20個）", main_), ("主な場（窓100個）", out["windows100"]), *out["shape"].items(), *[(f"1年を{c}回に分ける", v) for c, v in out["split"].items()]] for s in SPREADS for _, w in WIDTHS])
    edges = np.append(np.arange(0, 8.01, .25), np.inf)
    hist = {s: np.histogram(vals[s], edges)[0] * 100 / len(vals[s]) for s in SPREADS}
    write_csv(DATA / "speed_1cm_histogram.csv", ["ratio_from", "ratio_to", *[f"pct_{NAME[s]}" for s in SPREADS]],
              [[float(edges[i]), "以上" if np.isinf(edges[i + 1]) else float(edges[i + 1]), *[float(hist[s][i]) for s in SPREADS]] for i in range(len(edges) - 1)])

    # 図1：1か所の、高さと縞の年
    k = {s: kept(S[s]) > 0 for s in SPREADS}; c = k[3.0].sum(1); i = int(np.argmin(np.abs(c - c.mean())))
    low = low_after(S[3.0])[i]; year = np.arange(1, YEARS + 1)[k[3.0][i]]; b, t = low[year - 1], low[year]; b0 = low[0]
    write_csv(DATA / "one_site_stripes.csv", ["year", "bottom_mm", "top_mm"], [[int(y), float(p - b0) / 1000, float(q - b0) / 1000] for y, p, q in zip(year, b, t)])
    a = b0 + RNG(3958).integers(0, low[-1] - b0 - 10_000, 400); d = year_at(low, a + 10_000) - year_at(low, a)
    fast, slow = int(a[np.argmin(np.where(d > 0, d, 9999))]), int(a[np.argmax(d)])
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax[0].plot(year, (t - b0) / 1000, color=BLUE, lw=1.4); ax[0].plot([0, YEARS], [0, (low[-1] - b0) / 1000], ls=":", color=INK, lw=1.2, label="全体の平均の速さ")
    ax[0].set_xlim(0, 1000); ax[0].set_ylim(0, None); ax[0].set_xlabel("縞の年"); ax[0].set_ylabel("縞の高さ（下から、mm）"); ax[0].legend(frameon=False, fontsize=9, loc="upper left"); ax[0].set_title("1か所の全部の縞")
    for q, a0, ttl in ((ax[1], fast, "速く見える1cm"), (ax[2], slow, "遅く見える1cm")):
        y0, y1 = int(year_at(low, a0)), int(year_at(low, a0 + 10_000)); m = (t > a0) & (b < a0 + 10_000)
        for y, p, r in zip(year[m], b[m], t[m]):
            q.bar(y, (min(r, a0 + 10_000) - max(p, a0)) / 1000, bottom=(max(p, a0) - a0) / 1000, width=.9, color=LIGHT, edgecolor=INK, lw=.8)
        q.set_xlim(y0 - 3, y0 + max(y1 - y0, 5) + 3); q.set_ylim(0, 10); q.set_xlabel("縞の年"); q.set_ylabel("窓の下の端からの高さ（mm）")
        q.xaxis.set_major_locator(MaxNLocator(5, integer=True)); q.set_title(f"{ttl}：{y1 - y0}年")
        out.setdefault("figure1", {"site": i + 1, "stripes": int(c[i])})[ttl] = {"year_from": y0, "year_to": y1, "years": y1 - y0}
    fig.tight_layout()
    save(fig, "a3958_one_site.png", SRC + "。ばらつき3mm、残った縞の数が2,000か所の平均に最も近い所。窓は400個置いた中の、年数が最も短い窓（0年は除く）と最も長い窓。\n年数＝上の端の縞の年−下の端の縞の年")
    dump(out, "a3958_main.json")

    # 図2：厚さごとの真ん中の値
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for j, s in enumerate(SPREADS):
        v = [main_[NAME[s]][w]["median"] for _, w in WIDTHS]; x = np.arange(3) + (j - 1) * .27
        ax.bar(x, v, width=.25, color=COLOR[s], label=f"ばらつき{NAME[s]}")
        for p, q in zip(x, v):
            ax.text(p, q + .07, f2(q), ha="center", fontsize=10)
        for p, (_, w) in zip(x, WIDTHS):
            ax.plot(np.linspace(p - .06, p + .06, 5), [q[w]["median"] for q in redo[NAME[s]]], "o", color=GRAY, ms=3, label="作り直し5通り" if (j, w) == (2, "50cm") else None)
    ax.axhline(1, color=INK, ls=":", lw=1.2, label="全体の平均と同じ（1倍）"); ax.set_xticks(range(3)); ax.set_xticklabels([f"厚さ{w}" for _, w in WIDTHS])
    ax.set_ylim(0, 3); ax.set_ylabel("全体の平均の何倍か（真ん中の値）"); ax.legend(frameon=False, fontsize=10); ax.set_title("薄く測るほど、真ん中の値は速い方へ寄る")
    save(fig, "a3958_by_thickness.png", SRC + "。2,000か所×20個の窓")

    # 図3：1cm の散らばり（ばらつき3mm）
    h = hist[3.0]; q = main_["3mm"]["1cm"]; fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = np.append(edges[:-2] + .125, 8.4)
    ax.bar(x, h, width=.24, color=BLUE)
    for v, ls, lab in ((1, ":", "全体の平均（1倍）"), (q["median"], "-", f"真ん中 {f2(q['median'])}倍"), (q["mean"], "--", f"平均 {f2(q['mean'])}倍")):
        ax.axvline(v, color=INK, ls=ls, lw=1.4, label=lab)
    ax.set_xticks([*range(8), 8.4]); ax.set_xticklabels([*map(str, range(8)), "8以上"]); ax.set_xlabel("厚さ1cm の速さ÷全体の平均（倍）"); ax.set_ylabel("窓の割合（%）")
    ax.set_xlim(0, 8.8); ax.legend(frameon=False); ax.set_title("厚さ1cm の窓ごとの速さ（ばらつき3mm）")
    save(fig, "a3958_spread_of_1cm.png", SRC + "。年数が0の窓は除いた")


if __name__ == "__main__":
    main()
