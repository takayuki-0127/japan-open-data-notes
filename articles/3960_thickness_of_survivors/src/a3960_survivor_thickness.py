"""3960 残った縞の厚さの平均は、つもった年の始めの厚さの平均の何倍か（地層の縞）

共通の場（場の種3957、2,000か所×1,000年）で、残った縞の厚さ・始めの厚さのまま残る縞・薄くなった縞に残る割合を数える。
前の年に似る強さを0〜0.7で動かした場、1年を細かく分けた場、その両方を合わせた場も並べる。
"""
import csv
import json
from math import erf, exp, pi, sqrt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3960、場の乱数の種 3957）"
ALIKE = (0., .1, .2, .3, .4, .5, .6, .7)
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


def follow_z(rng, sites, alike):
    """前の年に alike だけ似る振れ。年ごとの散らばりは同じ（標準偏差1）"""
    z = rng.standard_normal((sites, YEARS))
    for t in range(1, YEARS):
        z[:, t] = alike * z[:, t - 1] + np.sqrt(1 - alike * alike) * z[:, t]
    return z


def stats(x, t):
    """x＝1年の増減、t＝残った厚さ（µm）。始めの厚さ＝増減がプラスの年の、その年に高くなった分"""
    k = t > 0; up = x > 0; full = k & (t == x); thin = k & (t < x); gone = up & ~k
    return {"ratio": float(t[k].mean() / x[up].mean()), "start_all_mm": float(x[up].mean() / 1000), "start_gone_mm": float(x[gone].mean() / 1000), "start_kept_mm": float(x[k].mean() / 1000), "now_kept_mm": float(t[k].mean() / 1000),
            "kept_start_over_all_start": float(x[k].mean() / x[up].mean()), "now_over_kept_start": float(t[k].mean() / x[k].mean()),
            "full_pct": float(100 * full.sum() / k.sum()), "at_least_start_pct": float(100 * (k & (t >= x)).sum() / k.sum()), "rise_pct": float(100 * up.mean()), "rise_gone_pct": float(100 * gone.sum() / up.sum()),
            "thin_left_each_pct": float(100 * (t[thin] / x[thin]).mean()), "thin_left_pooled_pct": float(100 * t[thin].sum() / x[thin].sum()), "thin_start_mm": float(x[thin].mean() / 1000), "kept_from_down_years_pct": float(100 * (k & ~up).sum() / k.sum())}


def one(z, s):
    x = changes(z, MEAN, s); return stats(x, kept(heights(x)))


def split_alike(c, alike, s, sites=500):
    """1年の増減は alike だけ前の年に似せ、年の中は c 回に分ける。年の合計は1年に1回の場と同じ。種 [3960, 60, c]"""
    rng = RNG([3960, 60, c]); chunk = sites if c <= 12 else 50; X, T = [], []
    for _ in range(0, sites, chunk):
        y = follow_z(rng, chunk, alike); e = rng.standard_normal((chunk, YEARS, c)) / np.sqrt(c)
        e += (y / c)[:, :, None] - e.mean(2, keepdims=True); x = changes(e.reshape(chunk, -1), MEAN / c, s)
        X.append(by_year(x, c)); T.append(by_year(kept(heights(x)), c))
    x, t = np.concatenate(X), np.concatenate(T); up = np.where(x > 0, x, 0).sum(1) / (x > 0).sum(1)
    return stats(x, t) | {"ratio_ci_by_site": mean_ci(t.sum(1) / (t > 0).sum(1) / up)}


def main():
    out = {"field_check": check_field()}
    z = make_field(); out["naive_check"] = naive_check(z); main_ = {}
    for s in SPREADS:
        r = MEAN / s; P = .5 * (1 + erf(r / sqrt(2))); start = MEAN + s * exp(-r * r / 2) / sqrt(2 * pi) / P
        x = changes(z, MEAN, s); t = kept(heights(x)); up = np.where(x > 0, x, 0).sum(1) / (x > 0).sum(1); k = t > 0
        main_[NAME[s]] = stats(x, t) | {"formula_ratio": MEAN / formula_kept(MEAN, s) / start, "formula_full_pct": 100 * P, "formula_start_mm": start,
                                        "ratio_ci_by_site": mean_ci(t.sum(1) / k.sum(1) / up), "full_ci_by_site": mean_ci(100 * (k & (t == x)).sum(1) / k.sum(1))}
    out["main"] = main_
    keys = ("ratio", "full_pct", "thin_left_each_pct", "thin_left_pooled_pct", "start_gone_mm", "start_kept_mm")
    redo, big = {}, {}
    for i in [*range(1, 6), *range(101, 111)]:
        q = draw_z(RNG([3960, i]))
        for s in SPREADS:
            (redo if i < 100 else big).setdefault(NAME[s], []).append(one(q, s))
    out["redo_low_high"] = {n: {k: lo_hi([q[k] for q in v]) for k in keys} for n, v in redo.items()}
    out["big_20000_mean_of_10"] = {n: {k: float(np.mean([q[k] for q in v])) for k in keys} for n, v in big.items()}
    out["big_20000_low_high"] = {n: {k: lo_hi([q[k] for q in v]) for k in keys} for n, v in big.items()}

    out["shape"] = {}
    for name, kind, j in KINDS:
        q = draw_z(RNG([3960, j]), kind=kind); out["shape"][name] = {NAME[s]: one(q, s) for s in SPREADS}
    out["follow_redo_low_high"] = {NAME[s]: lo_hi([one(draw_z(RNG([3960, 12, i]), kind="follow"), s)["ratio"] for i in range(1, 6)]) for s in SPREADS}
    out["split"] = {}
    for c in (1, 2, 4, 12):
        q = draw_z(RNG([3960, 20, c]), 500, YEARS * c); out["split"][str(c)] = {}
        for s in SPREADS:
            x = changes(q, MEAN / c, s / np.sqrt(c)); out["split"][str(c)][NAME[s]] = stats(by_year(x, c), by_year(kept(heights(x)), c))
    out["alike"] = {f"{a:g}": {NAME[s]: one(q, s) for s in SPREADS} for a in ALIKE for q in [follow_z(RNG([3960, 50, int(round(10 * a))]), SITES, a)]}
    out["split_alike"] = {f"{a:g}": {str(c): {NAME[s]: split_alike(c, a, s) for s in SPREADS} for c in (1, 2, 4, 12, 48)} for a in (0., .5)}
    dump(out, "a3960_main.json")

    cols = ("ratio", "full_pct", "at_least_start_pct", "thin_left_each_pct", "thin_left_pooled_pct", "start_all_mm", "start_gone_mm", "start_kept_mm", "now_kept_mm")
    write_csv(RES / "thickness_of_survivors.csv", ["setting", "spread_mm", *cols], [[n, s, *[d[NAME[s]][k] for k in cols]] for n, d in
              [("主な場", main_), *out["shape"].items(), *[(f"1年を{c}回に分ける", v) for c, v in out["split"].items()], *[(f"前の年に{a}だけ似る", v) for a, v in out["alike"].items()],
               *[(f"前の年に{a}だけ似て1年を{c}回に分ける", v) for a, u in out["split_alike"].items() for c, v in u.items()]] for s in SPREADS])
    edges = np.arange(0, 101, 5); hist = {}
    for s in SPREADS:
        x = changes(z, MEAN, s); t = kept(heights(x)); m = (t > 0) & (t < x); hist[s] = np.histogram(100 * t[m] / x[m], edges)[0] * 100 / m.sum()
    write_csv(DATA / "left_share_histogram.csv", ["left_pct_from", "left_pct_to", *[f"stripes_pct_{NAME[s]}" for s in SPREADS]], [[int(edges[i]), int(edges[i + 1]), *[float(hist[s][i]) for s in SPREADS]] for i in range(20)])

    # 図1：平均があまり下がらない中身
    d = main_["3mm"]; v = [d["start_all_mm"], d["start_gone_mm"], d["start_kept_mm"], d["now_kept_mm"]]
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); ax.bar(range(4), v, width=.6, color=["white", GRAY, LIGHT, BLUE], edgecolor=INK, lw=1)
    for i, q in enumerate(v):
        ax.text(i, q + .06, f"{f2(q)}mm", ha="center", fontsize=11)
    ax.set_xticks(range(4)); ax.set_xticklabels(["つもった年の全部\n（始めの厚さ）", "丸ごと消えた縞\n（始めの厚さ）", "残った縞\n（始めの厚さ）", "残った縞\n（いまの厚さ）"]); ax.set_ylim(0, 3.8); ax.set_ylabel("厚さの平均（mm）"); ax.set_title("消えた縞は始めから薄めで、残った縞も少し薄くなる（ばらつき3mm）")
    save(fig, "a3960_why_little_change.png", SRC + "。2,000か所")

    # 図2：薄くなった縞に残る割合
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for q, s in zip(ax, SPREADS):
        q.bar(edges[:-1] + 2.5, hist[s], width=4.7, color=COLOR[s]); m = main_[NAME[s]]["thin_left_each_pct"]; q.axvline(m, color=INK, lw=1.3); q.text(m - 2, 9.4, f"平均{f2(m, 1)}%", ha="right", fontsize=10)
        q.set_title(f"ばらつき{NAME[s]}"); q.set_xlabel("始めの厚さの何%が残ったか"); q.set_xlim(0, 100); q.set_ylim(0, 10.5)
    ax[0].set_ylabel("薄くなった縞のうち（%）"); fig.tight_layout(); save(fig, "a3960_left_share.png", SRC + "。始めの厚さのまま残った縞は入れていない")

    # 図3：前の年に似る強さ
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for s in SPREADS:
        ax.plot(ALIKE, [out["alike"][f"{a:g}"][NAME[s]]["ratio"] for a in ALIKE], "o-", color=COLOR[s], label=f"ばらつき{NAME[s]}")
    ax.axhline(1, color=INK, ls=":", lw=1.3, label="同じ厚さ（1倍）"); ax.set_ylim(.8, 1.25); ax.set_xlabel("前の年に似る強さ（0＝毎年ばらばら、1に近いほど似る）"); ax.set_ylabel("残った縞の厚さ÷始めの厚さ（倍）"); ax.legend(frameon=False); ax.set_title("前の年に似るほど上がり、途中で1倍をまたぐ")
    save(fig, "a3960_alike.png", "出典：作成者が置いた架空のデータ（記事3960、強さごとに別の乱数）。2,000か所ずつ。縦の軸は0.8から")


if __name__ == "__main__":
    main()
