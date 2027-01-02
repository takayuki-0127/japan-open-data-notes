"""3957 1,000年つもった縞のうち、最後まで縞が残る年は何%か（地層の縞）

共通の場（場の種3957、2,000か所×1,000年）で、縞が残る年の割合を、ばらつき1.5・3・6mm について数え、式の値と並べる。
あわせて、1年を細かく分けたとき・増減の形を変えたとき・1か所ごとの振れ・読む時に近い年の多さを数える。
"""
import csv
import json
from math import erfc, sqrt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3957、乱数の種 3957）"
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


def formula_by_age(spread, n_max, mean=MEAN):
    """つもり始めてから n 年目に読むとき、その縞がまだ残っている割合（式）。n＝1 はその年の終わりに読むとき。
    p(n)＝(1/n)×Σ(k＝1〜n) P(k年の増減の合計がプラス)×p(n−k)、p(0)＝1"""
    r = mean / spread
    a = np.array([1 - 0.5 * erfc(r * sqrt(k / 2)) for k in range(1, n_max + 1)])
    p = np.zeros(n_max + 1); p[0] = 1
    for n in range(1, n_max + 1):
        p[n] = (a[:n] * p[n - 1::-1][:n]).sum() / n
    return p[1:]


def split_years(cuts, sites, chunk):
    """1年を cuts 回に分けた場。種 [3957, 20, cuts]。場所を小分けにして、ばらつきごとに数える"""
    rng = RNG([3957, 20, cuts]); rate = {s: [] for s in SPREADS}; neg = {s: [0, 0, 0] for s in SPREADS}
    for a in range(0, sites, chunk):
        z = rng.standard_normal((min(chunk, sites - a), YEARS * cuts))
        for s in SPREADS:
            x = changes(z, MEAN / cuts, s / np.sqrt(cuts)); k = by_year(kept(heights(x)), cuts) > 0; y = by_year(x, cuts)
            rate[s].append(100 * k.mean(1)); m = neg[s]
            m[0] += int(k.sum()); m[1] += int((k & (y <= 0)).sum()); m[2] += int((y <= 0).sum())
    out = {}
    for s in SPREADS:
        v = np.concatenate(rate[s])
        out[NAME[s]] = {"sites": sites, "kept_pct": mean_ci(v), "kept_pct_first500sites": float(v[:500].mean()) if sites >= 500 else None,
                        "kept_pct_first300sites": float(v[:300].mean()) if sites >= 300 else None,
                        "kept_from_down_years_pct": 100 * neg[s][1] / neg[s][0], "down_years_kept_pct": 100 * neg[s][1] / neg[s][2]}
    return out


def main():
    out = {"field_check": check_field()}
    z = make_field(); out["naive_check"] = naive_check(z)
    K, main_, by_end = {}, {}, {}
    for s in SPREADS:
        x = changes(z, MEAN, s); k = kept(heights(x)) > 0; K[s] = k; c = k.sum(1); n = NAME[s]
        age = formula_by_age(s, YEARS)
        by_end[s] = k.mean(0)[::-1].copy()
        main_[n] = {"kept_pct": mean_ci(100 * k.mean(1)), "formula_long_pct": 100 * formula_kept(MEAN, s), "formula_1000years_pct": float(100 * age.mean()),
                    "rise_pct": float(100 * (x > 0).mean()), "rise_kept_pct": float(100 * k.sum() / (x > 0).sum()),
                    "stripes_mean": float(c.mean()), "stripes_q10": int(q_inv(c, .1)), "stripes_q90": int(q_inv(c, .9)), "stripes_min": int(c.min()), "stripes_max": int(c.max()),
                    "last50_pct": float(100 * k[:, -50:].mean()), "first900_pct": float(100 * k[:, :900].mean()),
                    "formula_last50_pct": float(100 * age[:50].mean()), "formula_read_after_years_pct": {str(m): float(100 * age[:m].mean()) for m in (10, 50, 100, 300, 1000)}}
    out["main"] = main_

    # 作り直し（2,000か所ずつ5通り）と、別の種の2万か所
    redo = {s: [] for s in SPREADS}
    for i in range(1, 6):
        q = draw_z(RNG([3957, i]))
        for s in SPREADS:
            k = kept(heights(changes(q, MEAN, s))) > 0; redo[s].append(float(100 * k.mean())); by_end[s] += k.mean(0)[::-1]
    big = {s: [] for s in SPREADS}
    for i in range(101, 111):
        q = draw_z(RNG([3957, i]))
        for s in SPREADS:
            big[s].append(100 * (kept(heights(changes(q, MEAN, s))) > 0).mean(1))
    out["redo"] = {NAME[s]: {"each": redo[s], "low_high": lo_hi(redo[s])} for s in SPREADS}
    out["big_20000"] = {NAME[s]: mean_ci(np.concatenate(big[s])) for s in SPREADS}

    # 増減の形
    out["shape"] = {}
    for name, kind, j in KINDS:
        q = draw_z(RNG([3957, j]), kind=kind)
        out["shape"][name] = {NAME[s]: float(100 * (kept(heights(changes(q, MEAN, s))) > 0).mean()) for s in SPREADS}
    # 1年を細かく分ける
    out["split"] = {str(c): split_years(c, n, m) for c, n, m in ((1, 2000, 500), (2, 2000, 500), (4, 2000, 250), (12, 2000, 100), (48, 2000, 50), (365, 200, 10))}
    dump(out, "a3957_main.json")

    write_csv(RES / "kept_years.csv", ["spread_mm", "kept_pct", "kept_ci_low", "kept_ci_high", "redo_low", "redo_high", "sites20000_pct", "formula_long_pct", "formula_1000years_pct", "rise_pct", "rise_kept_pct", "stripes_q10", "stripes_q90"],
              [[s, *main_[NAME[s]]["kept_pct"], *out["redo"][NAME[s]]["low_high"], out["big_20000"][NAME[s]][0]] + [main_[NAME[s]][k] for k in ("formula_long_pct", "formula_1000years_pct", "rise_pct", "rise_kept_pct", "stripes_q10", "stripes_q90")] for s in SPREADS])
    write_csv(RES / "split_and_shape.csv", ["setting", "sites", "spread_mm", "kept_pct", "kept_ci_low", "kept_ci_high"],
              [[f"1年を{c}回に分ける", v["sites"], s, *v["kept_pct"]] for c, d in out["split"].items() for s in SPREADS for v in [d[NAME[s]]]]
              + [[n, SITES, s, d[NAME[s]], "", ""] for n, d in out["shape"].items() for s in SPREADS])
    ages = {s: 100 * by_end[s][:100] / 6 for s in SPREADS}; form = {s: 100 * formula_by_age(s, 100) for s in SPREADS}
    write_csv(DATA / "kept_by_years_before_reading.csv", ["years_before_reading", *[f"kept_pct_{NAME[s]}" for s in SPREADS], *[f"formula_pct_{NAME[s]}" for s in SPREADS]],
              [[a + 1, *[float(ages[s][a]) for s in SPREADS], *[float(form[s][a]) for s in SPREADS]] for a in range(100)])

    # 図1：5年の例
    d = [3, 2, -4, 5, -1]; h = np.concatenate([[0], np.cumsum(d)]); left = naive_kept(d); base = [0, None, None, 1, None]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.3), gridspec_kw={"width_ratios": [2.4, 1]}, sharey=True)
    for i, v in enumerate(d):
        ax[0].bar(i + 1, abs(v), bottom=min(h[i], h[i + 1]), width=.55, color=LIGHT if v > 0 else "white", edgecolor=INK if v > 0 else GRAY, hatch=None if v > 0 else "///", lw=1)
        ax[0].text(i + 1, max(h[i], h[i + 1]) + .15, f"{v:+d}mm".replace("-", "−"), ha="center", fontsize=10)
        ax[0].plot([i + 1.275, i + 1.725], [h[i + 1]] * 2, color=INK, lw=.8, ls=":")
    ax[0].set_xticks(range(1, 6)); ax[0].set_xticklabels([f"{i}年目" for i in range(1, 6)]); ax[0].set_ylim(0, 7.2)
    ax[0].set_ylabel("水底の高さ（mm）"); ax[0].set_title("つもった年（塗り）と削れた年（斜線）")
    for i, b in enumerate(base):
        if b is not None:
            ax[1].bar(0, left[i], bottom=b, width=.7, color=LIGHT, edgecolor=INK); ax[1].text(0, b + left[i] / 2, f"{i + 1}年目の縞 {left[i]}mm", ha="center", va="center", fontsize=10)
    ax[1].set_xticks([]); ax[1].set_xlim(-.6, .6); ax[1].set_title("5年の終わりに残った縞")
    save(fig, "a3957_five_years.png", "出典：作成者が置いた5年の例（記事3957）。2年目は2mmつもったが、3年目に丸ごと削れた")

    # 図2：残る年の割合
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, s in enumerate(SPREADS):
        m, lo, hi = main_[NAME[s]]["kept_pct"]
        ax.bar(i, m, color=COLOR[s], width=.55); ax.plot([i, i], [lo, hi], color=INK, lw=1.5)
        ax.plot(np.linspace(i + .33, i + .43, 5), redo[s], "o", color=GRAY, ms=4, label="作り直し5通り" if i == 0 else None)
        ax.plot([i - .36, i + .36], [main_[NAME[s]]["formula_long_pct"]] * 2, ls=":", color=INK, lw=1.4, label="式の値（年が長く続くとき）" if i == 0 else None)
        ax.text(i, m + 2.2, f"{f2(m, 1)}%", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"ばらつき{NAME[s]}" for s in SPREADS]); ax.set_ylim(0, 100)
    ax.set_ylabel("縞が残る年（1,000年のうち、%）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("縞が残る年の割合（平均で1年に1mm高くなる場）")
    save(fig, "a3957_kept_years.png", SRC + "。2,000か所。棒の上の短い線は平均±1.96×標準誤差")

    # 図3：読む時に近い年
    fig, ax = plt.subplots(figsize=(8, 4.5)); a = np.arange(1, 101)
    for s in SPREADS:
        ax.plot(a, ages[s], "o", ms=3, color=COLOR[s], label=f"ばらつき{NAME[s]}"); ax.plot(a, form[s], ls=":", color=INK, lw=1.2)
    ax.plot([], [], ls=":", color=INK, label="式の値"); ax.set_xlim(101, 0); ax.set_ylim(0, 100)
    ax.set_xlabel("読む時から何年前か（1＝最後の年）"); ax.set_ylabel("縞が残っている割合（%）"); ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("読む時に近い年ほど、縞はまだ残っている")
    save(fig, "a3957_near_the_top.png", "出典：作成者が置いた架空のデータ（記事3957、乱数の種 3957 と作り直し5通り）。合わせて12,000か所")


if __name__ == "__main__":
    main()
