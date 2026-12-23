"""記事3143：入れかえを100回でやめると、1,500回で減る交差の何割までしか減らせないか。減らした割合と、残る数の比べ"""
NO = 3143
import csv, json
import numpy as np
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, FIELD_SEED, FIELD_EXPECTED, UNIT, links_random, links_groups,
                    links_center, start_places, tries, spots_circle, spots_grid, make_table, crossings, codes, count_pairs, improve,
                    mean_band, ratio_band, q_inv, round_half_up, field_check, rounded)

SEEDS = (314101, 314102, 314103, 314104, 314105)          # 場の作り直し5通り
SRC = "出典：作成者が置いた架空のデータ（記事%d、乱数の種 3141）。" % NO


def r4(x):
    return round_half_up(x, 4)


def show(x, nd=1):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def mean3(v):
    """平均と幅の下・上"""
    return [r4(x) for x in mean_band(v)]


def ratio3(a, b, k=1.0):
    """合計どうしの割り算と幅の下・上。k=100 なら%"""
    return [r4(k * x) for x in ratio_band(a, b)]


def less3(a, b):
    """a は b より何%少ないか、と幅の下・上"""
    r, lo, hi = ratio_band(a, b)
    return [r4(100 * (1 - r)), r4(100 * (1 - hi)), r4(100 * (1 - lo))]


def points(v, qs=(.1, .5, .9)):
    return [r4(q_inv(v, q)) for q in qs]


def pct(mask):
    return r4(100 * float(np.mean(mask)))


def expect(T, m):
    """式：でたらめな m 本の交差の平均＝線の組の数×（同じ見込みで選んだ2組の線が交わる割合）"""
    x = T["cross"]; k = len(x)
    return m * (m - 1) / 2 * float(x.sum()) / (k * (k - 1))


def span(v):
    return [min(v), max(v)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def write_json(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


MANY = (10, 30, 50, 100, 200, 300, 500, 1000, 1500, 3000)


def one(m=40, n=20, S=None, kind="random", seed=FIELD_SEED, marks=(100, 1500), equal=True):
    """回数ごとの交差の数［図］。0 は始めの並び"""
    T = make_table(spots_circle(n) if S is None else S); p = start_places(n, seed)
    E = {"random": lambda: links_random(m, n, seed), "groups": lambda: links_groups(seed=seed), "center": lambda: links_center(seed=seed)}[kind]()
    q = improve(E, p, T, *tries(n, max(marks), seed), marks=marks, equal=equal)
    return {0: crossings(E, p, T), **{t: crossings(E, z, T) for t, z in q.items()}}


def part(c, t=100):
    """（始め−t 回後）の合計÷（始め−1,500回後）の合計、%"""
    return ratio3(c[0] - c[t], c[0] - c[1500], 100)


def facts(c):
    return {"start": mean3(c[0]), "after_100": mean3(c[100]), "after_1500": mean3(c[1500]), "share_pct": part(c), "times_left": ratio3(c[100], c[1500]), "more_left": mean3(c[100] - c[1500])}


def main():
    out = {"field_check": check_field()}; c = one(marks=MANY); out["main"] = facts(c)
    out["main"]["left_of_start_pct"] = {"100": ratio3(c[100], c[0], 100), "1500": ratio3(c[1500], c[0], 100)}
    out["by_moves"] = {str(t): {"crossings": mean3(c[t]), "share_pct": part(c, t), "times_left": ratio3(c[t], c[1500])} for t in MANY}
    f = 100 * (c[0] - c[100]) / (c[0] - c[1500]); g = c[100] / c[1500]
    out["per_figure"] = {"share_pct_p10_p50_p90": points(f), "share_pct_min_max": points(f, (0, 1)), "times_left_p10_p50_p90": points(g), "more_left_p10_p50_p90": points(c[100] - c[1500]), "as_few_as_1500_pct": pct(c[100] <= c[1500]), "twice_or_more_left_pct": pct(g >= 2)}
    cases = {"lines20": dict(m=20), "lines60": dict(m=60), "nodes10": dict(n=10), "nodes40": dict(n=40), "grid": dict(S=spots_grid()), "groups": dict(kind="groups"), "center": dict(kind="center"), "only_when_fewer": dict(equal=False)}
    out["cases"] = {k: facts(one(**kw)) for k, kw in cases.items()}
    e = [one(seed=s) for s in SEEDS]; out["remake"] = [{"seed": s, "share_pct": part(x)[0], "times_left": ratio3(x[100], x[1500])[0], "more_left": mean3(x[100] - x[1500])[0]} for s, x in zip(SEEDS, e)]
    out["remake_range"] = {k: span([x[k] for x in out["remake"]]) for k in ("share_pct", "times_left", "more_left")}
    write_json(out)
    flat = lambda k, b: {k: b[0], k + "_low": b[1], k + "_high": b[2]}
    write_csv(RES / "by_moves.csv", [{"moves": t, **{a: b for k, v in out["by_moves"][str(t)].items() for a, b in flat(k, v).items()}} for t in MANY])
    write_csv(RES / "cases.csv", [{"case": k, **{a: b for j, w in v.items() if isinstance(w, list) for a, b in flat(j, w).items()}} for k, v in [("main", out["main"]), *out["cases"].items()]])
    write_csv(DATA / "crossings_per_figure.csv", [{"figure": i + 1, "start": int(c[0][i]), "after100": int(c[100][i]), "after1500": int(c[1500][i]), "share_pct": r4(f[i])} for i in range(len(f))])

    # 図1：回数と残る交差
    fig, ax = plt.subplots(figsize=(8.8, 4.9)); t = (0,) + MANY[:-1]; y = [float(c[k].mean()) for k in t]; ax.plot(t, y, color=INK, lw=1.6, marker="o", ms=3.5, zorder=1)
    for k, col, nm, ha, dx in ((0, ORANGE, "始め", "left", 25), (100, LIGHT, "100回でやめた所", "left", 25), (1500, BLUE, "1,500回後", "right", 0)):
        v = float(c[k].mean()); ax.plot(k, v, "o", ms=11, color=col, mec=INK, mew=.8 if k == 100 else 0, zorder=3, label=nm, ls="none"); ax.text(k + dx, v + 9, f"{show(v)}か所", ha=ha, fontsize=11)
    ax.set_ylim(0, 240); ax.set_xlim(-30, 1560); ax.set_xlabel("入れかえを試した回数"); ax.set_ylabel("残る交差（か所、1,000枚の平均）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"100回で、1,500回で減る分の{show(out['main']['share_pct'][0])}%が減るが、残る交差は{show(out['main']['times_left'][0], 2)}倍", fontsize=12.5); save(fig, f"a{NO}_by_moves.png", SRC + "丸20個・線40本・円の上", y=-.02)

    # 図2：1枚ごと
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); ax.hist(f, bins=np.arange(np.floor(f.min() / 2.5) * 2.5, 100.1, 2.5), color=LIGHT, edgecolor=INK, lw=.6, label="100回でやめた図（1,000枚）"); ax.axvline(100, color=INK, ls=":", lw=1.5); top = ax.get_ylim()[1]
    ax.text(99.4, top * .8, "1,500回後と\n同じ数", ha="right", fontsize=10)
    ax.set_ylim(0, top); ax.set_xlabel("1,500回で減る分の何%が、100回で減ったか（1枚ごと）"); ax.set_ylabel("図の枚数"); ax.legend(frameon=False, loc="upper left"); ax.set_title("1枚ごとの割合は大きく散らばり、1,500回後に届いた図はない")
    save(fig, f"a{NO}_per_figure.png", SRC + "丸20個・線40本・円の上", y=-.02)

    # 図3：置き方ごとの、減らした割合と残る倍率
    rows = (("線40本（主）", out["main"]), ("線20本", out["cases"]["lines20"]), ("線60本", out["cases"]["lines60"]), ("丸10個", out["cases"]["nodes10"]), ("丸40個", out["cases"]["nodes40"]), ("格子", out["cases"]["grid"]), ("組に分かれる", out["cases"]["groups"]), ("中心に集まる", out["cases"]["center"]))
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True)
    for ax, k, nd, u, lim, xl in ((axs[0], "share_pct", 1, "%", 122, "1,500回で減る分の何%が、100回で減ったか"), (axs[1], "times_left", 2, "倍", 6.8, "残る交差は1,500回後の何倍か")):
        for i, (nm, r) in enumerate(rows):
            b = r[k]; ax.barh(-i, b[0], height=.62, color=LIGHT, edgecolor=INK, lw=.7, label="100回でやめた図" if i == 0 else None); ax.plot(b[1:], [-i, -i], color=INK, lw=1.3); ax.text(max(b[2], 101.5 if nd == 1 and b[2] > 97 else 0) + lim * .012, -i, show(b[0], nd) + u, va="center", fontsize=10)
        ax.axvline(100 if nd == 1 else 1, color=INK, ls=":", lw=1.2, label="1,500回後"); ax.set_xlim(0, lim); ax.set_xlabel(xl)
    axs[1].legend(frameon=False, fontsize=10, loc="lower right"); axs[0].set_yticks([-i for i in range(len(rows))]); axs[0].set_yticklabels([r[0] for r in rows]); fig.suptitle("減らした割合が大きくても、残る交差が何倍かは別に決まる", fontsize=13, y=.99)
    save(fig, f"a{NO}_other_cases.png", SRC + "断りのない所は丸20個・線40本・円の上・でたらめなつながり。細い横線は95%の幅", y=-.03)
    print("all_equal", out["field_check"]["all_equal"]); print(json.dumps({k: x for k, x in out.items() if k != "field_check"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
