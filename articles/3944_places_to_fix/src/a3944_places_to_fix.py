"""3944 でたらめな高さの並びを続けられる型に直すには何か所変えればよく、玉を3個に決めると何か所に増えるか（お手玉の投げ方）"""
import csv, json
from common import *
SRC = "出典：作成者が置いた架空の投げ方の場の数え上げ（乱数は使っていない。記事3944）"
r4 = lambda v: round_half_up(v, 4)
name = lambda s: "".join(map(str, s))
pct = lambda k, n: r4(100 * k / n)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def goals(n, balls=None, top=TOP, low=0):
    """直した先になれる並び（全部0は除く）"""
    v = good_rows(n, balls, top, low).astype(np.int8)
    return v[v.sum(axis=1) > 0]


def fewest(a, v):
    """並びごとに、いちばん近い直し先までの違う拍の数と、その近さの直し先が何通りあるか"""
    best = np.full(len(a), a.shape[1] + 1, dtype=np.int8); ways = np.zeros(len(a), dtype=np.int64)
    for g in v:
        d = (a != g).sum(axis=1).astype(np.int8)
        ways = np.where(d < best, 1, ways + (d == best)); best = np.minimum(best, d)
    return best, ways


def by_spread(n, v, top=TOP):
    """別の作り：直した先から始め、1か所ずつ変えて広げる。並びごとに、初めて着いた広げの回数"""
    base = (top + 1) ** np.arange(n)[::-1]; far = np.full((top + 1) ** n, -1); line = {int((g * base).sum()) for g in v.astype(int)}; k = 0
    while line:
        for c in line: far[c] = k
        more = set()
        for c in line:
            for b in base.tolist():
                own = c // b % (top + 1)
                more.update(c + (h - own) * b for h in range(top + 1))
        line = {c for c in more if far[c] < 0}; k += 1
    return far


def summary(x):
    return {"rows": len(x), "mean": r4(x.mean()), "counts": np.bincount(x).tolist(), "pct": [pct(int(c), len(x)) for c in np.bincount(x)]}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["main"], out["by_total"], out["ways_to_fix"], out["check"], keep = {}, {}, {}, {}, {}
    for n in (3, 4, 5, 6):
        a = all_rows(n).astype(np.int8); x, wx = fewest(a, goals(n)); y, wy = fewest(a, goals(n, 3)); keep[n] = (a, x, y)
        out["main"][n] = {"any_balls": summary(x), "three_balls": summary(y), "same_pct": pct(int((x == y).sum()), len(a)), "extra_counts": np.bincount(y - x).tolist(), "goals_any": len(goals(n)), "goals_three": len(goals(n, 3))}
        if n in (4, 5):
            s = a.sum(axis=1); out["by_total"][n] = {int(t): {"rows": int((s == t).sum()), "any_balls": r4(x[s == t].mean()), "three_balls": r4(y[s == t].mean())} for t in range(0, 5 * n + 1)}
            rest = s != 3 * n; whole = s % n == 0
            out["by_total"][n]["mean3"] = {"rows": int((~rest).sum()), "any_balls": r4(x[~rest].mean()), "three_balls": r4(y[~rest].mean()), "differ": int((x != y)[~rest].sum())}
            out["by_total"][n]["other"] = {"rows": int(rest.sum()), "any_balls": r4(x[rest].mean()), "three_balls": r4(y[rest].mean())}
            out["by_total"][n]["mean_whole"] = {"rows": int(whole.sum()), "any_balls": r4(x[whole].mean()), "three_balls": r4(y[whole].mean())}
            f = lambda b, w: {"rows": int((b == 1).sum()), "mean_ways": r4(w[b == 1].mean()), "one_way_only": int(((b == 1) & (w == 1)).sum()), "one_way_only_pct": pct(int(((b == 1) & (w == 1)).sum()), int((b == 1).sum())), "most_ways": int(w[b == 1].max())}
            out["ways_to_fix"][n] = {"any_balls": f(x, wx), "three_balls": f(y, wy)}
        if n < 6:
            out["check"][n] = {"rows": len(a), "mismatch": int((by_spread(n, goals(n)) != x).sum() + (by_spread(n, goals(n, 3)) != y).sum())}
    # 置き方を変える
    out["settings"] = {}
    for label, low, top in (("高さ0〜5（主な場）", 0, 5), ("高さ0〜6", 0, 6), ("高さ0〜7", 0, 7), ("高さ1〜5（0を使わない）", 1, 5)):
        out["settings"][label] = {}
        for n in (4, 5):
            a = all_rows(n, top, low).astype(np.int8)
            out["settings"][label][n] = {"any_balls": r4(fewest(a, goals(n, None, top, low))[0].mean()), **{f"balls{b}": r4(fewest(a, goals(n, b, top, low))[0].mean()) for b in (1, 2, 3, 4)}}
    # 直した先からくり返しの並び（5151・3333 など）を除く
    out["no_repeats"] = {}
    for n in (4, 5):
        g = lambda b: np.array([r for r in goals(n, b).tolist() if len(set(turns(tuple(r)))) == n], dtype=np.int8)
        out["no_repeats"][n] = {"any_balls": r4(fewest(keep[n][0], g(None))[0].mean()), "three_balls": r4(fewest(keep[n][0], g(3))[0].mean())}
    a, x, y = keep[4]; out["examples4"] = {name(r): [int(p), int(q)] for r, p, q in zip(a.tolist(), x, y) if name(r) in ("5432", "4413", "5151", "5512", "1111", "0123", "5555", "4321")}
    json.dump(out, open(RES / "a3944_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "places_to_fix.csv", ["beats", "goal", "places", "rows", "pct"], [(n, g, k, c, p) for n, v in out["main"].items() for g, l in (("玉は何個でもよい", "any_balls"), ("玉3個に決める", "three_balls")) for k, (c, p) in enumerate(zip(v[l]["counts"], v[l]["pct"]))])
    write(RES / "settings.csv", ["heights", "beats", "any_balls", "balls1", "balls2", "balls3", "balls4"], [(l, n, *v.values()) for l, d in out["settings"].items() for n, v in d.items()])
    write(DATA / "rows_4beats.csv", ["row", "places_any_balls", "places_three_balls"], [(name(r), int(p), int(q)) for r, p, q in zip(a.tolist(), x, y)])

    # 図1：直す所の数の分布
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True); fig.subplots_adjust(wspace=.08)
    for q, n in zip(ax, (4, 5)):
        for j, (g, c, l) in enumerate((("any_balls", BLUE, "玉は何個でもよい"), ("three_balls", ORANGE, "玉3個に決める"))):
            v = out["main"][n][g]; X = np.arange(len(v["pct"])) + (j - .5) * .4
            q.bar(X, v["pct"], .38, color=c, label=f"{l}（平均 {round_half_up(v['mean'], 2):.2f}か所）")
            for a_, h in zip(X, v["pct"]): q.text(a_, h + .8, f"{round_half_up(h, 1)}", ha="center", fontsize=9)
        m = max(len(out["main"][n][g]["pct"]) for g in ("any_balls", "three_balls")); q.set_xticks(range(m)); q.set_xticklabels(["直さない"] + [f"{k}か所" for k in range(1, m)]); q.set_title(f"{n}拍（{out['main'][n]['any_balls']['rows']:,}通り）"); q.legend(frameon=False, fontsize=9.5, loc="upper right"); q.set_ylim(0, 78)
    ax[0].set_ylabel("並びの割合（%）")
    save(fig, "a3944_places.png", SRC)

    # 図2：始めの高さの合計ごと
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True); fig.subplots_adjust(wspace=.08)
    for q, n in zip(ax, (4, 5)):
        d = out["by_total"][n]; X = range(5 * n + 1)
        q.plot([t / n for t in X], [d[t]["any_balls"] for t in X], "-o", ms=4, color=BLUE, label="玉は何個でもよい"); q.plot([t / n for t in X], [d[t]["three_balls"] for t in X], "--s", ms=4, color=ORANGE, label="玉3個に決める")
        q.axvline(3, color=INK, ls=":", lw=1); q.set_title(f"{n}拍"); q.set_xlabel("始めの並びの、高さの平均（点線は3）"); q.set_ylim(0, 3.4); q.set_xticks(range(6))
    ax[0].set_ylabel("直す所の平均（か所）"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.04))
    save(fig, "a3944_by_average.png", SRC)

    # 図3：決める玉の数
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); L = [("any_balls", "何個でも"), ("balls1", "1個"), ("balls2", "2個"), ("balls3", "3個"), ("balls4", "4個")]
    for j, n in enumerate((4, 5)):
        v = [out["settings"]["高さ0〜5（主な場）"][n][k] for k, _ in L]; X = np.arange(5) + (j - .5) * .4
        ax.bar(X, v, .38, color=[BLUE, GRAY, GRAY, ORANGE, GRAY], hatch="" if j == 0 else "//", edgecolor="white")
        for a_, h in zip(X, v): ax.text(a_, h + .04, f"{round_half_up(h, 2):.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l in L]); ax.set_ylim(0, 3.2); ax.set_ylabel("直す所の平均（か所）"); ax.set_xlabel("直した先の玉の数"); ax.set_title("玉の数をどう決めるかで、直す所の平均は変わる（高さ0〜5）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=GRAY, ec="white", label="4拍"), plt.Rectangle((0, 0), 1, 1, fc=GRAY, ec="white", hatch="//", label="5拍")], frameon=False, loc="upper left")
    save(fig, "a3944_by_balls.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
