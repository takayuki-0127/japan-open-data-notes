"""3719 むらを25区画・100区画・400区画に分けて測ると、むらが10%を切ったと言えるまでの回数は何回ずつ違うのか？（粘土のこね混ぜ）

同じ粘土の同じ回数の断面を、縦横5・10・20（と7・14・28）に分けて測る。場の乱数だけを使い、この記事の番号の種は使わない。
"""
import csv, json, time
from common import *

BASE = dict(seed=FIELD_SEED, runs=RUNS, grains=GRAINS, low=LOW, high=HIGH, style="fold", side=SIDE, sides=False)
KNEAD_WAYS = [("切って重ねる", dict(style="cut")), ("折る場所3〜7割", dict(low=0.3, high=0.7)), ("折る場所4.5〜5.5割", dict(low=0.45, high=0.55)),
              ("折る側でたらめ", dict(sides=True)), ("64区画", dict(side=8)), ("144区画", dict(side=12))]
REMAKES = [FIELD_SEED * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空の粘土の断面（乱数の種 3717）"


def follow(folds, line=None, area=LEFT_HALF, places=None, **kw):
    """粘土ごとにこね、むら［粘土×（始め・1回・…）］を返す。line を置くと、下回った所で止めて残りは空のまま。
    area は色の付いた所（粘土ごとに変えるときは関数）、places は折る場所［粘土×回目］"""
    o = dict(BASE, **kw)
    c = draw_places(o["seed"], o["runs"], o["low"], o["high"]) if places is None else places
    side_flip = draw_sides(o["seed"], o["runs"]) if o["sides"] else None
    out = np.full((o["runs"], folds + 1), np.nan)
    for r in range(o["runs"]):
        x, y = draw_grains(r, o["seed"], o["grains"], area(r) if callable(area) else area)
        out[r, 0] = unevenness(counts(x, y, o["side"]))
        for k in range(folds):
            if side_flip is not None and side_flip[r, k]:
                x = 1 - x
            x, y = fold(x, y, c[r, k], o["style"])
            out[r, k + 1] = unevenness(counts(x, y, o["side"]))
            if line is not None and out[r, k + 1] < line:
                break
    return out


def times(u, line=MIXED):
    """線を初めて下回った回数。下回らない粘土があれば止める"""
    n = first_below(u, line)
    if (n < 0).any():
        raise RuntimeError("線を下回らない粘土がある")
    return n


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(t) for k, t in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(t) for t in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 6) if np.isfinite(v) else None
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[clean(t) for t in r] for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        if len({len(r) for r in csv.reader(f)}) != 1:
            raise RuntimeError("列の数がそろわない")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


T0 = time.process_time()


def say(*a):
    print(f"[{time.process_time() - T0:.0f}s]", *a, flush=True)


LINE = .10
SIDES = (5, 10, 20)


def raw_unevenness(k):
    """粒の数え方から来る散らばりを引かないむら"""
    return float(np.std(k * k.size / k.sum()))


def many_sides(folds, grid=SIDES, line=None, raw=False, **kw):
    """同じ断面を、分け方ごとに測る。むら［分け方×粘土×（始め・1回・…）］と、引かないむら。line を置くと、全部の分け方で下回った所で止める"""
    o = dict(BASE, **kw); c = draw_places(o["seed"], o["runs"], o["low"], o["high"])
    side_flip = draw_sides(o["seed"], o["runs"]) if o["sides"] else None
    a = np.full((len(grid), o["runs"], folds + 1), np.nan); b = a.copy()
    for r in range(o["runs"]):
        x, y = draw_grains(r, o["seed"], o["grains"]); done = set()
        for k in range(folds + 1):
            if k:
                if side_flip is not None and side_flip[r, k - 1]:
                    x = 1 - x
                x, y = fold(x, y, c[r, k - 1], o["style"])
            for i, m in enumerate(grid):
                t = counts(x, y, m); a[i, r, k] = unevenness(t); b[i, r, k] = raw_unevenness(t)
                if line is not None and (b if raw else a)[i, r, k] < line: done.add(i)
            if len(done) == len(grid): break
    return a, b


def steps(ns, sides=SIDES):
    """分け方ごとの回数と、隣り合う分け方の差"""
    out = {"folds": {str(m * m): {"mean": mean_band(n), "earliest": n.min(), "latest": n.max(), "p10": q_inv(n, .1), "p90": q_inv(n, .9)} for m, n in zip(sides, ns)}, "steps": {}}
    for (m, a), (q, b) in zip(list(zip(sides, ns))[:-1], list(zip(sides, ns))[1:]):
        d = b - a
        out["steps"][f"{m * m}→{q * q}"] = {"mean": mean_band(d), "fewer": (d < 0).sum(), "same": (d == 0).sum(), "dist": {int(i): int(j) for i, j in zip(*np.unique(d, return_counts=True))}}
    return out


def main():
    out = {"field_check": check()}; say("場の確かめ", out["field_check"]["all_equal"])
    six = (5, 7, 10, 14, 20, 28); main3 = [six.index(m) for m in SIDES]; folds = 15
    a, b = many_sides(folds, six)
    n6 = [times(t, LINE) for t in a]; n = [n6[i] for i in main3]
    out["main"] = steps(n); say("主な値", clean(out["main"]))
    out["six"] = steps(n6, six)
    out["line_5"] = steps([times(a[i], .05) for i in main3]); out["line_15"] = steps([times(a[i], .15) for i in main3]); out["line_20"] = steps([times(a[i], .20) for i in main3])
    out["by_fold"] = {str(m * m): a[i].mean(0) for i, m in enumerate(six)}
    # 粒の数え方から来る散らばりを引かないとき
    out["not_subtracted"] = steps([times(b[i], LINE) for i in main3])
    out["not_subtracted"]["later_by"] = {str(m * m): mean_band(times(b[i], LINE) - times(a[i], LINE)) for i, m in zip(main3, SIDES)}
    out["not_subtracted"]["grain_part"] = {str(m * m): np.sqrt((m * m - 1) / GRAINS) for m in six}
    out["not_subtracted"]["line_5_never_within_15"] = {str(m * m): (np.nanmin(b[i], 1) >= .05).sum() for i, m in zip(main3, SIDES)}
    say("引かないとき", clean(out["not_subtracted"]))

    def run(**o): return [times(t, LINE) for t in many_sides(18, line=LINE, **o)[0]]
    out["ways"] = {t: steps(run(**o)) for t, o in KNEAD_WAYS if "side" not in o}
    say("置き方", {k: [d["mean"][0] for d in v["folds"].values()] for k, v in out["ways"].items()})
    out["remakes"] = {s: steps(run(seed=s)) for s in REMAKES}
    rng = lambda key, t: [f(v[key][t]["mean"][0] for v in out["remakes"].values()) for f in (min, max)]
    out["remake_range"] = {"folds": {t: rng("folds", t) for t in out["main"]["folds"]}, "steps": {t: rng("steps", t) for t in out["main"]["steps"]},
                           "fewer": sum(d["fewer"] for v in out["remakes"].values() for d in v["steps"].values())}
    say("作り直し", clean(out["remake_range"]))
    out["grains"] = {}; out["grains_not_subtracted"] = {}
    for g in (50_000, 100_000, 200_000):
        if g == GRAINS: p, q = [a[i] for i in main3], [b[i] for i in main3]
        else: p, q = many_sides(18, line=LINE, raw=True, grains=g)
        out["grains"][str(g)] = steps([times(t, LINE) for t in p]); out["grains_not_subtracted"][str(g)] = steps([times(t, LINE) for t in q])
    say("粒の数", *[{k: [d["mean"][0] for d in v["folds"].values()] for k, v in out[t].items()} for t in ("grains", "grains_not_subtracted")])

    json.dump(clean(out), open(RES / "a3719_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = []
    for kind, group in [("主な場", {"線10%": out["main"]}), ("線", {"5%": out["line_5"], "15%": out["line_15"], "20%": out["line_20"]}), ("粒の数え方の分を引かない", {"線10%": out["not_subtracted"]}), ("こね方", out["ways"]), ("作り直し", out["remakes"]),
                        ("粒の数", out["grains"]), ("粒の数・引かない", out["grains_not_subtracted"])]:
        for t, v in group.items(): rows.append([kind, str(t)] + [z for d in v["folds"].values() for z in d["mean"]] + [z for d in v["steps"].values() for z in d["mean"]])
    write_csv(RES / "variants.csv", ["種類", "置き方"] + [f"{s}{e}" for s in ("25区画の回数", "100区画の回数", "400区画の回数", "25から100の差", "100から400の差") for e in ("", "（幅の下）", "（幅の上）")], rows)
    write_csv(RES / "unevenness_by_fold.csv", ["折った回数"] + [f"{m * m}区画のむらの平均" for m in six], [[k] + [a[i, :, k].mean() for i in range(6)] for k in range(folds + 1)])
    write_csv(DATA / "folds_per_clay.csv", ["粘土の番号"] + [f"{m * m}区画の回数" for m in six], [[r + 1] + [t[r] for t in n6] for r in range(RUNS)])

    # 図1：同じ断面を3通りに分ける。3つの回数が7・8・9回（平均に近い）の粘土のうち、番号の若いもの
    pick = int(np.flatnonzero((n[0] == 7) & (n[1] == 8) & (n[2] == 9))[0]); x, y = knead(*draw_grains(pick), draw_places()[pick, :7])[1:]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.7), layout="constrained")
    for i, m in enumerate(SIDES):
        t = counts(x, y, m); im = ax[i].imshow(t * m * m / GRAINS * .5 * 100, origin="lower", cmap="Greys", vmin=20, vmax=80, extent=(0, 1, 0, 1))
        ax[i].set(xticks=[], yticks=[]); ax[i].set_title(f"{m * m}区画：むら{round_half_up(a[main3[i], pick, 7] * 100, 1)}%"); [s.set_visible(True) for s in ax[i].spines.values()]
    fig.colorbar(im, ax=ax, label="区画の色の割合（%）", shrink=.8, extend="both"); fig.suptitle(f"同じ粘土の同じ7回目でも、細かく分けるほどむらが大きく出る（{pick + 1}番の粘土）")
    save(fig, "a3719_same_section_three_ways.png", SRC + "。10%を切る回数が7・8・9回と平均に近い粘土のうち、番号のいちばん若いもの")

    # 図2：区画の数と回数
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for i, m in enumerate(six):
        v = out["six"]["folds"][str(m * m)]["mean"]; ax.bar(i, v[0], color=BLUE, width=.66, label="200個の平均" if i == 0 else None); ax.plot([i, i], v[1:], color=INK, lw=1.5, label="平均の幅" if i == 0 else None)
        ax.text(i, v[0] + .25, f"{round_half_up(v[0], 3):g}回", ha="center")
        if m in SIDES:
            q = [t["folds"][str(m * m)]["mean"][0] for t in out["remakes"].values()]; ax.plot(i + .2 + np.zeros(5), q, "o", color=GRAY, ms=4.5, mec="white", mew=.6, label="作り直し5通り" if m == 5 else None)
    ax.set_xticks(range(6), [f"{m * m}区画\n（縦横{m}）" for m in six]); ax.set(ylabel="むらが10%を切るまでの回数（回）", ylim=(0, 12)); ax.set_title("区画の一辺を半分にするごとに、1回あまり遅く「混ざった」になる（この場）"); ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9.5)
    save(fig, "a3719_folds_by_cells.png", SRC)

    # 図3：粒の数え方の分を引かないと
    fig, ax = plt.subplots(figsize=(8.8, 4.9)); w = .36
    for i, m in enumerate(SIDES):
        for j, (key, col, t) in enumerate([("main", BLUE, "引いた値（主な場）"), ("not_subtracted", GRAY, "引かない値")]):
            v = out[key]["folds"][str(m * m)]["mean"]; ax.bar(i + (j - .5) * w, v[0], width=w * .95, color=col, label=t if i == 0 else None); ax.plot([i + (j - .5) * w] * 2, v[1:], color=INK, lw=1.4)
            ax.text(i + (j - .5) * w, v[0] + .25, f"{round_half_up(v[0], 3):g}回", ha="center")
    ax.set_xticks(range(3), [f"{m * m}区画" for m in SIDES]); ax.set(ylabel="むらが10%を切るまでの回数（回）", ylim=(0, 12)); ax.set_title("粒の数え方から来る散らばりを引かないと、400区画がいちばん遅れる"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3719_grain_part.png", SRC + "。黒い縦線は平均の幅。1つの粘土に粒10万個")
    say("終わり")


if __name__ == "__main__":
    main()
