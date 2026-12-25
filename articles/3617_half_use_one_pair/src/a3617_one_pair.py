"""3617：歩く人の半分が1つの組に集まるときの踏み跡の広さ。使い方：python a3617_one_pair.py のあと python a3617_one_pair.py check"""
import copy, csv, json, sys
from common import *

VAR = {"別の6か所の出入り口": dict(gates=GATES_B), "感じ方のぶれを5%に": dict(feel=0.05), "踏まれていない草の歩きにくさを1.6に": dict(hard=1.6), "16方向に進める": dict(ways=16)}
SEEDS = (360901, 360902, 360903, 360904, 360905)
R4 = lambda v: round_half_up(v, 4)
band = lambda v: [R4(x) for x in mean_band(v)]                      # 平均・幅の下・幅の上
pct = lambda a, b: [R4(100 * x) for x in ratio_band(a, b)]          # 平均どうしの割り算（%）と幅
area = lambda s, line=LINE: cells(trail(s["trod"], line)).astype(float)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def write_json(name, d):
    (RES / name).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def checked(s):
    got = rounded(field_check(s)); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def lawn_map(ax, layers, title, gates=GATES):
    """芝生の地図。layers は（マス, 色, 名前）の並びで、後のものを上に塗る"""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    im = np.ones((SIDE, SIDE, 3)) * np.array(to_rgb("#f3f5ee")); im[~GRASS] = to_rgb("#d6d5cf")
    for m, c, _ in layers:
        im[m] = to_rgb(c)
    ax.imshow(im, origin="lower", interpolation="nearest"); ax.set_title(title, fontsize=11, pad=15)
    for (x, y), n in zip(gates, "ABCDEF"):
        dx, dy = (0, -1.7) if y == 0 else (0, 1.7) if y == SIDE - 1 else (-1.7, 0) if x == 0 else (1.7, 0)
        ax.plot(x, y, "o", color=INK, ms=4, clip_on=False); ax.text(x + dx, y + dy, n, ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    for v in ax.spines.values():
        v.set_visible(False)
    return [Patch(color=c, label=n) for _, c, n in layers]


SOURCE = "作成者が置いた架空の芝生（乱数の種 3609）"


NAMES = ["ABCDEF"[a] + "ABCDEF"[b] for a, b in PAIRS]


def share(j, sh):
    """組 j に sh、残り14組に残りを等分"""
    p = np.full(15, (1 - sh) / 14); p[j] = sh; return p


def main():
    base = simulate(keep_at=(30, 100)); fc = checked(base); a, a3, a7 = area(base), area(base, .3), area(base, .7)
    rows, maps, per = [], {}, {}; walked = by_pair_grass(base)
    for j, n in enumerate(NAMES):
        s = simulate(pair_p=share(j, .5)); b = area(s); per[n] = b.astype(int)
        rows.append([n, R4(straight_length()[PAIRS[j]]), int(rim_length()[PAIRS[j]])] + band(b) + pct(b, a) + [pct(area(s, .3), a3)[0], pct(area(s, .7), a7)[0], int((b >= a).sum()), *walked[j]])
        maps[n] = trail(s["trod"])[0]
        print(rows[-1], flush=True)
    head = ["組", "まっすぐな長さ_m", "ふちだけの長さ_m", "踏み跡のマス", "幅の下", "幅の上", "同じ人数の何%", "%の幅の下", "%の幅の上", "線3割_%", "線7割_%", "同じ人数の芝生以上の通り数", "1人が通った草のマス_始めの300人", "1人が通った草のマス_3000人", "1人が通った草のマス_終わりの300人"]
    write_csv(RES / "by_pair.csv", head, rows)
    write_csv(DATA / "lawns.csv", ["芝生", "どの組も同じ人数"] + NAMES, [[i + 1, int(a[i])] + [int(per[n][i]) for n in NAMES] for i in range(RUNS)])
    p = np.array([r[6] for r in rows]); low = [n for n, r in zip(NAMES, rows) if r[6] < 50]
    write_json("a3617_main.json", {"field_check": fc, "base": {"cells": band(a), "cells_line30": band(a3), "cells_line70": band(a7)}, "by_pair": {r[0]: dict(zip(head[1:], r[1:])) for r in rows},
                                   "mean_of_15_percent": R4(p.mean()), "median_of_15_percent": R4(np.sort(p)[7]), "under_50": low, "over_100": [n for n, r in zip(NAMES, rows) if r[6] > 100],
                                   "under_50_range": [min(r[6] for r in rows if r[0] in low), max(r[6] for r in rows if r[0] in low)]})
    fig_pair()
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.9))
    lawn_map(axs[0], [(trail(base["trod"])[0], BLUE, "")], f"どの組も同じ人数（{int(a[0])}マス）")
    for ax, n in zip(axs[1:], ("AB", "AD", "BE")):
        lawn_map(ax, [(maps[n], ORANGE, "")], f"半分が{n}に集まる（{int(per[n][0])}マス）")
    fig.suptitle("1つ目の芝生の、3,000人のあとの踏み跡", y=1.06); save(fig, "a3617_maps.png", f"60通りのうち番号がいちばん始めの芝生。灰色はふちの舗装路。{SOURCE}")


def by_pair_grass(base):
    """どの組も同じ人数の芝生で、組ごとの1人が通った草のマスの平均（始めの300人・3,000人・終わりの300人）"""
    g_to, _ = generators(); no = np.empty(base["grass"].shape, int); cum = np.cumsum(np.full(15, 1 / 15)); cum[-1] = 1.0
    for i in range(RUNS):
        for t in range(GROUPS):
            no[i, t] = np.searchsorted(cum, g_to[i].random(GROUP), side="right"); g_to[i].random(GROUP)
    mean = lambda a, b: np.bincount(no[:, a:b].ravel(), base["grass"][:, a:b].ravel(), 15) / np.bincount(no[:, a:b].ravel(), minlength=15)
    return [[R4(v) for v in q] for q in zip(mean(0, 30), mean(0, GROUPS), mean(-30, GROUPS))]


def compare(runs, seed, pairs, sh=.5, base=None, **kw):
    base = simulate(runs, seed=seed, **kw) if base is None else base; o = {}
    for n in pairs:
        s = simulate(runs, seed=seed, pair_p=share(NAMES.index(n), sh), **kw)
        o[n] = {"cells": band(area(s)), "percent": pct(area(s), area(base)), "percent_line30": pct(area(s, .3), area(base, .3)), "percent_line70": pct(area(s, .7), area(base, .7))}
    return {"base_cells": band(area(base)), "pairs": o}


def check():
    base = simulate(30); three = ("AD", "BE", "CF"); o = {"share": {}, "remake": {}, "cases": {}}
    for sh in (.3, .7):
        o["share"][f"{int(sh * 100)}%"] = compare(30, FIELD_SEED, ("AB",) + three, sh, base)
    o["share"]["50%"] = compare(30, FIELD_SEED, ("AB",) + three, .5, base); print("share", flush=True)
    for sd in SEEDS[:3]:
        o["remake"][str(sd)] = compare(30, sd, ("AB",) + three)
    o["remake_range"] = {n: [f(o["remake"][str(s)]["pairs"][n]["percent"][0] for s in SEEDS[:3]) for f in (min, max)] for n in ("AB",) + three}; print("remake", flush=True)
    for k, v in VAR.items():
        c = compare(20, FIELD_SEED, NAMES if "gates" in v or "hard" in v else ("AB",) + three, **v); q = {n: x["percent"][0] for n, x in c["pairs"].items()}
        c["min"] = min(q.items(), key=lambda t: t[1]); c["max"] = max(q.items(), key=lambda t: t[1]); c["mean"] = R4(np.mean(list(q.values()))); o["cases"][k] = c; print(k, c["min"], c["max"], flush=True)
    write_json("a3617_check.json", o)
    rows = [[g, k, n, x["cells"][0], *x["percent"], x["percent_line30"][0], x["percent_line70"][0]] for g, t in (("集まる割合", "share"), ("作り直し", "remake"), ("置き方", "cases")) for k, c in o[t].items() for n, x in c["pairs"].items()]
    write_csv(RES / "check.csv", ["確かめ", "中身", "組", "踏み跡のマス", "同じ人数の何%", "%の幅の下", "%の幅の上", "線3割_%", "線7割_%"], rows)
    fig_cases()


def fig_pair():
    d = json.loads((RES / "a3617_main.json").read_text(encoding="utf-8"))["by_pair"]; q = np.array([[d[n][k] for k in ("同じ人数の何%", "%の幅の下", "%の幅の上")] for n in NAMES]); p = q[:, 0]
    order = np.argsort(p, kind="stable"); fig, ax = plt.subplots(figsize=(8.4, 4.6)); y = np.arange(15)
    ax.barh(y, p[order], color=ORANGE, height=.68)
    lo, hi = q[order, 1], q[order, 2]
    ax.hlines(y, lo, hi, color=INK, lw=1.2); ax.axvline(100, color=BLUE, lw=2)
    for i, j in enumerate(order):
        ax.text(101.5 if 85 < hi[i] < 100 else hi[i] + 1.2, i, f"{p[j]:.1f}%" + ("（100%を超える）" if p[j] > 100 else ""), va="center", fontsize=9)
    ax.set_yticks(y, [NAMES[j] for j in order]); ax.set_xlim(0, 150); ax.set_ylim(-.7, 15.6); ax.text(101, 14.75, "どの組も同じ人数のとき（100%）", color=BLUE, fontsize=9, va="bottom", ha="left")
    ax.set_xlabel("踏み跡の広さ（どの組も同じ人数のときを100%とした割合）"); ax.set_ylabel("人の半分が集まる組"); ax.set_title("この場では、集まる組しだいで45%にも110%にもなる")
    save(fig, "a3617_by_pair.png", f"横線は芝生60通りの幅。{SOURCE}")


def fig_cases():
    o = json.loads((RES / "a3617_check.json").read_text(encoding="utf-8"))
    main_p = {n: v["同じ人数の何%"] for n, v in json.loads((RES / "a3617_main.json").read_text(encoding="utf-8"))["by_pair"].items()}
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); names = ["主な置き方"] + list(VAR); lab = ["主な置き方", "別の6か所の\n出入り口", "感じ方のぶれを\n5%に", "歩きにくさを\n1.6に", "16方向に\n進める"]
    for i, k in enumerate(names):
        q = main_p if i == 0 else {n: x["percent"][0] for n, x in o["cases"][k]["pairs"].items()}; v = np.array(list(q.values()))
        ax.scatter(np.full(len(v), i) + np.linspace(-.18, .18, len(v)), v, s=34, color=ORANGE if i == 0 else GRAY, zorder=3)
        for n in (max(q, key=q.get), min(q, key=q.get)):
            ax.text(i + .27, 94 if 97 < q[n] < 103 else q[n], f"{n} {q[n]:.0f}%", fontsize=9, va="center")
    ax.axhline(100, color=BLUE, lw=2); ax.text(2.2, 101.5, "どの組も同じ人数のとき（100%）", color=BLUE, fontsize=9, va="bottom"); ax.set_xticks(range(5), lab); ax.set_xlim(-.5, 4.75); ax.set_ylim(0, None)
    ax.set_ylabel("踏み跡の広さ（%）"); ax.set_title("置き方を変えると、集まる組ごとの割合も変わる"); save(fig, "a3617_cases.png", f"点は1つの組。ぶれ5%と16方向は AB・AD・BE・CF の4組だけ。A〜F は、別の6か所では場所が違う。{SOURCE}", y=-.04)


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
