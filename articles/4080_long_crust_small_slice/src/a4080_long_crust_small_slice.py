"""4080 切る中心が1cm・2cmずれると、耳（ふち）の長い切れの方が小さい組は、8切れの中の組の何%ずつなのか？（丸い生地の切り分け）

4本の直線が、生地の中心から離れた同じ点を通る。8切れから2切れを取る28組のうち、耳は長いのに広さは小さい組（逆の組）を数える。
ぶれの大きさとずれの大きさを組み合わせて、逆の組がいちばん多くなるずれを見る。
"""
import csv, json, time
from common import *

NO = 4080
SRC = f"出典：作成者が置いた架空の丸い生地（記事{NO}。乱数の種 {NO}）"
BIG = 100000


def gen(part=1, seed=None):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]、別の種の大きな数え直しは [記事番号, 9]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, part])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    assert len(set(head)) == len(head) and all(len(r) == len(head) for r in rows)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)


def mid(v):
    """真ん中の値と95%の幅"""
    m, lo, hi = middle(v)
    return {"middle": m, "low": lo, "high": hi}


def share(hit):
    return {"pct": 100 * np.mean(hit), "half_width": 100 * half_width(hit)}


def avg(v):
    return {"mean": np.mean(v), "half_width": half_width(v)}


def low_high(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    a = np.array(rows, float)
    return {"smallest": a.min(0), "largest": a.max(0)}


def draw_dough(ax, ways, x, y, fills, texts=None, pale=1.0):
    """丸い生地を1枚描く。ways は点 (x, y) からふちへ向かう向き（小さい順）、fills は切れごとの色"""
    c, s = np.cos(ways), np.sin(ways)
    b = x * c + y * s
    r = -b + np.sqrt(b * b + R * R - x * x - y * y)
    e = np.arctan2(y + r * s, x + r * c)
    n = len(ways)
    for i in range(n):
        t = np.linspace(0, (e[(i + 1) % n] - e[i]) % (2 * math.pi), 60) + e[i]
        px, py = np.r_[x, R * np.cos(t)], np.r_[y, R * np.sin(t)]
        ax.fill(px, py, facecolor=fills[i] or "white", edgecolor=INK, lw=1.1, alpha=pale if fills[i] else 1)
        ax.fill(px, py, facecolor="none", edgecolor=INK, lw=1.1)
        if texts:
            m = t[30]
            ax.text(x + .66 * (R * math.cos(m) - x), y + .66 * (R * math.sin(m) - y), texts[i], ha="center", va="center", fontsize=9, color=INK)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-R - .6, R + .6); ax.set_ylim(-R - .6, R + .6)

OFFS = (0, .5, 1, 1.5, 2, 3)


def slices(z, turn, off, blur=BLUR, n=8, spokes=False):
    a = np.sort(np.arange(n) * 2 * math.pi / n + blur * DEG * z[:, :n], 1) if spokes else both_ways(line_angles(z, n, blur))
    return round_slices(a, off * np.cos(turn), off * np.sin(turn))


def reversed_pairs(a, rim):
    """逆の組かどうか（枚×組）。広さか耳が同じ組（差0.000001未満）は、逆に数えない"""
    i, j = np.triu_indices(a.shape[1], 1)
    da, dr = a[:, i] - a[:, j], rim[:, i] - rim[:, j]
    return (da * dr < 0) & (np.abs(da) > 1e-6) & (np.abs(dr) > 1e-6), np.abs(da) / np.maximum(a[:, i], a[:, j])


def rate(z, turn, off, blur=BLUR, **k):
    return reversed_pairs(*slices(z, turn, off, blur, **k))[0].mean(1)


def look(z, turn, off, blur):
    a, rim = slices(z, turn, off, blur); bad, gap = reversed_pairs(a, rim); m = bad.mean(1)
    d = {"reversed": share_mean(m), "at_least_one": share(m > 0), "gap_of_reversed_pct": 100 * gap[bad].mean() if bad.any() else 0.0,
         "area_per_rim_ratio": np.median(ratio(a / rim))}
    if off:
        d["longest_is_not_largest"] = share(a.argmax(1) != rim.argmax(1))
    return d


def share_mean(m):
    return {"pct": 100 * m.mean(), "half_width": 100 * half_width(m)}


def by_hand(z, turn, runs=300, parts=2000):
    """別の作り：1切れを細い三角形2,000個に分けて広さを、ふちの点の向きの差から耳を出し、1組ずつ見る。逆の組の数が食い違った枚の数"""
    m = reversed_pairs(*slices(z[:runs], turn[:runs], 2.0))[0].sum(1); wrong = 0
    ways = both_ways(line_angles(z[:runs], 8))
    for i in range(runs):
        x, y = 2 * math.cos(turn[i, 0]), 2 * math.sin(turn[i, 0]); e = np.append(ways[i], ways[i, 0] + 2 * math.pi); s = []
        far = lambda t: -(x * np.cos(t) + y * np.sin(t)) + np.sqrt((x * np.cos(t) + y * np.sin(t)) ** 2 + R * R - 4)
        for p, q in zip(e, e[1:]):
            t = p + (np.arange(parts) + .5) / parts * (q - p)
            f = [math.atan2(y + far(u) * math.sin(u), x + far(u) * math.cos(u)) for u in (p, q)]
            s.append(((far(t) ** 2 / 2).sum() * (q - p) / parts, (f[1] - f[0]) % (2 * math.pi) * R))
        wrong += sum((s[u][0] - s[v][0]) * (s[u][1] - s[v][1]) < 0 for u in range(8) for v in range(u)) != m[i]
    return {"runs": runs, "different": wrong}


def draw(seed=None, part=1, runs=RUNS):
    """標準のぶれと、中心が離れる向き。主な値だけは、離れる向きを [記事番号, 2] から引く"""
    g = gen(part, seed); z = g.standard_normal((runs, 12))
    return z, (gen(2) if seed is None and part == 1 else g).random((runs, 1)) * 2 * math.pi


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    z, turn = draw(); bz, bt = draw(part=9, runs=BIG)
    out["main_20000"] = {f"ぶれ{b}度": {f"ずれ{o}cm": look(z, turn, o, b) for o in OFFS} for b in (0, 3, 5, 7)}
    out["big"] = {f"ぶれ{b}度": {f"ずれ{o}cm": share_mean(rate(bz, bt, o, b)) for o in OFFS} for b in (3, 5, 7)}
    rows = []
    for q in range(1, 6):
        s, t = draw(q); rows.append([100 * rate(s, t, o, b).mean() for b in (5, 3) for o in (1, 2)])
    out["remake"] = {"order": ["5度・1cm", "5度・2cm", "3度・1cm", "3度・2cm"], **low_high(rows)}
    d = {3: [], 5: []}
    for q in range(1, 11):
        s, t = draw(q)
        for b in d:
            d[b].append(100 * (rate(s, t, 2, b).mean() - rate(s, t, 1, b).mean()))
    out["ten_seeds_2cm_minus_1cm"] = {f"ぶれ{b}度": {"smallest": min(v), "largest": max(v), "plus": sum(x > 0 for x in v)} for b, v in d.items()}
    grid = np.arange(.25, 4.01, .25); peak = {}; table = []; other = draw(1)
    for b in (2, 3, 4, 5, 6, 7):
        v = np.array([100 * rate(z, turn, o, b).mean() for o in grid]); w = np.array([100 * rate(*other, o, b).mean() for o in grid])
        peak[f"ぶれ{b}度"] = {"offset_cm": grid[v.argmax()], "pct": v.max(), "offset_cm_other_seed": grid[w.argmax()], "pct_other_seed": w.max()}
        table.append(v)
    out["peak"] = peak
    out["other_cuts"] = {"中心から1本ずつ切る8切れ": {f"ずれ{o}cm": share_mean(rate(z, turn, o, spokes=True)) for o in (1, 2)},
                         **{f"{n}切れ": {f"ずれ{o}cm": share_mean(rate(z, turn, o, n=n)) for o in (1, 2)} for n in (6, 12)}}
    out["by_hand"] = by_hand(z, turn)
    a, rim = slices(z, turn, 2.0); bad, _ = reversed_pairs(a, rim)
    # 図の1枚：逆の組が3組（28組の約1割）で、いちばん耳の長い切れがいちばん大きくない最初の枚
    k = int(np.flatnonzero((bad.sum(1) == 3) & (a.argmax(1) != rim.argmax(1)))[0])
    p, q = int(rim[k].argmax()), int(a[k].argmax()); order = np.argsort(np.argsort(-rim[k]))
    i, j = np.triu_indices(8, 1); sw = [(int(i[u]), int(j[u])) for u in np.flatnonzero(bad[k])]
    out["drawn_run"] = {"run": k + 1, "rim_cm": rim[k], "area_cm2": a[k], "longest": p + 1, "largest": q + 1, "reversed_pairs": [[u + 1, v + 1] for u, v in sw]}
    dump(out)

    wcsv(RES / "reversed_by_offset.csv", ["ぶれ_度", "ずれ_cm", "逆の組_20,000枚_%", "逆の組の±_%", "逆の組が1組以上の枚_%", "いちばん長い耳がいちばん大きい切れでない枚_%", "逆の組の広さの差_%", "耳1cmあたりの広さの最大÷最小", "逆の組_別の種の10万枚_%"],
         [[b, o, x["reversed"]["pct"], x["reversed"]["half_width"], x["at_least_one"]["pct"], x["longest_is_not_largest"]["pct"] if o else "", x["gap_of_reversed_pct"], x["area_per_rim_ratio"], out["big"][f"ぶれ{b}度"][f"ずれ{o}cm"]["pct"] if b else ""]
          for b in (0, 3, 5, 7) for o in OFFS for x in [out["main_20000"][f"ぶれ{b}度"][f"ずれ{o}cm"]]])
    wcsv(RES / "reversed_grid.csv", ["ずれ_cm"] + [f"逆の組_ぶれ{b}度_%" for b in (2, 3, 4, 5, 6, 7)], [[o] + [v[u] for v in table] for u, o in enumerate(grid)])
    wcsv(DATA / "drawn_dough.csv", ["切れ", "耳_cm", "広さ_平方cm"], [[u + 1, rim[k, u], a[k, u]] for u in range(8)])
    wcsv(DATA / "reversed_per_dough.csv", ["枚", "逆の組の数_ずれ1cm", "逆の組の数_ずれ2cm"], [[u + 1, int(v), int(w)] for u, (v, w) in enumerate(zip(reversed_pairs(*slices(z, turn, 1.0))[0].sum(1)[:5000], bad.sum(1)[:5000]))])

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.7), gridspec_kw={"width_ratios": [1, 1.05]})
    cx, cy = 2 * math.cos(turn[k, 0]), 2 * math.sin(turn[k, 0])
    draw_dough(axs[0], both_ways(line_angles(z[k:k + 1], 8))[0], cx, cy, [BROWN if u in (p, q) else None for u in range(8)], [str(u + 1) for u in range(8)], .45)
    axs[0].plot(0, 0, "+", color=INK, ms=9, mew=1.6); axs[0].plot(cx, cy, "o", color=PURPLE, ms=7)
    axs[0].set_title(f"耳が最長の{p + 1}番より、{q + 1}番の方が大きい", fontsize=12)
    ax = axs[1]
    for u, v in sw:
        ax.plot(rim[k, [u, v]], a[k, [u, v]], color=BROWN, lw=1.6, zorder=1)
    ax.plot(rim[k], a[k], "o", color=BLUE, ms=8, zorder=2)
    for u in range(8):
        ax.annotate(str(u + 1), (rim[k, u], a[k, u]), textcoords="offset points", xytext=(-10, 5), fontsize=10)
    ax.set_xlabel("耳の長さ（cm）"); ax.set_ylabel("広さ（平方cm）"); ax.set_title(f"茶色の線でつないだ{len(sw)}組が逆の組", fontsize=12); ax.margins(.12)
    save(fig, "a4080_one_dough.png", SRC + f"。ずれ2cm・ぶれ5度の{k + 1:,}枚目（28組のうち逆の組が3組で、耳が最長の切れが最大でない最初の枚）。\n＋は生地の中心、紫の丸は切った中心。右の図の軸は0から始めていない", y=-.02)

    fig, ax = plt.subplots(figsize=(8, 4.7)); g = out["big"]
    for b, c, s in ((3, LIGHT, "s-"), (5, BLUE, "o-"), (7, GRAY, "^-")):
        ax.plot(OFFS, [g[f"ぶれ{b}度"][f"ずれ{o}cm"]["pct"] for o in OFFS], s, color=c, lw=2.2, label=f"ぶれ{b}度")
    for b, o, dx, dy in ((5, 1, .12, -.75), (5, 2, .03, .35), (3, 1, 0, .35), (3, 2, 0, -.85)):
        v = g[f"ぶれ{b}度"][f"ずれ{o}cm"]["pct"]; ax.text(o + dx, v + dy, f"{round_half_up(v, 1)}%", ha="center", fontsize=10)
    ax.set_ylim(0, 12); ax.set_xlim(-.1, 3.15); ax.set_xlabel("切る中心のずれ（cm）"); ax.set_ylabel("逆の組（28組のうち、%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("ぶれ3度では、2cmより1cmのずれの方が逆の組が多い")
    save(fig, "a4080_reversed_by_offset.png", SRC + "。別の種の10万枚")

    fig, ax = plt.subplots(figsize=(8, 4.7)); bs = (2, 3, 4, 5, 6, 7); y = [peak[f"ぶれ{b}度"]["offset_cm"] for b in bs]
    ax.plot(bs, [peak[f"ぶれ{b}度"]["offset_cm_other_seed"] for b in bs], "x", color=GRAY, ms=9, mew=2, label="別の種の20,000枚")
    ax.plot(bs, y, "o", color=PURPLE, ms=9, label="主な種の20,000枚", zorder=1)
    for b, v in zip(bs, y):
        ax.text(b + .1, v - .22, f"{v:g}cm・{round_half_up(peak[f'ぶれ{b}度']['pct'], 1)}%", fontsize=9.5)
    ax.set_xlim(1.6, 8.2); ax.set_ylim(0, 3.6); ax.set_xticks(bs); ax.set_xlabel("1本のぶれ（度）"); ax.set_ylabel("逆の組がいちばん多いずれ（cm）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("逆の組が最多になるずれは、ぶれが大きいほど遠くなる")
    save(fig, "a4080_peak_offset.png", SRC + "。ずれは0.25cmおきに4cmまで調べた")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
