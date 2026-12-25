"""3602 でたらめな1か所にそのまま敷ける割合は、敷いた枚数が増えると何%に下がるか（敷物の場所取り）

共通の場（場の種3597）の芝生で、決まった枚数を敷いた時点の、敷ける位置の割合を全部の位置で数える。この場面の乱数は引かない。
"""
import csv, json, time
from matplotlib.patches import Patch, Rectangle
from common import *

REMAKE = [359701, 359702, 359703, 359704, 359705]    # 場を作り直す5通りの種
SRC = "出典：作成者が置いた架空の芝生（乱数の種 3597）"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def num(v, nd=1):
    return f"{round_half_up(v, nd):,.{nd}f}"


def pct(b):
    return [100 * v for v in b]


def span(bands):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    v = [b[0] for b in bands]
    return [min(v), max(v)]


def bars(ax, x, v, width=.6, nd=1, unit="", up=None, size=10, **kw):
    """幅の線と数字を付けた棒。v は（平均・幅の下・幅の上）の列"""
    ax.bar(x, [i[0] for i in v], width, **kw)
    ax.errorbar(x, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in zip(x, v):
        ax.text(i, t[2] + up, num(t[0], nd) + unit, ha="center", va="bottom", fontsize=size)


def draw_lawn(ax, mats, sizes, colors, width=WIDTH, depth=DEPTH, late=None):
    """芝生を上から見た図（1マス10cmをmに直す）。late 番目より後の敷物は白抜きにする"""
    ax.add_patch(Rectangle((0, 0), width / 10, depth / 10, facecolor="none", edgecolor=INK, lw=1.4, zorder=3))
    for i, (x, y, k) in enumerate(mats):
        a, b = sizes[k]; white = late is not None and i >= late
        ax.add_patch(Rectangle((x / 10, y / 10), a / 10, b / 10, facecolor="white" if white else colors[k], edgecolor=INK, lw=.5, zorder=2))
    ax.set_xlim(-.3, width / 10 + .3); ax.set_ylim(-.3, depth / 10 + .3); ax.set_aspect("equal"); ax.set_yticks(range(0, depth // 10 + 1, 5)); ax.set_xticks(range(0, width // 10 + 1, 5)); ax.set_xlabel("横（m）"); ax.set_ylabel("奥行き（m）")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)


AT = [10, 20, 30, 40, 50, 60, 70, 75]
YELLOW = "#f1dc93"                     # 新しい敷物の真ん中を置ける所


def open_share(u, at=AT, touch=False, **kw):
    """at 枚敷いた時点の、敷ける位置の割合（%）［回×時点］。もう満員なら0。touch=True は、全員がふちかほかの敷物に付けて敷く"""
    out = np.zeros((len(u), len(at)))
    for i, r in enumerate(u):
        lawn = Lawn(**kw)
        for v in r:
            s = lawn.free(); n = len(lawn.mats)
            if n in at:
                out[i, at.index(n)] = 100 * len(s) / lawn.cover[0].size
            if n >= at[-1] or not lawn.pick(lawn.touching() if touch else s, v):
                break
    return out


def by_hand(u, n):
    """別の作り：n 枚の敷物と、50,861か所を1か所ずつ照らして、重ならない位置を数える"""
    lawn = Lawn()
    for v in u[:n]:
        lawn.pick(lawn.free(), v)
    y, x = np.mgrid[0:DEPTH - MAT + 1, 0:WIDTH - MAT + 1]; ok = np.ones(x.shape, bool)
    for a, b, _ in lawn.mats:
        ok &= (x + MAT <= a) | (a + MAT <= x) | (y + MAT <= b) | (b + MAT <= y)
    return int(ok.sum()), len(lawn.free())


def main():
    t0 = time.time(); out = {"field_check": check()}; u = draw_field(); o = open_share(u); spots = (WIDTH - MAT + 1) * (DEPTH - MAT + 1)
    out["by_mats"] = [dict(mats=a, open_pct=mean_band(o[:, i]), p10=float(q_inv(o[:, i], .1)), p90=float(q_inv(o[:, i], .9)), min=float(o[:, i].min()), max=float(o[:, i].max()), empty_area_pct=100 * (1 - a / TILES), product_pct=100 * (1 - 39 * 39 / spots) ** a, full_runs=int((o[:, i] == 0).sum())) for i, a in enumerate(AT)]
    m = {r["mats"]: r for r in out["by_mats"]}; out["main"] = {str(a): m[a]["open_pct"] for a in (20, 40, 60)}
    i = [AT.index(a) for a in (20, 40, 60)]; out["ratio_to_previous"] = {"40_to_20": pct(ratio_band(o[:, i[1]], o[:, i[0]])), "60_to_40": pct(ratio_band(o[:, i[2]], o[:, i[1]]))}
    out["spots"] = spots; out["by_hand_run1"] = {str(n): by_hand(u[0], n) for n in (20, 40, 60)}; assert all(a == b for a, b in out["by_hand_run1"].values())
    at = [20, 40, 60]; t = open_share(u[:300], at, True)
    out["touching_300"] = {str(a): {"touching": mean_band(t[:, j]), "random": mean_band(o[:300, i[j]]), "times": ratio_band(t[:, j], o[:300, i[j]])} for j, a in enumerate(at)}
    out["remake"] = {}
    for e in REMAKE:
        r = open_share(draw_field(e), at); out["remake"][str(e)] = {str(a): mean_band(r[:, j]) for j, a in enumerate(at)}
    out["remake_span"] = {str(a): span([r[str(a)] for r in out["remake"].values()]) for a in at}
    out["checks"] = {}
    for name, n, kw in (("no_edge", 300, dict(wrap=True)), ("grid_5cm", 200, dict(sizes=((40, 40),), width=600, depth=400)), ("lawn_40x15", RUNS, dict(width=400, depth=150)), ("lawn_20x30", RUNS, dict(width=200, depth=300))):
        r = open_share(u[:n], at, **kw); out["checks"][name] = {"runs": n} | {str(a): mean_band(r[:, j]) for j, a in enumerate(at)}
    dump(RES / "a3602_main.json", out)
    write_csv(RES / "by_mats.csv", [dict(mats=r["mats"], open_pct=r["open_pct"][0], low=r["open_pct"][1], high=r["open_pct"][2], p10=r["p10"], p90=r["p90"], empty_area_pct=r["empty_area_pct"], product_pct=r["product_pct"], full_runs=r["full_runs"]) for r in out["by_mats"]])
    names = {"no_edge": "端のない芝生（300回）", "grid_5cm": "5cm刻み（200回）", "lawn_40x15": "40m×15m", "lawn_20x30": "20m×30m"}
    row = lambda n, d: dict(name=n) | {f"open_{a}": d[str(a)][0] for a in at}
    write_csv(RES / "checks.csv", [row("主な置き方", out["main"]), row("全員が付けて敷く（300回）", {k: v["touching"] for k, v in out["touching_300"].items()})] + [row(names[k], v) for k, v in out["checks"].items()] + [row(f"作り直し（種 {e}）", r) for e, r in out["remake"].items()])
    write_csv(DATA / "open_share_per_run.csv", [dict(run=k + 1) | {f"open_{a}": float(o[k, j]) for j, a in enumerate(AT)} for k in range(RUNS)])

    # 図1：1回目の芝生。新しい敷物の真ん中を置ける所
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    from matplotlib.colors import ListedColormap
    for ax, n in zip(axes, at):
        lawn = Lawn()
        for v in u[0, :n]:
            lawn.pick(lawn.free(), v)
        ok = np.where(lawn.cover[0] == 0, 1., np.nan); draw_lawn(ax, lawn.mats, lawn.sizes, (BLUE,))
        ax.imshow(ok, origin="lower", extent=(.95, 29.05, .95, 19.05), cmap=ListedColormap([YELLOW]), interpolation="nearest", zorder=1, aspect="equal"); ax.set_xlim(-.3, 30.3); ax.set_ylim(-.3, 20.3)
        ax.set_title(f"{n}枚：空いた広さ{num(100 * (1 - n / TILES))}%、置ける割合{num(100 * np.nansum(ok) / spots)}%", fontsize=11)
    fig.legend(handles=[Patch(facecolor=BLUE, edgecolor=INK, label="敷いてある敷物（2m角）"), Patch(facecolor=YELLOW, edgecolor=INK, lw=.5, label="新しい敷物の真ん中を置ける所")], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .93), fontsize=10)
    save(fig, "a3602_lawn.png", SRC + "。1,000回のうち1回目の芝生")

    # 図2：枚数と置ける割合
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); n = [0] + AT; g = lambda k: [r[k] for r in out["by_mats"]]
    ax.plot(n, [100] + g("empty_area_pct"), "--", color=INK, lw=1.3, label="空いている広さの割合（割り算）"); ax.plot(n, [100] + g("product_pct"), ":", color=INK, lw=1.6, label="よけずに散らばると見た見込み（かけ算）")
    ax.fill_between(n, [100] + g("p10"), [100] + g("p90"), color=LIGHT, alpha=.7, lw=0, label="回ごとの10%点〜90%点"); ax.plot(n, [100] + [r["open_pct"][0] for r in out["by_mats"]], "o-", color=BLUE, lw=2, label="置ける割合（数えた平均）")
    for a, dx, dy in ((20, -1.5, -8), (40, -2, -9), (60, 0, 4)):
        ax.text(a + dx, m[a]["open_pct"][0] + dy, num(m[a]["open_pct"][0]) + "%", ha="center", color=BLUE, fontsize=10.5)
    ax.set_xlim(0, 77); ax.set_ylim(0, 103); ax.set_xlabel("敷いた枚数"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("空いている広さより、置ける割合はずっと早く下がる", fontsize=12.5)
    save(fig, "a3602_share.png", SRC + "。1,000回の平均")

    # 図3：付けて敷いた芝生
    fig, ax = plt.subplots(figsize=(7.8, 4.5)); x = np.arange(3); q = out["touching_300"].values()
    bars(ax, x - .2, [r["random"] for r in q], .38, unit="%", up=1, color=BLUE, label="でたらめに敷く"); bars(ax, x + .2, [r["touching"] for r in q], .38, unit="%", up=1, color=ORANGE, label="全員がふちかほかの敷物に付けて敷く")
    ax.set_xticks(x); ax.set_xticklabels([f"{a}枚" for a in at]); ax.set_xlabel("敷いた枚数"); ax.set_ylabel("置ける割合（%）"); ax.set_ylim(0, 92); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("同じ枚数でも、敷き方で置ける割合は変わる", fontsize=12.5)
    save(fig, "a3602_touching.png", SRC + "。どちらも同じ乱数の300回の平均。細い線は幅")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
