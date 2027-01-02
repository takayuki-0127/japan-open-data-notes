"""記事4086：4本の線が中心から少しずつ外れたとき、真ん中にできる小片の数と広さ、外側の切れの開きを数える"""
import csv, json
from common import *

NO = 4086
SOURCE = "出典：作成者が置いた架空のデータ（記事4086）"


def gen(part=1):
    return np.random.default_rng([NO, part])


def remake(j):
    """作り直しの種（j は1から）"""
    return np.random.default_rng([NO * 100 + j, 1])


def tidy(v, nd=4):
    """表・json に書く前に、小数4桁へ四捨五入する"""
    if isinstance(v, dict): return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, nd)
    return v


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([tidy(list(r)) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def checked_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def share(hits):
    """当てはまった割合（%）と±"""
    return [float(np.mean(hits)) * 100, half_width(hits) * 100]


def low_high(rows):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    a = np.array(rows, float)
    return [[float(x), float(y)] for x, y in zip(a.min(0), a.max(0))]


SLICE = DOUGH / 8


def cut(g, miss=0.5, blur=3.0, k=4, runs=RUNS):
    """端から端までの直線 k 本の向きと外れ"""
    z = g.standard_normal((runs, k)); o = g.standard_normal((runs, k)) * miss
    return np.arange(k) * math.pi / k + blur * DEG * z, o


def measure(a, o):
    """小片の数・小片の合計（平方cm）・外側の切れの最大÷最小・小片をいちばん小さい切れに足した後の最大÷最小"""
    area, rim, _ = cut_by_lines(a, o)
    inner = (area > 0) & (rim == 0); outer = np.where(rim > 0, area, np.nan)
    total = np.where(inner, area, 0).sum(1); top, low = np.nanmax(outer, 1), np.nanmin(outer, 1)
    s = np.sort(outer, 1); s[:, 0] += total   # 切れのない所は nan で後ろに並ぶ
    return dict(count=inner.sum(1), total=total, ratio=top / low, added=np.nanmax(s, 1) / np.nanmin(s, 1), outer=(rim > 0).sum(1))


def crossings_inside(a, o):
    """生地の中で交わった線の組の数"""
    n = np.zeros(len(a), int); k = a.shape[1]
    for i in range(k):
        for j in range(i):
            w = a[:, i] - a[:, j]; n += (o[:, i] ** 2 + o[:, j] ** 2 - 2 * o[:, i] * o[:, j] * np.cos(w)) < R * R * np.sin(w) ** 2
    return n


def by_hand(a, o, points=2880):
    """別の作り：ふちを細かい折れ線にした生地を、1本ずつ2つに切り分けていく。(切れの数, 小片の数, 小片の合計)"""
    dough = [[(R * math.cos(2 * math.pi * i / points), R * math.sin(2 * math.pi * i / points), True) for i in range(points)]]
    for t, h in zip(a, o):
        side = lambda p: -math.sin(t) * p[0] + math.cos(t) * p[1] - h
        after = []
        for poly in dough:
            one, two = [], []
            for p, q in zip(poly, poly[1:] + poly[:1]):
                u, v = side(p), side(q); (one if u >= 0 else two).append(p)
                if (u >= 0) != (v >= 0):
                    x = (p[0] + (q[0] - p[0]) * u / (u - v), p[1] + (q[1] - p[1]) * u / (u - v), False); one.append(x); two.append(x)
            after += [w for w in (one, two) if len(w) > 2]
        dough = after
    size = lambda w: abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(w, w[1:] + w[:1]))) / 2
    bits = [size(w) for w in dough if not any(p[2] for p in w)]
    return len(dough), len(bits), sum(bits)


def summary(m, slice_=SLICE):
    p = m["total"] / slice_ * 100
    return {"count_mean": m["count"].mean(), "not_full_count_%": share(m["count"] != m["count"].max()), "percent_middle": middle(p), "percent_mean": [p.mean(), half_width(p)], "percent_p10_p90": np.percentile(p, [10, 90]),
            "cm2_middle": middle(m["total"]), "cm2_mean": m["total"].mean(), "over_2percent_%": share(p > 2), "outer_ratio_middle": middle(m["ratio"]), "outer_ratio_after_adding_middle": middle(m["added"])}


def main():
    res = {"field_check": checked_field(), "slice_cm2": SLICE}
    rows, tab = [], {}
    for e in (0, .1, .2, .3, .5, .7, 1.0, 1.5):
        a, o = cut(gen(), e); s = summary(measure(a, o)); s["all_crossings_inside_%"] = float((crossings_inside(a, o) == 6).mean() * 100) if e else None
        tab[str(e)] = s; rows.append([e, s["count_mean"], s["percent_middle"][0], s["percent_mean"][0], *s["percent_p10_p90"], s["cm2_middle"][0], s["cm2_mean"], s["over_2percent_%"][0], s["outer_ratio_middle"][0]])
    res["by_miss"] = tab
    write_csv(RES / "by_miss.csv", ["外れの標準偏差_cm", "小片の数の平均", "合計_1切れの%_真ん中の値", "合計_1切れの%_平均", "合計_1切れの%_10%点", "合計_1切れの%_90%点", "合計_平方cm_真ん中の値", "合計_平方cm_平均", "1切れの2%を超えた枚_%", "外側の8切れの最大÷最小_真ん中の値"], rows)
    a, o = cut(gen()); m = measure(a, o); p = m["total"] / SLICE * 100
    res["bits_each_cm2_middle"] = None
    area, rim, _ = cut_by_lines(a, o); b = np.sort(np.where(rim == 0, area, 0), 1)[:, ::-1][:, :3]; res["bits_each_cm2_middle"] = np.median(b, 0)
    # 1点から8切れの向きだけがぶれたときの値と、外れを足したときの値
    res["main_smaller_after_adding_%"] = share(m["added"] < m["ratio"])

    def values(g, runs=RUNS):
        m = measure(*cut(g, runs=runs)); q = m["total"] / SLICE * 100
        return [m["count"].mean(), np.median(q), q.mean(), np.median(m["ratio"]), np.median(m["added"])]
    names = ["count_mean", "percent_middle", "percent_mean", "outer_ratio_middle", "outer_ratio_after_adding_middle"]
    res["remakes"] = dict(zip(names, low_high([values(remake(j)) for j in range(1, 6)])))
    big = [cut(gen(9), runs=200000)][0]; parts = [measure(big[0][i:i + 20000], big[1][i:i + 20000]) for i in range(0, 200000, 20000)]
    bm = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}; bp = bm["total"] / SLICE * 100
    res["runs_200000"] = dict(count_mean=bm["count"].mean(), percent_middle=middle(bp), percent_mean=[bp.mean(), half_width(bp)], outer_ratio_middle=middle(bm["ratio"]), outer_ratio_after_adding_middle=middle(bm["added"]))

    var = []
    for name, kw in (("もとの場（4本、ぶれ3度）", {}), ("ぶれ0度", dict(blur=0)), ("ぶれ5度", dict(blur=5)), ("3本（6切れ）", dict(k=3)), ("5本（10切れ）", dict(k=5)), ("6本（12切れ）", dict(k=6))):
        k = kw.get("k", 4); s = summary(measure(*cut(gen(), **kw)), DOUGH / (2 * k)); z = summary(measure(*cut(gen(), miss=0, **kw)), DOUGH / (2 * k)); var.append([name, (k - 1) * (k - 2) // 2, s["count_mean"], s["percent_middle"][0], s["percent_mean"][0], z["outer_ratio_middle"][0], s["outer_ratio_middle"][0]])
    write_csv(RES / "variants.csv", ["置き方", "小片の数（式）", "小片の数の平均", "合計_1切れの%_真ん中の値", "合計_1切れの%_平均", "外れ0の最大÷最小", "外れ0.5cmの最大÷最小"], var); res["variants"] = {v[0]: v[1:] for v in var}

    gap = [0.0, 0]
    for i in range(200):
        n, c, t = by_hand(a[i], o[i]); gap[0] = max(gap[0], abs(t - m["total"][i])); gap[1] += (n, c) != (int(m["count"][i] + m["outer"][i]), int(m["count"][i]))
    res["cut_one_by_one_check"] = {"doughs": 200, "largest_gap_cm2": gap[0], "different_counts": gap[1]}
    (RES / "a4086_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 図1：1枚と真ん中の拡大
    mp, mr = np.median(bp), np.median(bm["ratio"]); i = int(np.argmin(np.abs(p / mp - 1) + np.abs(m["ratio"] / mr - 1)))
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.2)); g = np.linspace(0, 2 * math.pi, 400); X, Y = np.meshgrid(np.linspace(-2, 2, 1200), np.linspace(-2, 2, 1200))
    code = sum(((-math.sin(t) * X + math.cos(t) * Y) > h).astype(int) << j for j, (t, h) in enumerate(zip(a[i], o[i])))
    bit = np.isin(code, np.flatnonzero((area[i] > 0) & (rim[i] == 0)))
    from matplotlib.colors import ListedColormap
    for ax, lim in zip(axs, (12.4, 1.6)):
        ax.fill(R * np.cos(g), R * np.sin(g), color=BLUE, alpha=.16, lw=0); ax.plot(R * np.cos(g), R * np.sin(g), color=INK, lw=1.2)
        ax.imshow(np.where(bit, 1.0, np.nan), extent=(-2, 2, -2, 2), origin="lower", cmap=ListedColormap([BROWN]), interpolation="nearest", zorder=2)
        for t, h in zip(a[i], o[i]):
            c = math.sqrt(R * R - h * h); q = np.array([-c, c]); ax.plot(-h * math.sin(t) + q * math.cos(t), h * math.cos(t) + q * math.sin(t), color=INK, lw=1.2, zorder=3)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(lim < 5)
    axs[1].plot(0, 0, "+", color=ORANGE, ms=14, mew=2, zorder=4); axs[1].annotate("生地の中心", (0, 0), xytext=(-1.05, -1.35), color=INK, fontsize=10, ha="center", zorder=5, bbox=dict(fc="white", ec="none", pad=2), arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.2))
    axs[1].plot([.5, 1.5], [-1.45, -1.45], color=INK, lw=2.5); axs[1].text(1.0, -1.38, "1cm", ha="center", va="bottom", fontsize=10)
    axs[0].set_title(f"生地の全体（外側の8切れの最大÷最小 {round_half_up(m['ratio'][i], 2):.2f}倍）", fontsize=11); axs[1].set_title(f"真ん中の拡大：茶色が小片3枚\n（合計は1切れの{round_half_up(p[i], 1):.1f}%）", fontsize=11)
    fig.suptitle("線が中心から0.5cmほど外れると、小さな片が3枚できる", fontsize=13, y=.99)
    save(fig, "a4086_one_dough.png", SOURCE + "。小片の合計と最大÷最小が、どちらも真ん中の値に近い1枚を選んだ", y=0.07)
    write_csv(DATA / "one_dough_lines.csv", ["線", "向き_度", "中心からの外れ_cm"], [[j + 1, a[i, j] / DEG, o[i, j]] for j in range(4)])

    # 図2：外れを変える
    c = np.array([r for r in rows], float); fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.8))
    axs[0].plot(c[:, 0], c[:, 2], "o-", color=BROWN, label="真ん中の値"); axs[0].plot(c[:, 0], c[:, 3], "s--", color=BROWN, label="平均", mfc="white"); axs[0].set_ylabel("小片の合計（1切れに対する%）"); axs[0].legend(frameon=False); axs[0].set_title("小片の合計", fontsize=12); axs[0].set_ylim(0)
    axs[1].plot(c[:, 0], c[:, 9], "o-", color=PURPLE); axs[1].set_ylim(0, 3.7); axs[1].set_ylabel("外側の8切れの最大÷最小（倍、真ん中の値）"); axs[1].set_title("外側の8切れの開き", fontsize=12)
    for x, y in ((0, c[0, 9]), (.5, c[4, 9])): axs[1].annotate(f"{round_half_up(y, 2):.2f}倍", (x, y), textcoords="offset points", xytext=(6, -16), fontsize=10)
    for ax in axs: ax.set_xlabel("1本ごとの外れの標準偏差（cm）")
    fig.suptitle("外れ0.5cmなら小片は小さいが、外側の切れはもう開いている（ぶれ3度）", fontsize=13, y=1.02); fig.tight_layout()
    save(fig, "a4086_by_miss.png", SOURCE + "。外れごとに20,000枚")

    # 図3：散らばり
    edge = np.arange(0, 12.01, .5); h = np.histogram(np.minimum(bp, 11.99), edge)[0] / len(bp) * 100
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); ax.bar(edge[:-1], h, .5, align="edge", color=BROWN, edgecolor="white", lw=.6)
    for v, n, ls, y in ((mp, "真ん中の値", "-", .93), (bp.mean(), "平均", "--", .8)): ax.axvline(v, color=INK, ls=ls, lw=1.4); ax.annotate(f"{n} {round_half_up(v, 1):.1f}%", (v, h.max() * y), xytext=(3, h.max() * y), va="center", fontsize=11, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlabel("小片の合計（1切れに対する%。右の端の棒は11.5%以上の全部）"); ax.set_ylabel("枚の割合（%）"); ax.set_title("小片の合計は上に長い（外れ0.5cm・ぶれ3度）")
    save(fig, "a4086_spread_of_bits.png", SOURCE + "。20万枚")
    write_csv(DATA / "spread_of_bits.csv", ["1切れの%_ここから", "枚の割合_%"], [[x, y] for x, y in zip(edge[:-1], h)])


if __name__ == "__main__":
    main()
