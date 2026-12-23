"""3185：1点を1割の濃さで重ね塗りしたとき、1つの山の20,000個のうち、もう濃さの違いが出ない所（22点以上重なった画素）にある点の割合"""
import csv, json
from common import *

N, LINE, TOP = 20000, 22, 400            # 主な点の数・濃さ9割を超える重なり・数えておく重なりの上限
SRC = "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚。"


def need(goal, ink=INK_SHARE):
    """濃さが goal 以上になる、いちばん少ない重なりの数"""
    return int(np.ceil(np.log(1 - goal) / np.log(1 - ink)))


def shares(z, n=N, r=RADIUS, spread=HILL):
    """1枚ごとに、重なりの数ごとの点の数を数える［図×重なり］。1枚分の結果はためない"""
    out = np.zeros((len(z), TOP + 1), np.int32)
    for i, q in enumerate(z):
        out[i] = np.bincount(depth_at(one_hill(q, n, spread), r), minlength=TOP + 1)
    return out


def over(h, k):
    """重なりが k 点以上の所にある点の%（図ごと）"""
    return 100 * h[:, k:].sum(1) / h.sum(1)


def tail(u, k):
    """平均 u 個ででたらめに起きる回数が k 以上になる割合"""
    if k <= 0: return np.ones_like(u)
    t = np.exp(-u); s = t.copy()
    for j in range(1, k):
        t = t * u / j; s += t
    return 1 - s


def formula(n=N, r=RADIUS, spread=HILL, k=LINE):
    """近い式：k 点以上重なった画素にある点の%と、その画素の数。山が点よりずっと広いとき"""
    top = n * r * r / (2 * spread ** 2); s = (np.arange(100000) + 0.5) / 100000
    return float(100 * tail(top * s, k - 1).mean()), float(2 * np.pi * spread ** 2 * (tail(top * s, k) / s).mean())


def put(t, key="pct"):
    return {key: t[0], key + "_lo": t[1], key + "_hi": t[2]}


def tidy(x):
    if isinstance(x, dict): return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [tidy(v) for v in x]
    if isinstance(x, (float, np.floating)): return round_half_up(x, 4)
    return int(x) if isinstance(x, np.integer) else x


def table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(tidy(rows))


def main():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    z = make_hill(); h = shares(z)
    # 主な値と、その所の面積
    area = np.array([(int((c >= LINE).sum()), int((c > 0).sum())) for c in
                     (np.bincount(cover(one_hill(q, N))[1], minlength=SIZE * SIZE) for q in z)], float)
    f_pct, f_area = formula()
    main_ = {**put(mean_band(over(h, LINE))), "formula_pct": f_pct, "one_figure_min": over(h, LINE).min(), "one_figure_max": over(h, LINE).max(),
             **put(mean_band(over(h, LINE + 1)), "without_self_pct"), **put(mean_band(area[:, 0]), "area_px"), "formula_area_px": f_area,
             **put(mean_band(100 * area[:, 0] / area[:, 1]), "area_share_pct"), "formula_area_share_pct": 100 * f_area / hill_area(N),
             **put(mean_band((h * np.arange(TOP + 1)).sum(1) / h.sum(1)), "mean_depth"), "peak_depth_formula": N * RADIUS ** 2 / (2 * HILL ** 2)}
    dark = [{"layers": k, "darkness_pct": 100 * (1 - (1 - INK_SHARE) ** k)} for k in (1, 5, 10, 16, 21, 22, 29)]
    # 点の数
    count = []
    for n in (5000, 10000, 15000, 20000):
        g = h if n == N else shares(z, n); count.append({"points": n, **put(mean_band(over(g, LINE))), "formula_pct": formula(n)[0]})
    # 1回の濃さ・線の引き方
    ink = [{"ink_share": k, "layers_for_90pct": need(.9, k), **put(mean_band(over(h, need(.9, k)))), "formula_pct": formula(k=need(.9, k))[0]} for k in (0.02, 0.05, 0.1, 0.2)]
    line = [{"darkness_line_pct": g, "layers": need(g / 100), **put(mean_band(over(h, need(g / 100)))), "formula_pct": formula(k=need(g / 100))[0]} for g in (80, 90, 95)]
    # 半径（初めの100枚）・広がり
    setting = []
    for r in (1, 2, 3, 5):
        g = h[:100] if r == 3 else shares(z[:100], N, r); setting.append({"what": "radius", "value": r, "figures": 100, **put(mean_band(over(g, LINE))), "formula_pct": formula(r=r)[0]})
    for s in (40, 60, 90):
        g = h if s == HILL else shares(z, N, RADIUS, s); setting.append({"what": "spread", "value": s, "figures": FIGS, **put(mean_band(over(g, LINE))), "formula_pct": formula(spread=s)[0]})
    curve = [{"layers": k, "points_pct_at_or_over": float(over(h, k).mean()), "formula_pct": formula(k=k)[0]} for k in range(1, 46)]
    pic = [np.bincount(cover(one_hill(z[0], n))[1], minlength=SIZE * SIZE).reshape(SIZE, SIZE) for n in (5000, 10000, 20000)]
    z0 = [int((c >= LINE).sum()) for c in pic]
    per = over(h, LINE); del z
    remake = []
    for i in range(1, 6):
        s = FIELD_SEED * 100 + i; remake.append({"seed": s, **put(mean_band(over(shares(make_hill(s)), LINE)))})

    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "main": main_, "darkness": dark, "by_count": count,
           "by_ink": ink, "by_line": line, "by_setting": setting, "remake": remake, "sample_area_px": dict(zip(("5000", "10000", "20000"), z0))}
    (RES / "a3185_main.json").write_text(json.dumps(tidy(out), ensure_ascii=False, indent=1), encoding="utf-8")
    for name, rows in (("by_count", count), ("by_ink", ink), ("by_line", line), ("by_setting", setting), ("remake", remake)): table(RES / (name + ".csv"), rows)
    table(DATA / "share_by_layers.csv", curve)
    table(DATA / "figures_share.csv", [{"figure": i + 1, "pct": per[i], "area_px": int(area[i, 0]), "painted_px": int(area[i, 1])} for i in range(FIGS)])

    # 図1：重ね塗りの見本
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(2, 3, figsize=(10, 6.7), gridspec_kw=dict(hspace=0.18, wspace=0.1))
    for j, (c, n) in enumerate(zip(pic, (5000, 10000, 20000))):
        im = ax[0, j].imshow(100 * (1 - (1 - INK_SHARE) ** c), cmap="Greys", vmin=0, vmax=100, interpolation="nearest")
        ax[1, j].imshow(np.where(c >= LINE, 2, c > 0), cmap=ListedColormap(["white", "#dcdbd6", BLUE]), vmin=0, vmax=2, interpolation="nearest")
        ax[0, j].set_title("%s個" % format(n, ",")); ax[1, j].set_title("22点以上重なった画素：%s" % format(z0[j], ","), fontsize=11)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); [s.set_visible(True) or s.set_color(GRAY) for s in a.spines.values()]
    fig.suptitle("1割の濃さで重ね塗りした図（上）と、濃さが9割を超えた所（下）", y=0.98)
    b = fig.colorbar(im, ax=ax[0, :], shrink=0.8, pad=0.02); b.set_label("濃さ（%）")
    k = fig.colorbar(im, ax=ax[1, :], shrink=0.8, pad=0.02); k.ax.set_visible(False)
    fig.legend(handles=[Patch(fc=BLUE, label="22点以上重なった画素（濃さ90.1523%以上）"), Patch(fc="#dcdbd6", label="1〜21点の画素")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.46, 0.02))
    save(fig, "a3185_sample.png", SRC.replace("200枚", "200枚のうちの1枚目"), 0.02)

    def bars(a, rows, names, mark=True):
        y = [t["pct"] for t in rows]; e = [[t["pct"] - t["pct_lo"] for t in rows], [t["pct_hi"] - t["pct"] for t in rows]]
        a.bar(range(len(rows)), y, 0.6, color=BLUE, label="数えた値（線は値の幅）"); a.errorbar(range(len(rows)), y, e, fmt="none", ecolor=INK, capsize=4, lw=1.2)
        a.scatter(range(len(rows)), [t["formula_pct"] for t in rows], marker="D", s=38, color=GRAY, ec=INK, lw=0.7, zorder=4, label="近い式の値")
        for i, v in enumerate(y): a.text(i, v + 2.4, "%s%%" % format(round_half_up(v, 2), "g"), ha="center", fontsize=10)
        a.set_xticks(range(len(rows)), names); a.set_ylim(0, 80); a.set_ylabel("22点以上重なった所にある点（%）")

    # 図2：点の数・広がり・半径
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 4.3), sharey=True)
    bars(ax[0], count, ["5,000個", "10,000個", "15,000個", "20,000個"]); ax[0].set_title("点の数（広がり60・半径3画素）", fontsize=11.5)
    bars(ax[1], setting[4:], ["40画素", "60画素", "90画素"]); ax[1].set_title("山の広がり（20,000個・半径3画素）", fontsize=11.5)
    bars(ax[2], setting[:4], ["1画素", "2画素", "3画素", "5画素"]); ax[2].set_title("点の半径（20,000個・広がり60、100枚）", fontsize=11.5)
    for a in ax[1:]: a.set_ylabel("")
    ax[0].legend(frameon=False, loc="upper left", fontsize=10); fig.tight_layout(); save(fig, "a3185_by_setting.png", SRC)

    # 図3：線の引き方
    fig, a = plt.subplots(figsize=(8.6, 4.6)); x = [t["layers"] for t in curve]
    a.plot(x, [t["formula_pct"] for t in curve], color=GRAY, lw=5, label="近い式の値"); a.plot(x, [t["points_pct_at_or_over"] for t in curve], color=BLUE, lw=2, label="数えた値（200枚の平均）")
    for t in line:
        a.axvline(t["layers"], color=INK, ls=":", lw=1); a.plot(t["layers"], t["pct"], "o", color=BLUE, ms=7)
        a.text(t["layers"] + 0.5, t["pct"] + 4, "濃さ%d%%以上（%d点）\n%s%%" % (t["darkness_line_pct"], t["layers"], format(round_half_up(t["pct"], 2), "g")), fontsize=10, bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    a.set(xlim=(1, 45), ylim=(0, 105), xlabel="重なりの数（自分も入れる）", ylabel="その数以上重なった所にある点（%）"); a.set_title("線を引く濃さで、「違いが出ない所」の点の割合は変わる（20,000個）")
    a.legend(frameon=False, loc="upper right"); save(fig, "a3185_by_line.png", SRC)


if __name__ == "__main__":
    main()
