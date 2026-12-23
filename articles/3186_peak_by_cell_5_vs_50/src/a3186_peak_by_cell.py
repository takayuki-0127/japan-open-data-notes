"""3186：マスごとに点を数えたとき、山のてっぺんの混み方が、マスの幅5画素と50画素で本当の何倍に見えるか"""
import csv, json
from common import *

N = 5000                                 # 主な点の数
SRC = "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚。"


def true_peak(n=N, spread=HILL):
    """本当のてっぺんの混み方（1画素あたりの点の数。式）"""
    return n / (2 * np.pi * spread ** 2)


def peak(z, cell, n=N, spread=HILL, start=0.0):
    """図ごとの、いちばん点の多いマスの混み方÷本当のてっぺん"""
    return np.array([cells(one_hill(q, n, spread), cell, start).max() for q in z]) / cell ** 2 / true_peak(n, spread)


def middle(z, cell, n=N):
    """図ごとの、図の真ん中に置いた1つのマスの混み方÷本当のてっぺん"""
    return np.array([(np.abs(one_hill(q, n) - SIZE / 2) < cell / 2).all(1).sum() for q in z]) / cell ** 2 / true_peak(n)


def cell_mean(cell, corner):
    """式：てっぺんがマスの角（corner=True）か真ん中にあるとき、そのマスの中の混み方の平均÷本当のてっぺん"""
    w = cell if corner else cell / 2; g = (np.arange(50000) + 0.5) / 50000 * w / HILL
    return float(np.exp(-g * g / 2).mean() ** 2)


def far(z, cell):
    """いちばん多いマスの真ん中と、本当のてっぺんとの距離（画素。同じ数なら上・左のマス）"""
    out = []
    for q in z:
        c = cells(one_hill(q, N), cell); y, x = np.unravel_index(c.argmax(), c.shape); out.append(np.hypot((x + 0.5) * cell - 250, (y + 0.5) * cell - 250))
    return np.array(out)


def put(t, key="times"):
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
    z = make_hill(); t = true_peak(); per = {c: peak(z, c) for c in (2, 5, 10, 20, 25, 50, 100)}
    by_cell = [{"cell_px": c, **put(mean_band(v)), "p10": q_inv(v, .1), "p90": q_inv(v, .9), "min": v.min(), "max": v.max(),
                "true_points_in_cell": t * c * c, "max_cell_points": float(v.mean() * t * c * c)} for c, v in per.items()]
    start = [{"cell_px": c, "start_px": c / 2 * k, **put(mean_band(peak(z, c, start=c / 2) if k else per[c]))} for c in (5, 50, 100) for k in (0, 1)]
    mid = [{"cell_px": c, **put(mean_band(middle(z, c)))} for c in (5, 50)]
    dist = [{"cell_px": c, **put(mean_band(far(z, c)), "px")} for c in (5, 50)]
    points = [{"points": n, "cell_px": c, **put(mean_band(per[c] if n == N else peak(z, c, n)))} for n in (1000, 5000, 20000) for c in (5, 10, 20, 50)]
    spread = [{"spread_px": s, "cell_px": c, **put(mean_band(per[c] if s == HILL else peak(z, c, spread=s)))} for s in (40, 60, 90) for c in (5, 50)]
    form = {"true_peak_per_px": t, "true_points_in_5px_cell": 25 * t, "true_points_in_50px_cell": 2500 * t, "mean_50px_corner_at_top": cell_mean(50, True), "mean_50px_top_in_middle": cell_mean(50, False),
            "mean_100px_top_in_middle": cell_mean(100, False), "mean_100px_corner_at_top": cell_mean(100, True), "mean_5px_corner_at_top": cell_mean(5, True)}
    p0 = one_hill(z[0], N).copy(); below = {str(c): int((per[c] < 1).sum()) for c in (5, 50)}; del z
    remake = []
    for i in range(1, 6):
        y = make_hill(FIELD_SEED * 100 + i); a, b = mean_band(peak(y, 5)), mean_band(peak(y, 50)); remake.append({"seed": FIELD_SEED * 100 + i, **put(a, "cell5_times"), **put(b, "cell50_times")}); del y

    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "main": {"cell5": by_cell[1], "cell50": by_cell[5], "figures_below_1": below},
           "formula": form, "by_cell": by_cell, "by_start": start, "middle_cell": mid, "distance_from_top": dist, "by_points": points, "by_spread": spread, "remake": remake}
    (RES / "a3186_main.json").write_text(json.dumps(tidy(out), ensure_ascii=False, indent=1), encoding="utf-8")
    for name, rows in (("by_cell", by_cell), ("by_start", start), ("by_points", points), ("by_spread", spread), ("remake", remake)): table(RES / (name + ".csv"), rows)
    table(DATA / "figures_peak.csv", [{"figure": i + 1, **{"cell%d" % c: v[i] for c, v in per.items()}} for i in range(FIGS)])
    f = lambda v: "%s倍" % format(round_half_up(v, 2), ".2f")

    # 図1：見本（点・5画素・50画素。色の段は同じ）
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.6)); from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("b", ["white", LIGHT, BLUE, "#0d2f5c"])
    ax[0].plot(p0[:, 0], p0[:, 1], ".", color=BLUE, ms=1.6); ax[0].set_aspect("equal"); ax[0].set_title("点の場所\n5,000個", fontsize=12)
    for a, c in zip(ax[1:], (5, 50)):
        k = cells(p0, c); im = a.imshow(k / c ** 2 / t, cmap=cm, vmin=0, vmax=2.5, extent=(0, SIZE, SIZE, 0), interpolation="nearest"); y, x = np.unravel_index(k.argmax(), k.shape)
        a.add_patch(plt.Rectangle((x * c - (4 if c == 5 else 0), y * c - (4 if c == 5 else 0)), c + (8 if c == 5 else 0), c + (8 if c == 5 else 0), fill=False, ec=INK, lw=1.8))
        a.set_title("マスの幅%d画素\nいちばん多いマスは%s" % (c, f(k.max() / c ** 2 / t)), fontsize=12)
    for a in ax:
        a.set(xlim=(0, SIZE), ylim=(SIZE, 0)); a.plot(250, 250, "+", color=INK, ms=11, mew=1.6); a.set_xticks([]); a.set_yticks([]); [s.set_visible(True) or s.set_color(GRAY) for s in a.spines.values()]
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02).set_label("混み方（本当のてっぺんの何倍か）")
    fig.text(0.13, 0.08, "＋は本当のてっぺん。黒い枠はいちばん点の多いマス（5画素の方は、見えるように枠を広げてある）", fontsize=10); save(fig, "a3186_sample.png", SRC.replace("200枚", "200枚のうちの1枚目"), 0.05)

    # 図2：マスの幅
    fig, a = plt.subplots(figsize=(8.8, 4.7)); y = [r["times"] for r in by_cell]
    a.bar(range(7), y, 0.62, color=BLUE, label="いちばん多いマス（線は値の幅）"); a.errorbar(range(7), y, [[r["times"] - r["times_lo"] for r in by_cell], [r["times_hi"] - r["times"] for r in by_cell]], fmt="none", ecolor=INK, capsize=4, lw=1.2)
    a.axhline(1, color=GRAY, lw=1.8, ls="--", label="本当のてっぺん（1倍）")
    for i, v in enumerate(y): a.text(i, max(v, 1) + 0.13, f(v), ha="center")
    a.set_xticks(range(7), ["%d画素" % r["cell_px"] for r in by_cell]); a.set(ylim=(0, 6.8), ylabel="てっぺんの混み方（本当の何倍か）", xlabel="マスの幅"); a.set_title("細かいマスでは高く、粗いマスでは低く見える（5,000個・広がり60画素）"); a.legend(frameon=False); save(fig, "a3186_by_cell.png", SRC)

    # 図3：点の数・広がり・マスの始まり
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.5)); st = {5: dict(ls="-", marker="o"), 50: dict(ls="--", marker="s", mfc="white")}
    for c in (5, 50):
        for a, rows, key in ((ax[0], points, "points"), (ax[1], spread, "spread_px")):
            r = [q for q in rows if q["cell_px"] == c]; a.errorbar(range(3), [q["times"] for q in r], [[q["times"] - q["times_lo"] for q in r], [q["times_hi"] - q["times"] for q in r]], color=BLUE, ecolor=INK, capsize=3, ms=7, label="マスの幅%d画素" % c, **st[c])
            for i, q in enumerate(r): a.text(i + (0.08 if a is ax[0] or c == 50 else -0.08), q["times"] + (0.12 if c == 5 else -0.36), f(q["times"]), fontsize=9.5, ha="left" if a is ax[0] or c == 50 else "right")
    ax[0].set_xticks(range(3), ["1,000個", "5,000個", "20,000個"]); ax[0].set_title("点の数（広がり60画素）", fontsize=12); ax[1].set_xticks(range(3), ["40画素", "60画素", "90画素"]); ax[1].set_title("山の広がり（5,000個）", fontsize=12)
    y = [r["times"] for r in start]; ax[2].bar(range(6), y, 0.62, color=BLUE)
    ax[2].errorbar(range(6), y, [[r["times"] - r["times_lo"] for r in start], [r["times_hi"] - r["times"] for r in start]], fmt="none", ecolor=INK, capsize=4, lw=1.2)
    for i, v in enumerate(y): ax[2].text(i, max(v, 1) + 0.1 if v > 0.75 else v + 0.08, f(v), ha="center", fontsize=9.5)
    ax[2].set_xticks(range(6), ["%d\n%s" % (r["cell_px"], "半分\nずらす" if r["start_px"] else "端から") for r in start], fontsize=9.5); ax[2].set_xlabel("マスの幅（画素）と始まり"); ax[2].set_title("マスの始まり（5,000個・広がり60画素）", fontsize=12)
    for a in ax: a.axhline(1, color=GRAY, lw=1.8, ls="--", label="本当のてっぺん（1倍）"); a.set_ylim(0, 5)
    for a in ax[:2]: a.set_xlim(-0.5, 2.6)
    ax[0].set_ylabel("てっぺんの混み方（本当の何倍か）"); ax[0].legend(frameon=False, loc="upper right", fontsize=10); fig.tight_layout(); save(fig, "a3186_by_setting.png", SRC)


if __name__ == "__main__":
    main()
