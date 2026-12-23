"""記事3177：1つの山に集まる点を増やしたときの、少しでも見える点の割合"""
import csv, json, resource, time
from common import *

SRC = "作成者が置いた架空の図（乱数の種 3177）"
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def counts(xy, r=RADIUS, fine=1):
    """1枚打って、要る数だけ残す：少しでも見える点%・4分の1以上%・半分以上%・全部見える%・塗られた面積（細かくしない画素の数）"""
    t = paint(xy, r, fine); s, o = t["seen"], t["own"]
    return [100 * (s > 0).mean(), 100 * (4 * s >= o).mean(), 100 * (2 * s >= o).mean(), 100 * (s == o).mean(), t["area"] / fine ** 2]


def each(sheets, f):
    """1枚ずつ数え、数だけをためる［数の種類×図］"""
    return np.array([f(q) for q in sheets], float).T


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(v, 6)) if isinstance(v, float) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def picture(ax, m, colors):
    """画素のままの見本の図。m は画素ごとの番号（0 は下地）"""
    from matplotlib.colors import ListedColormap
    ax.imshow(m, cmap=ListedColormap(["#ffffff"] + colors), vmin=0, vmax=len(colors), interpolation="nearest", origin="lower", extent=(0, m.shape[1], 0, m.shape[0]))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)


def bars(ax, x, v, color, width=0.6, **k):
    """v は［値・下・上］の列。幅は細い線"""
    v = np.array(v); return ax.bar(x, v[:, 0], width, color=color, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}, **k)


def main():
    t0 = time.time(); check(); z = make_hill(); ns = (1000, 2000, 3000, 5000, 10000, 20000)
    # ---- 点の数ごと ----
    share = {}; rows = []; by = {}
    for n in ns:
        c = each(z, lambda q: counts(one_hill(q, n))); share[n] = c[0]
        by[n] = {"seen_pct": pack(mean_band(c[0])), "seen_points": pack(mean_band(c[0] * n / 100)), "hidden_points": pack(mean_band(n - c[0] * n / 100)),
                 "painted_of_total_pct": pack(mean_band(100 * c[4] / (n * np.pi * 9))), "formula_painted_of_total_pct": 100 * hill_area(n) / (n * np.pi * 9),
                 "sheet_min": float(c[0].min()), "sheet_max": float(c[0].max())}
        rows += [{"case": "点の数", "points": n, "seen_pct": by[n]["seen_pct"][0], "low": by[n]["seen_pct"][1], "high": by[n]["seen_pct"][2]}]
    OUT["by_points"] = {str(n): by[n] for n in ns}
    seen = {n: share[n] * n / 100 for n in ns}
    OUT["main"] = {"from_1000": by[1000]["seen_pct"], "to_20000": by[20000]["seen_pct"], "diff_points": pack(mean_band(share[20000] - share[1000])),
                   "seen_points_ratio": pack(ratio_band(seen[20000], seen[1000])), "added_10000_seen_more": pack(mean_band(seen[20000] - seen[10000]))}
    print("点の数", round(time.time() - t0), flush=True)
    # ---- 20,000個で、どこ・どの順の点が隠れるか ----
    edge = np.arange(0, 181, 30); ring, tenth = [], []; part = []; first = None
    for q in z:
        v = paint(one_hill(q, 20000))["seen"] > 0; d = HILL * np.hypot(q[:, 0], q[:, 1]); k = np.minimum(d // 30, 6).astype(int)
        ring.append(100 * np.bincount(k, v, 7) / np.bincount(k, minlength=7)); tenth.append(100 * v.reshape(10, -1).mean(1))
        part.append([100 * v[d < 30].mean(), 100 * v[(d >= 60) & (d < 120)].mean(), 100 * v[d >= 150].mean()])
        if first is None: first = np.bincount(k, minlength=7).tolist()
    ring, tenth, part = (np.array(a).T for a in (ring, tenth, part))
    OUT["rings_20000"] = {n: pack(mean_band(a)) for n, a in zip(["0-30", "30-60", "60-90", "90-120", "120-150", "150-180", "180-"], ring)}
    OUT["parts_20000"] = {n: pack(mean_band(a)) for n, a in zip(["within30", "60to120", "over150"], part)}
    OUT["order_tenths_20000"] = [pack(mean_band(a)) for a in tenth]
    # ---- 置き方・画素の細かさ ----
    lay = {}
    for s in (40, 90): lay["広がり%d画素" % s] = {str(n): pack(mean_band(each(z, lambda q: counts(one_hill(q, n, s)))[0])) for n in (1000, 5000, 20000)}
    g = np.random.default_rng([FIELD_SEED, 9]).random((100, 20000, 2)); r = 2 * HILL * np.sqrt(g[..., 0]); a = 2 * np.pi * g[..., 1]
    d = SIZE / 2 + np.stack([r * np.cos(a), r * np.sin(a)], -1); del g, r, a
    lay["半径120画素の丸に同じ割合"] = {str(n): pack(mean_band(each(d, lambda q: counts(q[:n]))[0])) for n in (1000, 5000, 20000)}; del d
    OUT["layouts"] = lay; print("置き方", round(time.time() - t0), flush=True)
    OUT["finer_pixels_20sheets"] = {str(f): {str(n): pack(mean_band(each(z[:20], lambda q: counts(one_hill(q, n), 3, f))[0])) for n in (1000, 5000, 20000)} for f in (1, 2, 4)}
    print("細かさ", round(time.time() - t0), flush=True)
    for k, v in lay.items(): rows += [{"case": k, "points": int(n), "seen_pct": b[0], "low": b[1], "high": b[2]} for n, b in v.items()]
    for k, v in OUT["finer_pixels_20sheets"].items(): rows += [{"case": "画素を縦横%s倍に細かく（20枚）" % k, "points": int(n), "seen_pct": b[0], "low": b[1], "high": b[2]} for n, b in v.items()]
    write_csv(RES / "cases.csv", rows)
    write_csv(DATA / "seen_by_sheet.csv", [{"sheet": i + 1, **{"seen_%d" % n: int(round(seen[n][i])) for n in ns}} for i in range(FIGS)])
    # ---- 場の作り直し ----
    re = []
    for s in range(317701, 317706):
        y = make_hill(s); a, b = (each(y, lambda q: counts(one_hill(q, n)))[0] for n in (1000, 20000)); re.append({"seed": s, "from_1000": float(a.mean()), "to_20000": float(b.mean()), "diff_points": float((b - a).mean()), "seen_points_ratio": float(20 * b.sum() / a.sum())})
    OUT["remake"] = {"runs": re, "range": {k: [min(x[k] for x in re), max(x[k] for x in re)] for k in list(re[0])[1:]}}
    # ---- 図1：見本 ----
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.3))
    for x, n in zip(ax, (1000, 5000, 20000)):
        t = paint(one_hill(z[0], n)); picture(x, (t["owner"] >= 0).reshape(SIZE, SIZE).astype(int), [BLUE])
        x.set_title("{:,}個".format(n)); x.set_xlabel("少しでも見える点 {:,}個".format(int((t["seen"] > 0).sum())))
    fig.suptitle("1つの山に集まる点を増やした図（1枚目、500×500画素、半径3画素）", y=1.0); fig.tight_layout(); save(fig, "a3177_example.png", SRC + "。青は点で塗られた画素")
    # ---- 図2：割合と個数 ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4)); v = np.array([by[n]["seen_pct"] for n in ns])
    ax[0].plot(ns, v[:, 0], "o-", color=BLUE); up = [(9, 2)] * 6
    for n, y, o in zip(ns, v[:, 0], up): ax[0].annotate("%.1f%%" % round_half_up(y, 1), (n, y), xytext=o, textcoords="offset points", fontsize=9.5)
    ax[0].set_xticks(range(0, 20001, 5000)); ax[0].set(ylim=(0, 108), xlim=(0, 22500), xlabel="打った点の数（個）", ylabel="少しでも見える点（%）"); ax[0].set_title("割合は下がりつづける")
    x = np.arange(6); a = np.array([by[n]["seen_points"][0] for n in ns]); ax[1].bar(x, a, color=BLUE, width=.65, label="少しでも見える点")
    ax[1].bar(x, np.array(ns) - a, bottom=a, color=LIGHT, edgecolor=INK, linewidth=.6, hatch="///", width=.65, label="隠れて見えない点")
    for i, y in zip(x, a): ax[1].text(i, ns[i] + 250, "見える\n{:,.0f}個".format(round_half_up(y, 0)), ha="center", fontsize=8.5)
    ax[1].set_xticks(x, ["{:,}".format(n) for n in ns]); ax[1].set(ylim=(0, 23000), xlabel="打った点の数（個）", ylabel="点の数（個）"); ax[1].set_title("見える個数は、打った数ほど増えない"); ax[1].legend(frameon=False, loc="upper left", fontsize=9.5)
    ax[1].yaxis.set_major_formatter(lambda v, p: "{:,.0f}".format(v)); ax[0].xaxis.set_major_formatter(lambda v, p: "{:,.0f}".format(v))
    fig.tight_layout(); save(fig, "a3177_share_and_count.png", SRC + "。200枚の平均。500×500画素、半径3画素、広がり60画素")
    # ---- 図3：どこ・どの順の点か ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    v = list(OUT["rings_20000"].values()); bars(ax[0], np.arange(7), v, BLUE, .7); ax[0].set_xticks(range(7), ["0〜30", "30〜60", "60〜90", "90〜120", "120〜150", "150〜180", "180〜"], fontsize=9)
    ax[0].set(ylim=(0, 112), xlabel="図の真ん中からの距離（画素）", ylabel="少しでも見える点（%）"); ax[0].set_title("真ん中ほど隠れる")
    w = OUT["order_tenths_20000"]; bars(ax[1], np.arange(10), w, BLUE, .7); ax[1].set_xticks(range(10), [str(i + 1) for i in range(10)])
    ax[1].set(ylim=(0, 112), xlabel="打った順（2,000個ずつ。1が初め、10が終わり）", ylabel="少しでも見える点（%）"); ax[1].set_title("先に打った点ほど隠れる")
    for x, u in zip(ax, (v, w)):
        for i, b in enumerate(u): x.text(i, b[2] + 1.8, "%.1f" % round_half_up(b[0], 1), ha="center", fontsize=9)
    fig.tight_layout(); save(fig, "a3177_where_and_order.png", SRC + "。20,000個の図200枚の平均。500×500画素、半径3画素、広がり60画素")
    finish("a3177_main.json", t0)


if __name__ == "__main__":
    main()
