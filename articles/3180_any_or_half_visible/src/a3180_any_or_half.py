"""記事3180：「少しでも見える」と「半分以上見える」で数えた点の割合"""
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


STEP = ("any", "quarter", "half", "full")


def steps(c):
    """少しでも・4分の1以上・半分以上・全部見える点の割合と、半分以上−少しでもの差"""
    return {**{k: pack(mean_band(v)) for k, v in zip(STEP, c)}, "diff_half_minus_any": pack(mean_band(c[2] - c[0]))}


def main():
    t0 = time.time(); check(); z = make_hill(); P = {}; ns = (1000, 2000, 5000, 10000, 20000)
    for n in ns:
        c = each(z, lambda q: counts(one_hill(q, n))); P[n] = steps(c)
        if n == 5000: keep = c
    OUT["main"] = P[5000]; OUT["by_points"] = {str(n): P[n] for n in ns}
    c = keep; OUT["sheet_min_max_5000"] = {"any": [float(c[0].min()), float(c[0].max())], "half": [float(c[2].min()), float(c[2].max())]}
    OUT["visible_but_under_half_5000"] = {"pct_of_all": pack(mean_band(c[0] - c[2])), "pct_of_seen": pack(ratio_band(c[0] - c[2], c[0])), "points": pack(mean_band(50 * (c[0] - c[2])))}
    OUT["visible_but_under_half_5000"]["pct_of_seen"] = [100 * x for x in OUT["visible_but_under_half_5000"]["pct_of_seen"]]
    print("点の数", round(time.time() - t0), flush=True)
    OUT["finer_pixels_20sheets"] = {str(f): steps(each(z[:20], lambda q: counts(one_hill(q, 5000), 3, f))) for f in (1, 2, 4)}
    print("細かさ", round(time.time() - t0), flush=True)
    K = {"広がり40画素": lambda q: counts(one_hill(q, 5000, 40)), "広がり90画素": lambda q: counts(one_hill(q, 5000, 90)), "半径1画素": lambda q: counts(one_hill(q, 5000), 1), "半径2画素": lambda q: counts(one_hill(q, 5000), 2), "半径5画素": lambda q: counts(one_hill(q, 5000), 5)}
    L = {k: steps(each(z, f)) for k, f in K.items()}; e = make_even(); L["でたらめに散らばる"] = steps(each(e, lambda q: counts(q[:5000]))); del e
    OUT["cases"] = L
    own = np.concatenate([paint(one_hill(q, 5000), 1)["own"] for q in z[:20]]); OUT["pixels_per_dot_radius1"] = {str(k): int(v) for k, v in enumerate(np.bincount(own)) if v}
    own = np.concatenate([paint(one_hill(q, 5000), 3)["own"] for q in z[:20]]); OUT["pixels_per_dot_radius3"] = {str(k): int(v) for k, v in enumerate(np.bincount(own)) if v}
    re = []
    for s in range(317701, 317706): x = each(make_hill(s), lambda q: counts(one_hill(q, 5000))); re.append({"seed": s, "any": float(x[0].mean()), "half": float(x[2].mean()), "diff_half_minus_any": float((x[2] - x[0]).mean())})
    OUT["remake"] = {"runs": re, "range": {k: [min(x[k] for x in re), max(x[k] for x in re)] for k in list(re[0])[1:]}}
    rows = [{"case": n, **{k: v[k][0] for k in STEP}, "diff_half_minus_any": v["diff_half_minus_any"][0]} for n, v in [("{}個".format(n), P[n]) for n in ns] + list(L.items()) + [("画素を縦横%s倍に細かく（20枚）" % f, v) for f, v in OUT["finer_pixels_20sheets"].items()]]
    write_csv(RES / "cases.csv", rows)
    write_csv(DATA / "steps_by_sheet_5000.csv", [{"sheet": i + 1, **{"%s_points" % k: int(round(50 * c[j][i])) for j, k in enumerate(STEP)}} for i in range(FIGS)])
    # ---- 図1：拡大した見本 ----
    xy = one_hill(z[0], 5000); t = paint(xy); o = t["owner"].reshape(SIZE, SIZE); h = 2 * t["seen"] >= t["own"]; x0, y0, w = 285, 285, 60
    cut = o[y0:y0 + w, x0:x0 + w]; m = np.where(cut < 0, 0, np.where(h[cut], 2, 1)); fig, ax = plt.subplots(figsize=(7.2, 7)); picture(ax, m, [BLUE, PURPLE])
    for i, j in zip(*np.nonzero(cut[:, 1:] != cut[:, :-1])): ax.plot([j + 1, j + 1], [i, i + 1], color="w", lw=1.1)
    for i, j in zip(*np.nonzero(cut[1:] != cut[:-1])): ax.plot([j, j + 1], [i + 1, i + 1], color="w", lw=1.1)
    g = (t["seen"] == 0) & (np.abs(xy - (x0 + w / 2, y0 + w / 2)) < w / 2 - .5).all(1); ax.plot(xy[g, 0] - x0, xy[g, 1] - y0, "o", ms=5, mfc=LIGHT, mec=INK, mew=.7)
    from matplotlib.lines import Line2D; from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PURPLE, label="半分以上見える点"), Patch(color=BLUE, label="見えるが半分に届かない点"), Line2D([], [], ls="", marker="o", ms=6, mfc=LIGHT, mec=INK, label="1画素も見えない点の真ん中")], loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3, frameon=False, fontsize=9.5)
    ax.set_xlim(0, w); ax.set_ylim(0, w); ax.set_title("5,000個の図の一部を拡大（1枚目、60×60画素）"); save(fig, "a3180_zoom.png", SRC + "。白い線は、いちばん上の点が変わる所", y=0.03)
    # ---- 図2：段ごとと、点の数ごと ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5)); v = [P[5000][k] for k in STEP]
    for i, (b, col) in enumerate(zip(v, (BLUE, "w", PURPLE, "w"))): bars(ax[0], [i], [b], col, .62, edgecolor=INK if col == "w" else col); ax[0].text(i, b[2] + 1.5, "%.1f%%" % round_half_up(b[0], 1), ha="center")
    ax[0].set_xticks(range(4), ["少しでも", "4分の1\n以上", "半分以上", "全部"]); ax[0].set(ylim=(0, 100), ylabel="見える点の割合（%）", xlabel="どれだけ残っていれば「見える」とするか"); ax[0].set_title("5,000個の、見える点の割合")
    for k, col, mk, name in (("any", BLUE, "o-", "少しでも見える点"), ("half", PURPLE, "s-", "半分以上見える点")):
        y = [P[n][k][0] for n in ns]; ax[1].plot(ns, y, mk, color=col, label=name)
        for n, u in zip(ns, y): ax[1].annotate("%.1f" % round_half_up(u, 1), (n, u), xytext=(7, 4), textcoords="offset points", fontsize=9)
    ax[1].set_xticks(range(0, 20001, 5000)); ax[1].set(ylim=(0, 108), xlim=(0, 22000), xlabel="打った点の数（個）", ylabel="見える点の割合（%）"); ax[1].xaxis.set_major_formatter(lambda v, p: "{:,.0f}".format(v)); ax[1].legend(frameon=False); ax[1].set_title("2つの数え方の開きは、点の数で変わる")
    fig.tight_layout(); save(fig, "a3180_steps_and_points.png", SRC + "。200枚の平均。500×500画素、半径3画素、広がり60画素")
    # ---- 図3：画素の細かさ ----
    fig, ax = plt.subplots(figsize=(7.8, 4.5)); F = OUT["finer_pixels_20sheets"]
    for k, col, mk, name in (("any", BLUE, "o-", "少しでも見える点"), ("half", PURPLE, "s-", "半分以上見える点")):
        y = np.array([F[f][k] for f in ("1", "2", "4")]); ax.errorbar(range(3), y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt=mk, color=col, ecolor=INK, elinewidth=1, capsize=3, label=name)
        for i, u in enumerate(y[:, 0]): ax.annotate("%.1f%%" % round_half_up(u, 1), (i, u), xytext=(0, 10), textcoords="offset points", ha="center")
    ax.set_xticks(range(3), ["500×500画素\n（主な場）", "1,000×1,000画素", "2,000×2,000画素"]); ax.set(ylim=(0, 100), xlim=(-.4, 2.4), ylabel="見える点の割合（%）"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .1)); ax.set_title("画素を細かくすると、「少しでも」だけが増える")
    save(fig, "a3180_finer_pixels.png", SRC + "。はじめの20枚の平均。点の大きさと場所は図に対して同じ。5,000個、広がり60画素")
    finish("a3180_main.json", t0)


if __name__ == "__main__":
    main()
