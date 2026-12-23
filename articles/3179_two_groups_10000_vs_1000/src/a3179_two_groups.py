"""記事3179：件数が10倍違う2つの集まりの、塗られた面積の比"""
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


def two(z, na=10000, nb=1000, r=RADIUS, s=TWO, s2=None, back=False):
    """左の山 na 個・右の山 nb 個の、いちばん上に残った画素の数［左・右］。back=True なら右の山を先に打つ"""
    def f(q):
        xy = two_hills(q, na, nb, s)
        if s2: xy[na:] = one_hill(q[na:], nb, s2, CENTERS[1])
        if back: t = paint(np.concatenate([xy[na:], xy[:na]]), r)["seen"]; return t[nb:].sum(), t[:nb].sum()
        t = paint(xy, r)["seen"]; return t[:na].sum(), t[na:].sum()
    return each(z, f)


def alone(z, na=10000, nb=1000, r=RADIUS, s=TWO, s2=None):
    """2つの山を別々の図に打ったときの、塗られた画素の数［左・右］"""
    return each(z, lambda q: (paint(one_hill(q, na, s, CENTERS[0]), r)["area"], paint(one_hill(q[na:], nb, s2 or s, CENTERS[1]), r)["area"]))


def form(na=10000, nb=1000, r=RADIUS, s=TWO, s2=None):
    return hill_area(na, r, s) / hill_area(nb, r, s2 or s)


def main():
    t0 = time.time(); check(); z = make_hill(); a, b = two(z)
    # ---- 主な値 ----
    sa, sb = alone(z)
    def halves(q): m = paint(two_hills(q, 10000, 1000))["owner"].reshape(SIZE, SIZE) >= 0; return m[:, :250].sum(), m[:, 250:].sum()
    ha, hb = each(z, halves); ra, rb = two(z, back=True)
    OUT["formula"] = {"left": hill_area(10000, 3, TWO), "right": hill_area(1000, 3, TWO), "ratio": form(), "counts_ratio": 10.0}
    OUT["main"] = {"left_area": pack(mean_band(a)), "right_area": pack(mean_band(b)), "ratio": pack(ratio_band(a, b)), "sheet_10_90": [float(q_inv(a / b, .1)), float(q_inv(a / b, .9))],
                   "sheet_min_max": [float((a / b).min()), float((a / b).max())], "left_of_total_pct": 100 * a.mean() / (10000 * np.pi * 9), "right_of_total_pct": 100 * b.mean() / (1000 * np.pi * 9)}
    OUT["separate"] = {"left_area": pack(mean_band(sa)), "right_area": pack(mean_band(sb)), "ratio": pack(ratio_band(sa, sb)), "left_lost_when_together": pack(mean_band(sa - a)), "right_lost_when_together": pack(mean_band(sb - b)),
                       "ratio_diff_together_minus_separate": pack(mean_band(a / b - sa / sb))}
    OUT["right_first"] = {"left_area": pack(mean_band(ra)), "right_area": pack(mean_band(rb)), "ratio": pack(ratio_band(ra, rb))}
    OUT["halves"] = {"left_area": pack(mean_band(ha)), "right_area": pack(mean_band(hb)), "ratio": pack(ratio_band(ha, hb)),
                     "left_points_in_right_half": pack(mean_band(each(z, lambda q: [(150 + TWO * q[:10000, 0] > 250).sum()])[0])), "right_points_in_left_half": pack(mean_band(each(z, lambda q: [(350 + TWO * q[10000:11000, 0] < 250).sum()])[0]))}
    print("主", round(time.time() - t0), flush=True)
    # ---- 置き方を変える ----
    cs = [("両方の広がり30画素", dict(s=30)), ("両方の広がり60画素", dict(s=60)), ("右だけ広がり25画素", dict(s2=25)), ("右だけ広がり60画素", dict(s2=60)), ("半径1画素", dict(r=1)), ("半径2画素", dict(r=2)), ("半径5画素", dict(r=5)),
          ("5,000個と500個", dict(na=5000, nb=500)), ("1,000個と100個", dict(na=1000, nb=100)), ("2,000個と1,000個", dict(na=2000, nb=1000))]
    C = {"主（広がり40画素・半径3画素）": {"ratio": OUT["main"]["ratio"], "separate_ratio": OUT["separate"]["ratio"], "formula": form(), "counts_ratio": 10.0}}
    for k, w in cs: C[k] = {"ratio": pack(ratio_band(*two(z, **w))), "separate_ratio": pack(ratio_band(*alone(z, **w))), "formula": form(**w), "counts_ratio": w.get("na", 10000) / w.get("nb", 1000)}
    OUT["cases"] = C; print("置き方", round(time.time() - t0), flush=True)
    write_csv(RES / "cases.csv", [{"case": k, "counts_ratio": v["counts_ratio"], "area_ratio": v["ratio"][0], "low": v["ratio"][1], "high": v["ratio"][2], "separate_ratio": v["separate_ratio"][0], "formula": v["formula"]} for k, v in C.items()])
    write_csv(DATA / "area_by_sheet.csv", [{"sheet": i + 1, "left": int(a[i]), "right": int(b[i]), "left_alone": int(sa[i]), "right_alone": int(sb[i])} for i in range(FIGS)])
    re = []
    for s in range(317701, 317706): x, y = two(make_hill(s)); re.append({"seed": s, "left_area": float(x.mean()), "right_area": float(y.mean()), "ratio": float(x.sum() / y.sum())})
    OUT["remake"] = {"runs": re, "range": {k: [min(x[k] for x in re), max(x[k] for x in re)] for k in list(re[0])[1:]}}
    # ---- 図1：見本 ----
    fig, ax = plt.subplots(figsize=(6.6, 6.4)); t = paint(two_hills(z[0], 10000, 1000)); o = t["owner"].reshape(SIZE, SIZE); picture(ax, np.where(o < 0, 0, np.where(o < 10000, 1, 2)), [BLUE, ORANGE])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="左の山 10,000個（{:,}画素）".format(int(a[0]))), Patch(color=ORANGE, label="右の山 1,000個（{:,}画素）".format(int(b[0])))], loc="upper center", ncol=2, frameon=False, fontsize=9.5)
    ax.set_title("件数が10倍違う2つの集まり（1枚目）"); ax.set_xlabel("500×500画素、半径3画素、広がりはどちらも40画素"); save(fig, "a3179_example.png", SRC + "。右の山を後に打つ。色は、いちばん上に残った点がどちらの山か", y=0.03)
    # ---- 図2：面積と比 ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5)); m = OUT["main"]; bars(ax[0], [0], [m["left_area"]], BLUE); bars(ax[0], [1], [m["right_area"]], ORANGE)
    for i, k in enumerate(("left_area", "right_area")): ax[0].text(i, m[k][0] + 900, "{:,.0f}画素".format(round_half_up(m[k][0], 0)), ha="center")
    ax[0].set_xticks([0, 1], ["左の山\n10,000個", "右の山\n1,000個"]); ax[0].set(ylim=(0, 45000), ylabel="塗られた面積（画素）", xlim=(-.6, 1.6)); ax[0].yaxis.set_major_formatter(lambda v, p: "{:,.0f}".format(v)); ax[0].set_title("塗られた面積")
    v = [m["ratio"], OUT["separate"]["ratio"], OUT["halves"]["ratio"]]; ax[1].bar([0], [10], .6, color=GRAY); bars(ax[1], [1, 2, 3], v, "w", edgecolor=INK)
    for i, y in enumerate([10] + [q[0] for q in v]): ax[1].text(i, y + .22, "%s倍" % ("10" if i == 0 else "%.2f" % round_half_up(y, 2)), ha="center")
    ax[1].set_xticks(range(4), ["件数の比", "面積の比\n（主な場）", "別々の図に\n打った面積", "図を左右に\n切った面積"], fontsize=9.5); ax[1].set(ylim=(0, 11.5), ylabel="左÷右（倍）"); ax[1].set_title("左の山は右の山の何倍か")
    fig.tight_layout(); save(fig, "a3179_area_and_ratio.png", SRC + "。200枚の合計どうしの比。500×500画素、半径3画素、広がり40画素")
    # ---- 図3：置き方ごとの比 ----
    fig, ax = plt.subplots(figsize=(9.5, 5.4)); K = [k for k in C if C[k]["counts_ratio"] == 10]; y = np.arange(len(K))[::-1]; r = np.array([C[k]["ratio"] for k in K])
    ax.barh(y, r[:, 0], .6, color="w", edgecolor=INK, xerr=[r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}, label="数えた面積の比"); ax.plot([C[k]["formula"] for k in K], y, "D", color=GRAY, ms=7, label="式の値", zorder=4)
    ax.axvline(10, color=GRAY, lw=2, label="件数の比 10倍")
    for i, k in zip(y, K): ax.text(max(C[k]["ratio"][2], C[k]["formula"]) + .2, i, "%.2f倍" % round_half_up(C[k]["ratio"][0], 2), va="center", fontsize=9.5)
    ax.set_yticks(y, K); ax.set(xlim=(0, 10.8), xlabel="左の山÷右の山（倍）"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.12), ncol=3); ax.set_title("件数はどれも10倍なのに、面積の比は置き方で変わる"); save(fig, "a3179_by_layout.png", SRC + "。200枚の合計どうしの比。式は2つの山を別々の図に打ったとき", y=-0.06)
    finish("a3179_main.json", t0)


if __name__ == "__main__":
    main()
