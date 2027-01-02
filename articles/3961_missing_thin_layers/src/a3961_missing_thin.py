"""3961 薄い縞（0.5mm・1mm に届かない縞）を見落としたとき、数えた縞は1,000年の何%になるか"""
import csv, json
from common import *

NO = 3961
SRC = f"出典：作成者が置いた架空の場（記事{NO}、乱数の種 {FIELD_SEED}）"
COLOR = {1.5: GREEN, 3.0: BLUE, 6.0: ORANGE}
LINES = (0, 500, 1000)                                       # 見落とす線（µm）。0は全部数える
r4 = lambda v: round_half_up(v, 4)
band = lambda v: [r4(q) for q in mean_ci(v)]                 # 平均・幅の下・幅の上（場所ごとの値から）
rng = lambda *a: np.random.default_rng([NO, *a])
KINDS = {"とがった山": "sharp", "まれに大きく削れる": "rare", "前の年に似る": "follow"}
span = lambda v: [r4(min(v)), r4(max(v))]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def left(z, spread, mean=MEAN):
    """年ごとに残った縞の厚さ（µm）"""
    return kept(heights(changes(z, mean, spread)))


def left_fine(g, spread, cuts, sites=500, mean=MEAN):
    """1年を cuts 回に分けた場。1年の平均とばらつきは同じ"""
    return by_year(kept(heights(changes(draw_z(g, sites, YEARS * cuts), mean / cuts, spread / np.sqrt(cuts)))), cuts)


def seen(t, line):
    """場所ごとに、残った厚さが line（µm）以上の縞の数÷1,000年（%）"""
    return 100 * ((t > 0) & (t >= line)).mean(1)


def main():
    got = rounded(field_check()); z = make_field(); out, curve, rows = {}, [], []
    grid = list(range(0, 2001, 100))
    for s in SPREADS:
        x = changes(z, MEAN, s); t = kept(heights(x)); k = t > 0; n = f"{s:g}mm"; thin = k & (t < 1000)
        o = {"seen_pct": {f"{c / 1000:g}": band(seen(t, c)) for c in LINES},
             "missed_of_kept_pct": {f"{c / 1000:g}": r4(100 * (k & (t < c)).sum() / k.sum()) for c in LINES[1:]},
             "missed_thickness_pct": {f"{c / 1000:g}": r4(100 * t[t < c].sum() / t.sum()) for c in LINES[1:]},
             "missed_1mm_that_began_under_1mm_pct": r4(100 * (thin & (x < 1000)).sum() / thin.sum()),
             "kept_mean_mm": {f"{c / 1000:g}": r4(t[k & (t >= c)].mean() / 1000) for c in LINES}}
        again = [left(draw_z(rng(i)), s) for i in range(1, 6)]
        o["again_range"] = {f"{c / 1000:g}": span([seen(u, c).mean() for u in again]) for c in LINES}
        big = {c: [] for c in LINES + (1800, 1900, 2000)}
        for i in range(101, 111):
            u = left(draw_z(rng(i)), s)
            for c in big: big[c].append(seen(u, c))
        o["sites_20000"] = {f"{c / 1000:g}": band(np.concatenate(v)) for c, v in big.items()}
        o["other_shapes"] = {a: [r4(seen(u, c).mean()) for c in LINES] for a, u in ((a, left(draw_z(rng(10 + j), kind=b), s)) for j, (a, b) in enumerate(KINDS.items()))}
        o["split_year"] = {q: [band(seen(u, c)) for c in LINES] for q, u in ((q, left_fine(rng(20, q), s, q)) for q in (1, 2, 4, 12))}
        out[n] = o; curve.append([r4(seen(t, c).mean()) for c in grid])
        rows += [[n, "主な場", c, *o["seen_pct"][c]] for c in ("0", "0.5", "1")] + [[n, "2万か所", c, *o["sites_20000"][c]] for c in ("0", "0.5", "1")]
        rows += [[n, a, c, v, "", ""] for a, w in o["other_shapes"].items() for c, v in zip(("0", "0.5", "1"), w)]
        rows += [[n, f"1年を{q}回に分ける（500か所）", c, *v] for q, w in o["split_year"].items() for c, v in zip(("0", "0.5", "1"), w)]
    gap = {c: r4(out["1.5mm"]["seen_pct"][c][0] - out["6mm"]["seen_pct"][c][0]) for c in ("0", "0.5", "1")}
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "sites": SITES, "years": YEARS, "by_spread": out,
               "gap_1.5mm_minus_6mm_points": gap}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", ["ばらつき", "置き方", "数える縞の厚さの下限（mm）", "1000年に占める%", "幅の下", "幅の上"], rows)
    write_csv(DATA / "by_line.csv", ["見落とす線（mm）", "ばらつき1.5mm（%）", "ばらつき3mm（%）", "ばらつき6mm（%）"], [[c / 1000, *(v[i] for v in curve)] for i, c in enumerate(grid)])

    # 図1：平均に近い1か所の縞
    t = left(z, 3.0); cnt = np.stack([((t > 0) & (t >= c)).sum(1) for c in LINES], 1); M = 24
    want = [int(round_half_up(M * v, 0)) for v in cnt.mean(0) / cnt.mean(0)[0]]
    for i in np.argsort(np.abs(cnt - cnt.mean(0)).sum(1), kind="stable"):
        q = t[i][t[i] > 0]; a = (len(q) - M) // 2; q = q[a:a + M] / 1000
        if [int((q >= c / 1000).sum()) for c in LINES] == want: break
    base = np.r_[0, np.cumsum(q)]
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 7), sharey=True)
    for ax, c, name in zip(axs, LINES, ("全部数える", "0.5mm 以上だけ", "1mm 以上だけ")):
        ok = q >= c / 1000
        ax.bar(np.zeros(M), q, 1, base[:-1], color=[LIGHT if v else GRAY for v in ok], edgecolor=INK, linewidth=0.5)
        for h, w, v in zip(base, q, ok):
            if not v: ax.plot(0.56, h + w / 2, marker="<", color=INK, ms=6)
        ax.set_title(f"{name}\nこの範囲で{ok.sum()}枚"); ax.set_xticks([]); ax.set_xlim(-0.6, 0.64); ax.spines["bottom"].set_visible(False)
    axs[0].set_ylabel("範囲の下の端からの高さ（mm）"); axs[0].set_ylim(0, base[-1] * 1.002)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=LIGHT, ec=INK), plt.Line2D([], [], color=INK, marker="<", ls="none")], labels=["残った縞", "見落とした縞（灰色）の位置"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.03))
    save(fig, f"a{NO}_one_place.png", SRC + "。ばらつき3mm。縞の数が平均に近い所から順に見て、真ん中の24枚で数えた枚数も平均に近い所を選んだ", y=0.03)

    # 図2：見落とす線を動かす
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for s, v in zip(SPREADS, curve):
        ax.plot([c / 1000 for c in grid], v, color=COLOR[s], lw=2.2, label=f"ばらつき{s:g}mm")
        for c in LINES: ax.plot(c / 1000, v[grid.index(c)] if c in grid else out[f"{s:g}mm"]["seen_pct"]["0.5"][0], "o", color=COLOR[s])
    ax.set_ylim(0, 70); ax.set_xlim(0, 2.02); ax.set_xticks(np.arange(0, 2.1, 0.5)); ax.set_xlabel("これより薄い縞を見落とす（mm）"); ax.set_ylabel("数えた縞÷1,000年（%）"); ax.legend(frameon=False)
    ax.set_title("見落とす線を上げると、3つの場の差が縮まり、1.9mm から上で順が入れかわる"); save(fig, f"a{NO}_by_line.png", SRC + "。2,000か所の平均。丸は0・0.5・1mm")

    # 図3：枚数と厚さ
    fig, ax = plt.subplots(figsize=(8, 4.3)); p = np.arange(3)
    A = [out[f"{s:g}mm"]["missed_of_kept_pct"]["1"] for s in SPREADS]; B = [out[f"{s:g}mm"]["missed_thickness_pct"]["1"] for s in SPREADS]
    ax.bar(p - 0.2, A, 0.38, color=[COLOR[s] for s in SPREADS]); ax.bar(p + 0.2, B, 0.38, color="white", edgecolor=[COLOR[s] for s in SPREADS], hatch="///", linewidth=1.5)
    for j in range(3): ax.text(j - 0.2, A[j] + 0.7, f"{round_half_up(A[j], 1)}%", ha="center"); ax.text(j + 0.2, B[j] + 0.7, f"{round_half_up(B[j], 1)}%", ha="center")
    ax.set_xticks(p); ax.set_xticklabels([f"ばらつき{s:g}mm" for s in SPREADS]); ax.set_ylim(0, 42); ax.set_ylabel("残った縞に占める割合（%）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=INK), plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="///")], labels=["枚数で", "厚さの合計で"], frameon=False)
    ax.set_title("1mm に届かない縞は、枚数では多く、厚さでは少ない"); save(fig, f"a{NO}_count_and_thickness.png", SRC + "。2,000か所の残った縞を合わせた割合")
    print(got == FIELD_EXPECTED, json.dumps([out, gap], ensure_ascii=False))


if __name__ == "__main__":
    main()
