"""3963 つもる速さが1年1mm と0.5mm の所で、残る年と、残った縞50枚の厚さから遅い所を当てられる割合"""
import csv, json
from common import *

NO = 3963
SRC = f"出典：作成者が置いた架空の場（記事{NO}、乱数の種 {FIELD_SEED} と {NO}）"
COLOR = {1.5: GREEN, 3.0: BLUE, 6.0: ORANGE}
SLOW, TAKE = 0.5, (20, 50, 100, 150)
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


def middle(t, n):
    """真ん中の n 枚の平均の厚さ（mm、場所ごと。n 枚ないときは欠け）"""
    out = []
    for r in t:
        q = r[r > 0]; a = (len(q) - n) // 2; out.append(q[a:a + n].mean() / 1000 if len(q) >= n else np.nan)
    return np.array(out)


def hits(a, b, n):
    """薄い方を遅い所と読んだときに当たる割合（%）。縞が n 枚ない組は除く"""
    u, v = middle(a, n), middle(b, n); ok = ~np.isnan(u + v)
    m = 100 * (v[ok] < u[ok]); lack = (np.isnan(v) & ~np.isnan(u)); both = np.isnan(u) & np.isnan(v)
    w = np.where(ok, v < u, np.where(lack, 1.0, np.where(both, 0.5, 0.0)))      # 足りない方を遅い所と読む。両方足りなければ半分
    return {"hit_pct": band(m), "pairs": int(ok.sum()), "left_out": int((~ok).sum()), "hit_pct_short_is_slow": r4(100 * w.mean())}


def pair(a, b, ns=(50,)):
    f = lambda t: {"kept_pct": band(100 * (t > 0).mean(1)), "thick_mm": r4(t[t > 0].mean() / 1000)}
    return {"fast": f(a), "slow": f(b), "take": {n: hits(a, b, n) for n in ns}}


def main():
    got = rounded(field_check()); za, zb = make_field(), make_field(NO); by, rows = {}, []
    for s in SPREADS:
        a, b = left(za, s), left(zb, s, SLOW); o = pair(a, b, TAKE)
        o["formula_kept_pct"] = [r4(100 * formula_kept(1, s)), r4(100 * formula_kept(SLOW, s))]
        o["fewer_years_pct"] = r4(100 * (1 - (b > 0).mean() / (a > 0).mean())); o["thinner_pct"] = r4(100 * (1 - b[b > 0].mean() / a[a > 0].mean()))
        na, nb = (a > 0).sum(1), (b > 0).sum(1); o["hit_by_count_pct"] = r4(100 * ((nb < na) + 0.5 * (nb == na)).mean())
        g = []
        for i in range(1, 6): g.append(pair(left(draw_z(rng(i)), s), left(draw_z(rng(i, 1)), s, SLOW), (20, 50)))
        o["again_range"] = {**{f"{n}枚": span([q["take"][n]["hit_pct"][0] for q in g]) for n in (20, 50)}, "速い所の残る年": span([q["fast"]["kept_pct"][0] for q in g]), "遅い所の残る年": span([q["slow"]["kept_pct"][0] for q in g]),
                            "速い所の厚さ": span([q["fast"]["thick_mm"] for q in g]), "遅い所の厚さ": span([q["slow"]["thick_mm"] for q in g])}
        u, v, few, ka, kb, h20 = [], [], [], [], [], []
        for i in range(101, 111):
            a, b = left(draw_z(rng(i)), s), left(draw_z(rng(i, 1)), s, SLOW); u.append(middle(a, 50)); v.append(middle(b, 50)); few.append((b > 0).sum(1) - (a > 0).sum(1)); h20.append((middle(a, 20), middle(b, 20))); ka.append(100 * (a > 0).mean(1)); kb.append(100 * (b > 0).mean(1))
        few = np.concatenate(few)
        u, v = np.concatenate(u), np.concatenate(v); ok = ~np.isnan(u + v); o["pairs_20000"] = {"hit_pct": band(100 * (v[ok] < u[ok])), "left_out": int((~ok).sum()), "slow_has_fewer_stripes": int((few < 0).sum()), "same_number": int((few == 0).sum()), "all_pairs": len(few), "fast_kept_pct": band(np.concatenate(ka)), "slow_kept_pct": band(np.concatenate(kb))}
        u, v = (np.concatenate([h[j] for h in h20]) for j in (0, 1)); ok = ~np.isnan(u + v); o["pairs_20000"].update(hit_pct_20=band(100 * (v[ok] < u[ok])), left_out_20=int((~ok).sum()))
        by[f"{s:g}mm"] = o
        rows += [[f"{s:g}mm", "0.5mm", n, *q["hit_pct"], q["left_out"]] for n, q in o["take"].items()]
    shapes = {a: pair(left(draw_z(rng(10 + j), kind=k), 3.0), left(draw_z(rng(10 + j, 1), kind=k), 3.0, SLOW)) for j, (a, k) in enumerate(KINDS.items())}
    speeds = {f"{m:g}mm": pair(left(za, 3.0), left(zb, 3.0, m)) for m in (0.8, 0.2)}
    split = {q: pair(left_fine(rng(20, q), 3.0, q, 1000), left_fine(rng(21, q), 3.0, q, 1000, SLOW)) for q in (2, 4)}
    rows += [["3mm", "0.5mm・" + a, 50, *o["take"][50]["hit_pct"], o["take"][50]["left_out"]] for a, o in shapes.items()] + [["3mm", m, 50, *o["take"][50]["hit_pct"], o["take"][50]["left_out"]] for m, o in speeds.items()]
    rows += [["3mm", f"0.5mm・1年を{q}回に分ける（1,000組）", 50, *o["take"][50]["hit_pct"], o["take"][50]["left_out"]] for q, o in split.items()]
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "sites": SITES, "years": YEARS, "by_spread": by, "other_shapes": shapes, "other_speeds": speeds, "split_year": split},
              open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "hit_by_setting.csv", ["ばらつき", "遅い所の速さと場", "比べる枚数", "当たる%", "幅の下", "幅の上", "除いた組"], rows)

    # 図1：残る年と厚さ
    o = by["3mm"]; fig, axs = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, v, name, top, unit in ((axs[0], [o["fast"]["kept_pct"][0], o["slow"]["kept_pct"][0]], "縞が残る年（1,000年の%）", 48, "%"), (axs[1], [o["fast"]["thick_mm"], o["slow"]["thick_mm"]], "残った縞の厚さの平均（mm）", 3.2, "mm")):
        ax.bar([0, 1], v, 0.6, color=[BLUE, PURPLE]); ax.set_xticks([0, 1]); ax.set_xticklabels(["1年1mm の所", "1年0.5mm の所"]); ax.set_ylim(0, top); ax.set_ylabel(name)
        for j in (0, 1): ax.text(j, v[j] + top * 0.015, f"{round_half_up(v[j], 1 if unit == '%' else 2)}{unit}", ha="center")
    axs[0].set_title(f"年の数は約{round_half_up(o['fewer_years_pct'], 0):.0f}%少ない"); axs[1].set_title(f"厚さは約{round_half_up(o['thinner_pct'], 0):.0f}%薄いだけ"); fig.tight_layout()
    save(fig, f"a{NO}_years_and_thickness.png", SRC + "。ばらつき3mm、2,000か所ずつ")

    # 図2：50枚の平均の重なり
    u, v = middle(left(za, 3.0), 50), middle(left(zb, 3.0, SLOW), 50); bins = np.arange(1.2, 4.21, 0.1)
    fig, ax = plt.subplots(figsize=(8, 4.4)); ha, hb = np.histogram(u, bins)[0], np.histogram(v, bins)[0]
    assert ha.sum() == (~np.isnan(u)).sum() and hb.sum() == (~np.isnan(v)).sum()
    ax.stairs(ha, bins, color=BLUE, fill=True, alpha=0.45, label="1年1mm の所"); ax.stairs(hb, bins, color=PURPLE, fill=True, alpha=0.45, label="1年0.5mm の所"); ax.stairs(ha, bins, color=BLUE, lw=1.5); ax.stairs(hb, bins, color=PURPLE, lw=1.5)
    ax.set_xlabel("真ん中の50枚の平均の厚さ（mm、0.1mm きざみ）"); ax.set_ylabel("所の数"); ax.legend(frameon=False); ax.set_title("50枚の平均でも、2つの山は大きく重なる（ばらつき3mm）")
    save(fig, f"a{NO}_overlap_of_50.png", SRC + "。2,000か所ずつ")
    write_csv(DATA / "mean_of_50.csv", ["平均の厚さの下（mm）", "平均の厚さの上（mm）", "1年1mmの所の数", "1年0.5mmの所の数"], [[r4(bins[j]), r4(bins[j + 1]), int(ha[j]), int(hb[j])] for j in range(len(ha))])

    # 図3：枚数とばらつき
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in SPREADS:
        q = [by[f"{s:g}mm"]["take"][n] for n in TAKE if by[f"{s:g}mm"]["take"][n]["left_out"] < 200]; X = [n for n in TAKE if by[f"{s:g}mm"]["take"][n]["left_out"] < 200]
        m = [w["hit_pct"] for w in q]; ax.errorbar(X, [w[0] for w in m], [[w[0] - w[1] for w in m], [w[2] - w[0] for w in m]], color=COLOR[s], marker="o", lw=2, capsize=3, label=f"ばらつき{s:g}mm")
    ax.axhline(50, color=INK, ls=":", lw=1); ax.text(152, 44.5, "でたらめに選んだとき50%", ha="right", fontsize=9); ax.set_ylim(0, 105); ax.set_xlim(0, 160); ax.set_xticks(TAKE); ax.set_xlabel("比べる縞の枚数（2か所とも同じ枚数）"); ax.set_ylabel("遅い所を当てた組（%）")
    ax.legend(frameon=False, loc="lower right"); ax.set_title("厚さだけで当てられる割合は、ばらつきで大きく変わる"); save(fig, f"a{NO}_hit_by_count.png", SRC + "。線は平均±1.96×標準誤差。縞の足りない組が1割以上になる枚数は描いていない")
    print(got == FIELD_EXPECTED, json.dumps([by, shapes, speeds, split], ensure_ascii=False))


if __name__ == "__main__":
    main()
