"""3962 となりと同じ色の縞が1枚に見えるとき、見える縞は残った縞の何%になるか"""
import csv, json
from common import *

NO = 3962
SRC = f"出典：作成者が置いた架空の場（記事{NO}、増減の乱数の種 {FIELD_SEED}、色の乱数の種 {NO}）"
COLOR = {1.5: GREEN, 3.0: BLUE, 6.0: ORANGE}
NUMS = (2, 3, 4)                                             # 色の数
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


def colours(g, shape, c, redraw):
    """年ごとに redraw の割合で c 色から引き直す。引き直さない年は前の年の色"""
    new = g.integers(0, c, shape).astype(np.int8); ch = g.random(shape) < redraw; ch[:, 0] = True
    idx = np.where(ch, np.arange(shape[1]), 0); np.maximum.accumulate(idx, axis=1, out=idx)
    return np.take_along_axis(new, idx, 1)


def seen(k, col):
    """場所ごとに、見える縞の数÷残った縞の数（%）と、見える縞の数"""
    n = []
    for a, b in zip(k, col): n.append(1 + int((np.diff(b[a]) != 0).sum()))
    n = np.array(n); return 100 * n / k.sum(1), n


def gaps(k):
    """下から並べてとなりどうしの、年の差（場所を合わせて）"""
    return np.concatenate([np.diff(np.flatnonzero(a)) for a in k])


def step(k):
    """残った縞の%と、となりどうしが続いた2年である組の%、間に1度でも色の引き直し（2年に1度）が入る組の%"""
    d = gaps(k).astype(float); return {"kept_pct": r4(100 * k.mean()), "next_year_pairs_pct": r4(100 * (d == 1).mean()), "pairs_with_redraw_pct": r4(100 * (1 - 0.5 ** d).mean())}


def main():
    got = rounded(field_check()); z = make_field(); K = {s: left(z, s) > 0 for s in SPREADS}; res, rows = {}, []
    full = np.ones((SITES, YEARS), bool); keep = {}
    for s in SPREADS:
        g = np.random.default_rng(NO); o = {}
        for c in NUMS:
            col = colours(g, K[s].shape, c, 0.5); a, n = seen(K[s], col); o[f"{c}色"] = {"seen_of_kept_pct": band(a), "seen_stripes": band(n), "seen_of_1000_years_pct": r4(n.mean() / 10)}
            if s == 3.0: keep[c] = (col, a)
        o["neighbours"] = step(K[s]); o["kept_stripes"] = r4(K[s].sum(1).mean())
        o["how_often"] = {f"{y}年に1度": [band(seen(K[s], colours(rng(9, c, int(100 * p)), K[s].shape, c, p))[0]) for c in NUMS] for y, p in ((1, 1.0), (5, 0.2), (10, 0.1))}
        again = [[seen(k, colours(rng(i, c), k.shape, c, 0.5))[0].mean() for c in NUMS] for i, k in ((i, left(draw_z(rng(i)), s) > 0) for i in range(1, 6))]
        o["again_range"] = {f"{c}色": span([v[j] for v in again]) for j, c in enumerate(NUMS)}
        o["other_shapes"] = {a: {"seen_pct": [r4(seen(k, colours(rng(10 + j, c), k.shape, c, 0.5))[0].mean()) for c in NUMS], "neighbours": step(k)} for j, (a, k) in enumerate((a, left(draw_z(rng(10 + j), kind=b), s) > 0) for j, (a, b) in enumerate(KINDS.items()))}
        o["split_year"] = {q: [band(seen(k, colours(rng(21, q, c), k.shape, c, 0.5))[0]) for c in NUMS] for q, k in ((q, left_fine(rng(20, q), s, q, 1000) > 0) for q in (1, 2, 4))}
        res[f"{s:g}mm"] = o
        rows += [[f"{s:g}mm", "2年に1度（主な置き方）", c, *o[f"{c}色"]["seen_of_kept_pct"]] for c in NUMS]
        rows += [[f"{s:g}mm", y, c, *v] for y, w in o["how_often"].items() for c, v in zip(NUMS, w)]
        rows += [[f"{s:g}mm", "2年に1度・" + a, c, v, "", ""] for a, w in o["other_shapes"].items() for c, v in zip(NUMS, w["seen_pct"])]
        rows += [[f"{s:g}mm", f"2年に1度・1年を{q}回に分ける（1,000か所）", c, *v] for q, w in o["split_year"].items() for c, v in zip(NUMS, w)]
    none = {f"{c}色": {"counted_pct": band(seen(full, colours(rng(8, c), full.shape, c, 0.5))[0]), "formula_pct": r4(50 * (1 - 1 / c)), "formula_with_first_stripe_pct": r4(100 * (1 + 999 * 0.5 * (1 - 1 / c)) / 1000)} for c in NUMS}
    rows += [["1年も抜けない", "2年に1度", c, *none[f"{c}色"]["counted_pct"]] for c in NUMS]
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "sites": SITES, "years": YEARS, "by_spread": res, "no_missing_year": none},
              open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", ["ばらつき", "色の引き直しと場", "色の数", "見える縞÷残った縞（%）", "幅の下", "幅の上"], rows)
    write_csv(DATA / "how_often.csv", ["引き直し", "色の数", "ばらつき1.5mm（%）", "ばらつき3mm（%）", "ばらつき6mm（%）"],
              [[y, c, *(res[f"{s:g}mm"][f"{c}色"]["seen_of_kept_pct"][0] if y == "2年に1度" else res[f"{s:g}mm"]["how_often"][y][j][0] for s in SPREADS)] for y in ("1年に1度", "2年に1度", "5年に1度", "10年に1度") for j, c in enumerate(NUMS)])

    # 図1：平均に近い1か所。左が残った縞、右が見える縞
    t = left(z, 3.0); col, a = keep[3]; cnt = K[3.0].sum(1); fit = np.abs(cnt - cnt.mean()) / cnt.std() + np.abs(a - a.mean()) / a.std()
    M = 30; best = None
    for i in np.argsort(fit, kind="stable")[:40]:
        y = np.flatnonzero(t[i] > 0); y = y[(len(y) - M) // 2:][:M]; n = 1 + int((np.diff(col[i][y]) != 0).sum())
        if n == int(round_half_up(M * a.mean() / 100, 0)): best = (i, y, n); break
    i, y, n = best; h = t[i][y] / 1000; base = np.r_[0, np.cumsum(h)]; paint = [(GRAY, LIGHT, "white")[v] for v in col[i][y]]
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 6.4), sharey=True)
    axs[0].bar(np.zeros(M), h, 1, base[:-1], color=paint, edgecolor=INK, linewidth=0.9); axs[0].set_title(f"残った縞：{M}枚")
    cut = np.r_[0, np.flatnonzero(np.diff(col[i][y]) != 0) + 1, M]
    axs[1].bar(np.zeros(n), np.diff(base[cut]), 1, base[cut[:-1]], color=[paint[q] for q in cut[:-1]], edgecolor=INK, linewidth=0.9); axs[1].set_title(f"見える縞：{n}枚")
    for ax in axs: ax.set_xticks([]); ax.set_xlim(-0.6, 0.6); ax.spines["bottom"].set_visible(False)
    axs[0].set_ylim(0, base[-1]); axs[0].set_ylabel("範囲の下の端からの高さ（mm）")
    save(fig, f"a{NO}_one_place.png", SRC + "\nばらつき3mm・3色・2年に1度の引き直し。残った縞の数と見える割合が平均に近い1か所の、真ん中の30枚", y=0.06)

    # 図2：引き直しの間を動かす
    fig, ax = plt.subplots(figsize=(8, 4.6)); o = res["3mm"]; X = np.arange(4)
    for j, (c, m) in enumerate(zip(NUMS, ("o", "s", "^"))):
        v = [o["how_often"]["1年に1度"][j][0], o[f"{c}色"]["seen_of_kept_pct"][0], o["how_often"]["5年に1度"][j][0], o["how_often"]["10年に1度"][j][0]]
        ax.plot(X, v, color=BLUE, marker=m, ls=("-", "--", ":")[j], lw=2, ms=8, label=f"{c}色")
        for q in range(4): ax.text(q + (0.12 if j == 2 and q else 0), v[q] + (2.5 if j == 2 else -5.5 if j == 0 else (2 if q else -5.5)), f"{round_half_up(v[q], 1)}%", ha="center", fontsize=9) if j != 1 else None
    ax.set_xticks(X); ax.set_xticklabels(["毎年", "2年に1度\n（主な置き方）", "5年に1度", "10年に1度"]); ax.set_xlabel("色を引き直す間（平均）"); ax.set_ylim(0, 85); ax.set_xlim(-0.3, 3.3)
    ax.set_ylabel("見える縞÷残った縞（%）"); ax.legend(frameon=False); ax.set_title("色が続きやすいほど、見える縞は減る（ばらつき3mm）")
    save(fig, f"a{NO}_how_often.png", SRC + "。2,000か所の平均。数字は2色と4色。3色はその間", y=-0.07)

    # 図3：ばらつきと色の数
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); p = np.arange(3)
    sets = [("1年も抜けない", GRAY, [none[f"{c}色"]["counted_pct"][0] for c in NUMS])] + [(f"ばらつき{s:g}mm", COLOR[s], [res[f"{s:g}mm"][f"{c}色"]["seen_of_kept_pct"][0] for c in NUMS]) for s in SPREADS]
    for j, (name, cc, v) in enumerate(sets):
        ax.bar(p + (j - 1.5) * 0.21, v, 0.2, color=cc, label=name)
        for q in range(3): ax.text(q + (j - 1.5) * 0.21, v[q] + 0.8, f"{round_half_up(v[q], 1)}", ha="center", fontsize=9)
    ax.set_xticks(p); ax.set_xticklabels([f"{c}色" for c in NUMS]); ax.set_ylim(0, 70); ax.set_ylabel("見える縞÷残った縞（%）"); ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("ばらつきが大きい場ほど、残った縞のうち見える割合は高い"); save(fig, f"a{NO}_by_spread.png", SRC + "。色の引き直しは2年に1度")
    print(got == FIELD_EXPECTED, json.dumps([res, none], ensure_ascii=False))


if __name__ == "__main__":
    main()
