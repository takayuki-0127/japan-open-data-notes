"""3547 100個の点のうち先に決めた10個のどれかを通る線だけを調べると、5点以上が乗る線の見つかる図は、全部の線を調べたときより何ポイント減るのか？

線に乗る点に、先に決めた点が1つでも入る線だけを残し、5点以上が乗る線が1本でもある図の割合を、全部の線を調べたときと比べる。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
import common as C
from common import (random_points, on_line, far_from_lines, distinct_lines, pairs, band, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    CHARTS, SIDE, WIDTH, RES, DATA, BLUE, INK, GRAY)

NO = 3547
REMAKE = [353701, 353702, 353703, 353704, 353705]
NAMED = (1, 5, 10, 20, 50)
SRC = "出典：作成者が置いた架空の図（記事3547、乱数の種 3537）"


def pct(v):
    """割合（%）と幅。幅が0を下回る・100を超えるときは0・100で止める"""
    m, a, b = band(v, 100); return [m, max(a, 0.), min(b, 100.)]


def points(v):
    """同じ番号の図どうしの差（ポイント）と幅"""
    return list(band(v, 100))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def three(name, v):
    return {name: v[0], name + "_low": v[1], name + "_high": v[2]}


def look(P, full=False):
    """図ごとに、4・5・6点以上の線があるか（all）と、先に決めた点を通る線だけならあるか（part［図×決めた数×3］）。
    full なら、真ん中・外寄りの10個を決めたとき、10個を片方の点に使う線だけのとき、線に乗る点の数、違う線の本数も返す"""
    n = P.shape[1]; i, j = pairs(n); c = len(P); a = np.zeros((c, 3), bool); part = np.zeros((c, len(NAMED), 3), bool); ex = {k: np.zeros(c) for k in ("middle", "outer", "through_pair", "union", "lines", "lines_named")}
    for q, p in enumerate(P):
        m = on_line(p); at = np.nonzero(m >= 4)[0]; h = far_from_lines(p, at) <= WIDTH; m = m[at]
        for z, k in enumerate((4, 5, 6)):
            x = h[m >= k]; a[q, z] = len(x) > 0; part[q, :, z] = [x[:, :t].any() for t in NAMED]
        if full:
            x = h[m >= 5]; r = np.argsort(np.abs(p - SIDE / 2).max(1), kind="stable")
            ex["middle"][q] = x[:, r[:10]].any(); ex["outer"][q] = x[:, r[-10:]].any(); ex["through_pair"][q] = (i[at[m >= 5]] < 10).any(); ex["union"][q] = x.any(0).sum()
            if len(x): l, _ = distinct_lines(p, 5); ex["lines"][q] = len(l); ex["lines_named"][q] = l[:, :10].any(1).sum()
    return a, part, ex


def compare(a, b):
    a, b = a * 1., b * 1.; return {**three("all_pct", pct(a)), **three("named_pct", pct(b)), **three("less_points", points(a - b)), "kept_of_all_pct": float(100 * b.sum() / a.sum())}


def label(v):
    """図に書く数。小数1桁。四捨五入で100.0になる100未満の値だけ小数2桁"""
    return "%.2f" % C.round_half_up(v, 2) if v < 100 and C.round_half_up(v, 1) == 100 else "%.1f" % C.round_half_up(v, 1)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = random_points(n=100); a, part, ex = look(P, True); ten = NAMED.index(10)
    out["main"] = compare(a[:, 1], part[:, ten, 1])
    out["pairs"] = {"all": 4950, "using_named_ten": int((pairs(100)[0] < 10).sum())}
    # 点の番号は場所と関わりがないので、先の10個の決め方を全部ならした値は、5点以上の線に乗る点の数 u だけで決まる
    u = ex["union"].astype(int); miss = np.array([math.comb(100 - k, 10) / math.comb(100, 10) for k in range(101)]); out["averaged_over_all_choices"] = {**three("named_pct", pct(1 - miss[u])), "less_points": float(100 * (a[:, 1].mean() - (1 - miss[u]).mean())), "mean_points_on_lines_when_any": float(u[u > 0].mean())}
    out["one_line_of_five_pct"] = 100 * (1 - miss[5])
    out["lines"] = {**three("five_lines", band(ex["lines"])), **three("five_lines_named", band(ex["lines_named"])), "share_pct": float(100 * ex["lines_named"].sum() / ex["lines"].sum()), "lines_when_any": float(ex["lines"][a[:, 1]].mean()),
                    "by_lines": [{"lines": k, "charts": int((ex["lines"] == k).sum()), "still_found_pct": float(100 * part[ex["lines"] == k, ten, 1].mean())} for k in range(1, 6)]}
    out["other_ways"] = {k: compare(a[:, 1], ex[k]) for k in ("middle", "outer", "through_pair")}

    rows = [{"named": t, "at_least": k, **compare(a[:, z], part[:, y, z])} for z, k in enumerate((4, 5, 6)) for y, t in enumerate(NAMED)]
    write_csv(RES / "by_named.csv", rows)
    v_rows = []
    for n, c in ((50, CHARTS), (70, 5000), (200, 1000)):
        x, y, _ = look(random_points(n=n, charts=c)); v_rows += [{"points": n, "charts": c, "at_least": k, **compare(x[:, z], y[:, ten, z])} for z, k in enumerate((4, 5, 6))]
    v_rows += [{"points": 100, "charts": CHARTS, "at_least": k, **compare(a[:, z], part[:, ten, z])} for z, k in enumerate((4, 5, 6))]
    v_rows.sort(key=lambda r: (r["points"], r["at_least"])); write_csv(RES / "by_points.csv", v_rows)

    m_rows = []
    for s in REMAKE:
        x, y, _ = look(random_points(s, 100)); m_rows.append({"seed": s, "all_pct": float(100 * x[:, 1].mean()), "named_pct": float(100 * y[:, ten, 1].mean()), "less_points": float(100 * (x[:, 1].mean() - y[:, ten, 1].mean()))})
    write_csv(RES / "remake.csv", m_rows); out["remake_range"] = {k: [min(x[k] for x in m_rows), max(x[k] for x in m_rows)] for k in m_rows[0] if k != "seed"}

    # ---- numpy の版との照らし合わせ ----
    keep = C._LIB; C._LIB = False; x, y, _ = look(P[:100]); C._LIB = keep; out["plain_check"] = {"charts": 100, "same": bool(np.array_equal(x, a[:100]) and np.array_equal(y, part[:100]))}

    # ---- 図1：1つの図で、全部の線と、先の10個を通る線（どちらもある始めの1枚） ----
    c = int(np.nonzero((ex["lines_named"] >= 1) & (ex["lines"] > ex["lines_named"]))[0][0]); out["sample"] = {"chart": c + 1, "lines": int(ex["lines"][c]), "lines_named": int(ex["lines_named"][c])}
    p = P[c]; l, at = distinct_lines(p, 5); i, j = pairs(100); fig, ax = plt.subplots(1, 2, figsize=(10.4, 5.4))
    for z, only in zip(ax, (False, True)):
        on = np.zeros(100, bool); first = True
        for g, b in zip(l, at):
            if only and not g[:10].any(): continue
            w = p[j[b]] - p[i[b]]; z.plot(*(p[i[b]][:, None] + w[:, None] * np.array([-50, 50])), color=INK, lw=.9, label="5点以上が乗る線" if first else None); on |= g; first = False
        t = np.arange(100) < 10
        z.scatter(*p[~t].T, s=22, color=BLUE, label="点"); z.scatter(*p[t].T, s=46, facecolor="white", edgecolor=BLUE, lw=1.8, zorder=3, label="先に決めた10個")
        z.scatter(*p[on].T, s=95, facecolor="none", edgecolor=INK, lw=1, zorder=4, label="線に乗る点")
        z.set_xlim(0, 1000); z.set_ylim(0, 1000); z.set_aspect("equal"); [s.set_visible(True) for s in z.spines.values()]
        z.set_title("先に決めた10個を通る線だけ：%d本" % ex["lines_named"][c] if only else "全部の線を調べる：%d本" % len(l), fontsize=11.5, loc="left")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, -.01)); fig.suptitle("100個の点の図で、5点以上が乗る線（%d枚目。幅は片側1）" % (c + 1), fontsize=13)
    save(fig, "a3547_sample.png", SRC, y=-.03); write_csv(DATA / "sample_points.csv", [{"point": k + 1, "x": float(p[k, 0]), "y": float(p[k, 1]), "named_first": int(k < 10), "on_five_line": int(l[:, k].any())} for k in range(100)])

    # ---- 図2：先に決める数 ----
    five = [r for r in rows if r["at_least"] == 5]; fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.arange(6)
    v = np.array([r["named_pct"] for r in five] + [five[0]["all_pct"]]); lo = np.array([r["named_pct_low"] for r in five] + [five[0]["all_pct_low"]]); hi = np.array([r["named_pct_high"] for r in five] + [five[0]["all_pct_high"]])
    ax.bar(x[:5], v[:5], .6, facecolor="white", edgecolor=BLUE, lw=2, label="先に決めた点を通る線だけ"); ax.bar(x[5:], v[5:], .6, color=BLUE, label="全部の線を調べる"); ax.errorbar(x, v, [v - lo, hi - v], fmt="none", ecolor=INK, lw=1.2)
    for a_, b in zip(x, v): ax.text(a_, b + 2.2, "%.2f" % C.round_half_up(b, 2), ha="center", fontsize=10)
    ax.set_xticks(x, ["%d個" % t for t in NAMED] + ["全部"]); ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("先に決めた点の数（100個のうち）"); ax.set_ylabel("5点以上が乗る線の見つかる図の割合（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("先に決める点が多いほど、偶然の線は残る（100個・10,000枚）", loc="left"); save(fig, "a3547_by_named.png", SRC)

    # ---- 図3：点の数と、線に求める点の数 ----
    pick = [r for r in v_rows if (r["points"], r["at_least"]) in ((50, 5), (100, 4), (100, 5), (100, 6), (200, 5))]; pick.sort(key=lambda r: (r["points"], r["at_least"])); fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.arange(len(pick))
    for o, k, nm, kw in ((-.2, "all_pct", "全部の線を調べる", {"color": BLUE}), (.2, "named_pct", "先に決めた10個を通る線だけ", {"facecolor": "white", "edgecolor": BLUE, "lw": 2})):
        v = np.array([r[k] for r in pick]); ax.bar(x + o, v, .37, label=nm, **kw); ax.errorbar(x + o, v, [v - [r[k + "_low"] for r in pick], np.array([r[k + "_high"] for r in pick]) - v], fmt="none", ecolor=INK, lw=1.2)
        for a_, b in zip(x + o, v): ax.text(a_, b + 2, label(b), ha="center", fontsize=9)
    ax.set_xticks(x, ["%d個の図\n%d点以上の線" % (r["points"], r["at_least"]) for r in pick]); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("線の見つかる図の割合（%）"); ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title("絞っても減らない組み合わせがある（200個は1,000枚、ほかは10,000枚）", loc="left"); save(fig, "a3547_when_it_stays.png", SRC)

    (RES / "a3547_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k != "field_check"}, ensure_ascii=False), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
