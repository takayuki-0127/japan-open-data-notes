"""3546 点の数と広さが同じ50個でも、縦横が4対1の細長い図では、正方形の図より、3点の並びは何倍になり、5点以上が乗る線のある図は何倍になるのか？

同じ点を、広さを変えずに横2倍・縦2分の1に伸ばし（2,000×500）、線の幅は片側1のまま、3点の並びと、5点以上が乗る線のある図を数える。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
import common as C
from common import (random_points, scan, spans, distinct_lines, triple_formula, band, ratio_band, field_check, rounded, save, FIELD_EXPECTED,
                    FIELD_SEED, CHARTS, SIDE, RES, DATA, BLUE, PURPLE, INK, GRAY)

NO = 3546
REMAKE = [353701, 353702, 353703, 353704, 353705]
SRC = "出典：作成者が置いた架空の図（記事3546、乱数の種 3537）"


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


def rect(p, k):
    """正方形の図を、広さを変えずに k 対1 へ伸ばす"""
    return p * np.array([np.sqrt(k), 1 / np.sqrt(k)])


def compare(sq, lo, k, w=1.):
    """正方形 sq と細長い図 lo（どちらも scan の返り値の1つの幅の列）で、k 点以上が乗る図を比べる"""
    a, b = (sq[1] >= k) * 1., (lo[1] >= k) * 1.
    return {**three("square_pct", pct(a)), **three("long_pct", pct(b)), **three("times", ratio_band(b, a) if a.any() else (float("nan"),) * 3), **three("up_points", points(b - a))}


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    p = random_points(); ws = (.5, 1., 2., 3.); sq = scan(p, ws); col = lambda r, q: (r[0][:, q], r[1][:, q]); base = col(sq, 1)

    # ---- 縦横の比ごと ----
    rows, keep = [], {}
    for k in (2, 4, 9, 16):
        q = rect(p, k); r = scan(q, ws if k == 4 else (1.,)); x = col(r, 1 if k == 4 else 0); keep[k] = r
        far = float(np.mean([spans(v).mean() for v in q[:3000]]))
        rows.append({"ratio": k, "width": np.sqrt(k) * SIDE, "height": SIDE / np.sqrt(k), "mean_far": far, "triples_formula": triple_formula(50, mean_far=far), "triples_formula_times": triple_formula(50, mean_far=far) / triple_formula(50),
                     **three("triples", band(x[0])), **three("triples_times", ratio_band(x[0], base[0])), **{"four_" + a: b for a, b in compare(base, x, 4).items()}, **{"five_" + a: b for a, b in compare(base, x, 5).items()}, **{"six_" + a: b for a, b in compare(base, x, 6).items()}})
    write_csv(RES / "by_ratio.csv", rows); m = rows[1]; lo = col(keep[4], 1)
    f0, f1 = base[1] >= 5, lo[1] >= 5
    out["main"] = {"square_triples": list(band(base[0])), "long_triples": list(band(lo[0])), "triples_times": list(ratio_band(lo[0], base[0])), "formula_square": triple_formula(50), "formula_long": m["triples_formula"], "formula_times": m["triples_formula_times"],
                   "square_five_pct": pct(f0), "long_five_pct": pct(f1), "five_times": list(ratio_band(f1, f0)), "five_up_points": points(f1 * 1. - f0)}
    # 同じ番号の図どうしで見たとき
    out["same_chart"] = {"fewer_triples_pct": pct(lo[0] < base[0]), "same_triples_pct": pct(lo[0] == base[0]), "more_triples_pct": pct(lo[0] > base[0]), "five_in_both": int((f0 & f1).sum()), "five_only_square": int((f0 & ~f1).sum()), "five_only_long": int((~f0 & f1).sum()), "five_in_neither": int((~f0 & ~f1).sum()),
                         "five_lost_of_square_pct": pct(~f1[f0])}

    # ---- 幅・点の数を変える（4対1） ----
    v_rows = []
    def add(name, n, w, c, a, b):
        v_rows.append({"setting": name, "points": n, "width": w, "charts": c, **three("triples_times", ratio_band(b[0], a[0])), **{"five_" + x: y for x, y in compare(a, b, 5).items()}, **{"six_" + x: y for x, y in compare(a, b, 6).items()}})
    for q, w in enumerate(ws): add("width_%g" % w, 50, w, CHARTS, col(sq, q), col(keep[4], q))
    for n, c in ((30, CHARTS), (70, 5000), (100, 3000)):
        z = random_points(n=n, charts=c); add("points_%d" % n, n, 1., c, col(scan(z), 0), col(scan(rect(z, 4)), 0))
    write_csv(RES / "variants.csv", v_rows)

    # ---- 作り直し5通り ----
    m_rows = []
    for s in REMAKE:
        z = random_points(s); a, b = col(scan(z), 0), col(scan(rect(z, 4)), 0); x, y = a[1] >= 5, b[1] >= 5
        m_rows.append({"seed": s, "triples_times": float(b[0].mean() / a[0].mean()), "square_five_pct": float(x.mean() * 100), "long_five_pct": float(y.mean() * 100), "five_times": float(y.mean() / x.mean()), "five_up_points": float((y.mean() - x.mean()) * 100)})
    write_csv(RES / "remake.csv", m_rows); out["remake_range"] = {k: [min(x[k] for x in m_rows), max(x[k] for x in m_rows)] for k in m_rows[0] if k != "seed"}

    # ---- numpy の版との照らし合わせ ----
    z = rect(p[:20], 4); a, b = scan(z), scan(z, plain=True); out["plain_check"] = {"charts": 20, "same": bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))}

    # ---- 図1：同じ点を伸ばす（細長い図だけに5点以上の線が出た、始めの1枚） ----
    c = int(np.nonzero(~f0 & f1)[0][0]); out["sample_chart"] = c + 1; d_rows = []
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1, 2]})
    for z, q, color, nm in ((ax[0], p[c], BLUE, "正方形（1,000×1,000）"), (ax[1], rect(p[c], 4), PURPLE, "4対1（2,000×500）")):
        w, h = (1000, 1000) if color == BLUE else (2000, 500); on = np.zeros(50, bool)
        l, at = distinct_lines(q, 5); i, j = C.pairs(50)
        for g, b in zip(l, at):
            u = q[j[b]] - q[i[b]]; z.plot(*(q[i[b]][:, None] + u[:, None] * np.array([-50, 50])), color=INK, lw=.9, label="5点以上が乗る線"); on |= g
        z.scatter(*q[~on].T, s=22, color=color, label="点"); 
        if on.any(): z.scatter(*q[on].T, s=34, color=color, edgecolor=INK, lw=1.3, zorder=3, label="線に乗る点")
        z.set_xlim(0, w); z.set_ylim(0, h); z.set_aspect("equal"); [s.set_visible(True) for s in z.spines.values()]
        z.set_title(nm + "\n3点の並び%d本、いちばん多い線に%d点" % ((base if color == BLUE else lo)[0][c], (base if color == BLUE else lo)[1][c]), fontsize=11, loc="left"); z.legend(loc="upper center", bbox_to_anchor=(.5, -.09 if color == BLUE else -.18), ncol=3, frameon=False, fontsize=9)
        d_rows += [{"shape": "square" if color == BLUE else "long", "point": k + 1, "x": float(q[k, 0]), "y": float(q[k, 1]), "on_five_line": int(on[k])} for k in range(50)]
    fig.suptitle("同じ50個の点を、広さを変えずに細長くする（%d枚目。幅は片側1）" % (c + 1), fontsize=13); fig.subplots_adjust(wspace=.12, top=.83); save(fig, "a3546_same_points.png", SRC, y=-.06); write_csv(DATA / "sample_points.csv", d_rows)

    # ---- 図2：比ごとの倍率 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.arange(4)
    for o, k, nm, ht in ((-.2, "triples_times", "3点の並びの本数", None), (.2, "five_times", "5点以上が乗る線のある図", "//")):
        v = np.array([r[k] for r in rows]); er = [v - [r[k + "_low"] for r in rows], np.array([r[k + "_high"] for r in rows]) - v]
        ax.bar(x + o, v, .38, color=PURPLE if ht is None else "white", edgecolor=PURPLE, hatch=ht, label=nm); ax.errorbar(x + o, v, er, fmt="none", ecolor=INK, lw=1.2)
        for a, b, e in zip(x + o, v, er[1]): ax.text(a, b + e + .32, "%.2f" % C.round_half_up(b, 2), ha="center", fontsize=9.5)
    ax.scatter(x - .2, [r["triples_formula_times"] for r in rows], marker="D", s=30, color=GRAY, edgecolor=INK, lw=.6, zorder=4, label="3点の並びの式の値")
    ax.axhline(1, color=INK, lw=1, ls=":", label="正方形と同じ（1倍）"); ax.set_xticks(x, ["%d対1" % r["ratio"] for r in rows]); ax.set_ylim(0, 14); ax.set_xlabel("横と縦の比（広さは同じ）"); ax.set_ylabel("正方形の図の何倍か"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("細長くすると、5点以上の図のほうが大きく増える（50個・10,000枚）", loc="left"); save(fig, "a3546_by_ratio.png", SRC)

    # ---- 図3：点の数で変わる ----
    pick = [r for r in v_rows if r["setting"] in ("points_30", "width_1", "points_70", "points_100")]; pick.sort(key=lambda r: r["points"])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for o, k, nm, color in ((-.2, "five_square_pct", "正方形", BLUE), (.2, "five_long_pct", "4対1", PURPLE)):
        v = np.array([r[k] for r in pick]); er = [v - [r[k + "_low"] for r in pick], np.array([r[k + "_high"] for r in pick]) - v]
        ax.bar(x + o, v, .38, color=color, label=nm); ax.errorbar(x + o, v, er, fmt="none", ecolor=INK, lw=1.2)
        for a, b, e in zip(x + o, v, er[1]): ax.text(a, b + e + 1.5, "%.1f" % C.round_half_up(b, 1), ha="center", fontsize=9.5)
    for a, r in zip(x, pick): ax.text(a, 113, "%.2f倍" % C.round_half_up(r["five_times"], 2), ha="center", fontsize=11)
    ax.set_xticks(x, ["%d個" % r["points"] for r in pick]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("点の数"); ax.set_ylabel("5点以上が乗る線のある図の割合（%）"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, .9))
    ax.set_title("点が多い図ほど、正方形との倍率は小さい（幅は片側1）", loc="left"); save(fig, "a3546_by_points.png", SRC)
    write_csv(DATA / "triples_per_chart.csv", [{"chart": k + 1, "square_triples": int(base[0][k]), "long_triples": int(lo[0][k]), "square_top": int(base[1][k]), "long_top": int(lo[1][k])} for k in range(1000)])

    (RES / "a3546_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k != "field_check"}, ensure_ascii=False), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
