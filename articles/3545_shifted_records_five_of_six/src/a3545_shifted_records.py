"""3545 点の位置の記録がずれると、一直線に置いた6点が片側1の線に5点以上乗る割合は、ずれの大きさ1と2で何%に下がるのか？

まっすぐな線の上（長さ600）に置いた6点だけの図を10,000枚作り、点の位置の記録を縦・横それぞれ左右対称の山の形でずらす。
6点どうしの15本の線を全部引き、5点以上が乗る線が1本でもある図の割合を数える。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
import common as C
from common import (random_points, real_points, scan, far_from_lines, on_line, pairs, band, field_check, rounded, save, FIELD_EXPECTED,
                    FIELD_SEED, CHARTS, RES, DATA, BLUE, BROWN, INK, GRAY)

NO = 3545
REMAKE = [353701, 353702, 353703, 353704, 353705]
WIDTHS = (1., 2., 3., 5.)
SHIFTS = (0., .25, .5, 1., 1.5, 2., 3., 4.)
SRC = "出典：作成者が置いた架空の図（記事3545、乱数の種 3545・3537）"


def pct(v):
    """割合（%）と幅。幅が0を下回る・100を超えるときは0・100で止める"""
    m, a, b = band(v, 100); return [m, max(a, 0.), min(b, 100.)]


def gap(a, b):
    """別々の図どうしの割合の差（ポイント）と幅"""
    a, b = np.asarray(a, float) * 100, np.asarray(b, float) * 100; m = a.mean() - b.mean()
    h = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)); return [float(m), float(m - h), float(m + h)]


def points(v):
    """同じ番号の図どうしの差（ポイント）と幅"""
    return list(band(v, 100))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def three(name, v):
    return {name: v[0], name + "_low": v[1], name + "_high": v[2]}


def shifts(no):
    return np.random.default_rng([no, 2]).standard_normal((CHARTS, 6, 2))


def top_of(p, widths=(1.,)):
    return scan(p, widths, want3=False)[1]


def label(v):
    """図に書く数。小数1桁。ちょうど100は「100」、四捨五入で100.0になる100未満の値だけ小数2桁"""
    if v == 100: return "100"
    return "%.2f" % C.round_half_up(v, 2) if v < 100 and C.round_half_up(v, 1) == 100 else "%.1f" % C.round_half_up(v, 1)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    real, e = real_points([NO, 1]), shifts(NO)
    tops = {sd: top_of(real + sd * e, WIDTHS) for sd in SHIFTS}

    # ---- ずれの大きさごと（片側1） ----
    rows = []
    for sd in SHIFTS:
        t = tops[sd][:, 0]
        rows.append({"shift": sd, **three("five_or_more_pct", pct(t >= 5)), **three("all_six_pct", pct(t >= 6)), **three("four_or_more_pct", pct(t >= 4)), "mean_top": float(t.mean())})
    write_csv(RES / "by_shift.csv", rows)
    out["main"] = {"shift1": pct(tops[1.][:, 0] >= 5), "shift2": pct(tops[2.][:, 0] >= 5), "drop_0_to_1": 100 - pct(tops[1.][:, 0] >= 5)[0],
                   "drop_1_to_2": points((tops[1.][:, 0] >= 5) * 1. - (tops[2.][:, 0] >= 5)), "all_six_shift1": pct(tops[1.][:, 0] >= 6), "all_six_shift2": pct(tops[2.][:, 0] >= 6)}
    out["top_counts"] = {str(sd): [int((tops[sd][:, 0] == k).sum()) for k in range(2, 7)] for sd in SHIFTS}

    # ---- 幅を広げたとき：本物の6点と、本物のない50個・100個の図 ----
    far = {50: top_of(random_points(), WIDTHS), 100: top_of(random_points(n=100, charts=3000), WIDTHS)}
    w_rows = []
    for q, w in enumerate(WIDTHS):
        w_rows.append({"width": w, **three("real_shift1", pct(tops[1.][:, q] >= 5)), **three("real_shift2", pct(tops[2.][:, q] >= 5)), **three("random50", pct(far[50][:, q] >= 5)),
                       **three("random100", pct(far[100][:, q] >= 5)), **three("shift2_minus_random50", gap(tops[2.][:, q] >= 5, far[50][:, q] >= 5))})
    write_csv(RES / "by_width.csv", w_rows)

    # ---- 線の長さ・ずれの形を変えたとき ----
    v_rows = []
    for L in (20., 50., 100., 300., 600., 900.):
        r = real if L == 600 else real_points([NO, 3, int(L)], length=L); a, b = [top_of(r + sd * e)[:, 0] >= 5 for sd in (1., 2.)]
        v_rows.append({"setting": "length_%d" % L, **three("shift1", pct(a)), **three("shift2", pct(b))})
    v = np.random.default_rng([NO, 4]).uniform(-1, 1, (CHARTS, 6, 2)); a, b = [top_of(real + z * v)[:, 0] >= 5 for z in (1., 2.)]
    v_rows.append({"setting": "even_shift", **three("shift1", pct(a)), **three("shift2", pct(b))})
    # 縦・横の標準偏差を同じ1・2にそろえた、どこも同じ出やすさのずれ（±√3・±2√3）
    a, b = [top_of(real + z * np.sqrt(3) * v)[:, 0] >= 5 for z in (1., 2.)]
    v_rows.append({"setting": "even_shift_same_sd", **three("shift1", pct(a)), **three("shift2", pct(b))})
    write_csv(RES / "variants.csv", v_rows)

    # ---- 作り直し5通り ----
    m_rows = []
    for s in REMAKE:
        r, z = real_points([s, 1]), shifts(s); a, b = [top_of(r + sd * z)[:, 0] for sd in (1., 2.)]
        m_rows.append({"seed": s, "shift1": float((a >= 5).mean() * 100), "shift2": float((b >= 5).mean() * 100), "all_six_shift1": float((a >= 6).mean() * 100), "all_six_shift2": float((b >= 6).mean() * 100)})
    write_csv(RES / "remake.csv", m_rows)
    out["remake_range"] = {k: [min(x[k] for x in m_rows), max(x[k] for x in m_rows)] for k in m_rows[0] if k != "seed"}

    # ---- numpy の版との照らし合わせ ----
    x = (real + e)[:200]; y = random_points(charts=20)
    out["plain_check"] = {"six_point_charts": 200, "random50_charts": 20,
                          "same": bool(np.array_equal(scan(x, WIDTHS, False)[1], scan(x, WIDTHS, False, plain=True)[1]) and np.array_equal(scan(y, WIDTHS, False)[1], scan(y, WIDTHS, False, plain=True)[1]))}

    # ---- 図1：1枚目の6点の、いちばん多く乗る線からの離れ ----
    fig, ax = plt.subplots(3, 1, figsize=(8.6, 6.6), sharex=True, sharey=True); d_rows = []
    i, j = pairs(6)
    for z, sd in zip(ax, (0., 1., 2.)):
        p = real[0] + sd * e[0]; n = on_line(p); b = int(n.argmax()); u = p[j[b]] - p[i[b]]; u = u / np.hypot(*u); d = p - p[i[b]]
        along = d @ u; off = u[0] * d[:, 1] - u[1] * d[:, 0]; off[[i[b], j[b]]] = 0; along = along - along.min(); on = np.abs(off) <= 1
        z.axhline(0, color=INK, lw=1, label="線（2つの点を通る）"); [z.axhline(q, color=INK, lw=.9, ls=":", label="幅の端（片側1）" if q > 0 else None) for q in (-1, 1)]
        z.scatter(along[on], off[on], s=85, color=BROWN, edgecolor=INK, lw=1.6, zorder=3, clip_on=False, label="線に乗る点"); z.scatter(along[~on], off[~on], s=60, color=BROWN, zorder=3, clip_on=False, label="線に乗らない点" if not on.all() else None)
        z.set_ylim(-6, 6); z.set_title(("ずれなし" if sd == 0 else "ずれの大きさ%d" % sd) + "：%d点が乗る" % on.sum(), fontsize=11.5, loc="left")
        d_rows += [{"shift": sd, "point": q + 1, "along": float(along[q]), "off": float(off[q]), "on_line": int(on[q])} for q in range(6)]
    ax[1].set_ylabel("線からの離れ"); ax[2].set_xlabel("線に沿った位置"); h, l = {}, []
    for z in ax:
        for a, b in zip(*z.get_legend_handles_labels()): h.setdefault(b, a)
    fig.legend(h.values(), h.keys(), loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .95))
    fig.suptitle("同じ6点の記録がずれたとき（1枚目。縦は横より大きく引き伸ばした）", fontsize=13, y=.99); fig.subplots_adjust(top=.855, hspace=.42)
    save(fig, "a3545_six_points.png", SRC, y=.02); write_csv(DATA / "chart1_offsets.csv", d_rows)

    # ---- 図2：ずれの大きさごと ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.arange(len(rows))
    for o, k, nm, ht in ((-.2, "five_or_more_pct", "5点以上が乗る", None), (.2, "all_six_pct", "6点とも乗る", "//")):
        v = np.array([r[k] for r in rows]); er = [v - [r[k + "_low"] for r in rows], np.array([r[k + "_high"] for r in rows]) - v]
        ax.bar(x + o, v, .38, color=BROWN if ht is None else "white", edgecolor=BROWN, hatch=ht, label=nm); ax.errorbar(x + o, v, er, fmt="none", ecolor=INK, lw=1.2)
        for a, b in zip(x + o, v): ax.text(a, b + 2, label(b), ha="center", fontsize=8.5)
    ax.set_xticks(x, ["なし"] + ["%g" % r["shift"] for r in rows[1:]]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("ずれの大きさ（縦・横それぞれの標準偏差）"); ax.set_ylabel("図の割合（%）")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("一直線に置いた6点が、片側1の線に乗る図の割合（10,000枚ずつ）", loc="left"); save(fig, "a3545_by_shift.png", SRC)

    # ---- 図3：幅を広げたときの引きかえ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.arange(len(w_rows))
    for o, k, nm, c in ((-.2, "real_shift2", "ずれ2の本物の6点だけの図", BROWN), (.2, "random50", "本物のない、でたらめな50個の図", BLUE)):
        v = np.array([r[k] for r in w_rows]); er = [v - [r[k + "_low"] for r in w_rows], np.array([r[k + "_high"] for r in w_rows]) - v]
        ax.bar(x + o, v, .38, color=c, label=nm); ax.errorbar(x + o, v, er, fmt="none", ecolor=INK, lw=1.2)
        for a, b in zip(x + o, v): ax.text(a, b + 2, label(b), ha="center", fontsize=9)
    ax.set_xticks(x, ["片側%g" % r["width"] for r in w_rows]); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("線の幅"); ax.set_ylabel("5点以上が乗る線のある図の割合（%）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("幅を広げると、本物も、偶然の線も見つかる（10,000枚ずつ）", loc="left"); save(fig, "a3545_wider_line.png", SRC)

    (RES / "a3545_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("main", "remake_range", "plain_check", "top_counts")}, ensure_ascii=False, indent=1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
