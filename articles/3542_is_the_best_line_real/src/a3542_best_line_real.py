"""3542 本物の並び6点を足した図で、いちばん多く点が乗る線は本物か（一直線に並ぶ点）

共通の場（場の種3537）のでたらめな点に、まっすぐな線の上の6点を足し、いちばん多く点が乗る線を1本選んで、それが本物だった割合を数える。
"""
import json, time
import common
from common import *

REMAKE = [353701, 353702, 353703, 353704, 353705]      # 場を作り直す種


def wcsv(path, rows):
    """辞書の並びを csv に書く。3つ組の値（値・幅の下・幅の上）は _low・_high の列に分ける"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, tuple): d[k], d[k + "_low"], d[k + "_high"] = v
            else: d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in d.values()) + "\n")


def spread(rows, key):
    """作り直しの、いちばん小さい値と大きい値"""
    v = [r[key][0] if isinstance(r[key], tuple) else r[key] for r in rows]; return [float(min(v)), float(max(v))]


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def lab(v, nd):
    """図の数字：計算の端数を落としてから四捨五入する"""
    return f"{round_half_up(round(float(v), 10), nd):,.{nd}f}"


def err(ts):
    """平均からの、幅の下と上の長さ"""
    return [[t[0] - t[1] for t in ts], [t[2] - t[0] for t in ts]]


def both_ways(job):
    """C で数えたときと、numpy の版だけで数えたときの答えが同じか"""
    a = job(); keep, common._LIB = common._LIB, False
    b = job(); common._LIB = keep
    return bool(all(np.array_equal(x, y) for x, y in zip(a, b)))


def draw_line(ax, p, a, b, **kw):
    """点 a と b を通る線を、図の端から端まで引く"""
    v = p[b] - p[a]; v = v / np.hypot(*v); q = np.stack([p[a] - 2000 * v, p[a] + 2000 * v]); ax.plot(q[:, 0], q[:, 1], color=INK, lw=.8, **kw)


def chart_axes(ax, title):
    ax.set_xlim(0, SIDE); ax.set_ylim(0, SIDE); ax.set_aspect("equal"); ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000])
    ax.set_title(title, fontsize=10.5)
    for s in ("top", "right"): ax.spines[s].set_visible(True)


SRC = "出典：作成者が置いた架空の図（乱数の種 3537、本物の並びは 3542）"


def top_is_real(rnd, real, w, g, need=4):
    """本物の並びを足した図で、いちばん多く乗る線が本物か（同点の違う線があれば、その中からでたらめに1本）。
    返り値：選んだ線が本物か、同点の中に本物があるか、同点の違う線の数、その線の点の数［どれも図ごと］"""
    k = real.shape[1]; c = len(rnd); hit, tied, lines, top = np.zeros((4, c)); u = g.random(c)
    for q in range(c):
        p = np.concatenate([real[q], rnd[q]]); n = on_line(p, w); m = n.max(); good = groups(far_from_lines(p, np.nonzero(n == m)[0]) <= w)[:, :k].sum(1) >= need
        hit[q] = good[int(u[q] * len(good))]; tied[q] = good.any(); lines[q] = len(good); top[q] = m
    return hit, tied, lines, top


def groups(m):
    """乗る点の印［線×点］から、同じ顔ぶれを1本にまとめる（始めに出た順）"""
    _, first = np.unique(np.packbits(m, axis=1), axis=0, return_index=True); return m[np.sort(first)]


def main():
    t0 = time.process_time(); out = start(); no = 3542; ns = ((50, CHARTS), (100, CHARTS), (200, CHARTS_200)); keep = {}
    real = real_points([no, 1]); rows = []
    for n, c in ns:
        g = np.random.default_rng([no, 2, n])
        for w in ((1., 2., 5.) if n < 200 else (1., 2.)):
            x = top_is_real(random_points(n=n, charts=c), real[:c], w, g); keep[n, w] = x
            rows.append({"points": n, "width": w, "charts": c, "real_pct": band(x[0], 100), "real_in_ties_pct": band(x[1], 100), "tied_lines": band(x[2]), "top": band(x[3])})
    out["main"] = {str(r["points"]): r for r in rows if r["width"] == 1}; out["by_width"] = rows; wcsv(RES / "by_width.csv", rows)
    out["down_pt"] = {}
    for a, b in ((50, 100), (100, 200)):
        c = len(keep[b, 1.][0]); out["down_pt"][f"{a}_{b}"] = band(keep[a, 1.][0][:c] - keep[b, 1.][0], 100)
    # 200個の図：同点の線の数と、いちばん多く乗る線の点の数の内わけ
    x = keep[200, 1.]; out["inside200"] = {"one_line_pct": band(x[2] == 1, 100), "real_when_one_line_pct": float(100 * x[0][x[2] == 1].mean()),
        "by_top": [{"top": int(k), "charts": int((x[3] == k).sum()), "real_pct": float(100 * x[0][x[3] == k].mean())} for k in np.unique(x[3])]}
    wcsv(RES / "inside200.csv", out["inside200"]["by_top"])
    # 本物の点の数、本物の点のずれ、本物と呼ぶ決まり
    small = ((50, 2000), (100, 2000), (200, 1000)); rows = []
    for k in (5, 7):
        for n, c in small: rows.append({"change": "real_points", "value": k, "points": n, "charts": c, "real_pct": band(top_is_real(random_points(n=n, charts=c), real_points([no, 3, k], k)[:c], 1., np.random.default_rng([no, 4, k, n]))[0], 100)})
    e = np.random.default_rng([no, 5]).standard_normal((CHARTS, 6, 2))
    for sd in (.5, 1., 2.):
        for n, c in small: rows.append({"change": "shift", "value": sd, "points": n, "charts": c, "real_pct": band(top_is_real(random_points(n=n, charts=c), real[:c] + sd * e[:c], 1., np.random.default_rng([no, 6, n]))[0], 100)})
    for need in (3, 5): rows.append({"change": "need", "value": need, "points": 200, "charts": 1000, "real_pct": band(top_is_real(random_points(n=200, charts=1000), real[:1000], 1., np.random.default_rng([no, 2, 200]), need)[0], 100)})
    out["variants"] = rows; wcsv(RES / "variants.csv", rows)
    # 作り直し
    re = [{"seed": s, "points": n, "charts": c, "real_pct": band(top_is_real(random_points(s, n, c), real_points([s, 1])[:c], 1., np.random.default_rng([s, 2, n]))[0], 100)} for s in REMAKE for n, c in ns]
    wcsv(RES / "remake.csv", re); out["remake_range"] = {str(n): spread([r for r in re if r["points"] == n], "real_pct") for n, _ in ns}
    out["numpy_same"] = {"charts": 10, "same": both_ways(lambda: top_is_real(random_points(n=100, charts=10), real[:10], 1., np.random.default_rng(1)))}
    with open(DATA / "best_line_by_chart.csv", "w", encoding="utf-8") as f:
        f.write("chart,points,chosen_is_real,real_in_ties,tied_lines,top\n")
        for n, c in ns:
            for q in range(c): f.write(f"{q + 1},{n}," + ",".join(str(int(v[q])) for v in keep[n, 1.]) + "\n")

    # 図1：主な値
    fig, ax = plt.subplots(figsize=(7.5, 4.4)); v = [out["main"][str(n)]["real_pct"] for n, _ in ns]; ax.bar(range(3), [t[0] for t in v], .55, color=BROWN, label="選んだ線が本物だった図"); ax.errorbar(range(3), [t[0] for t in v], yerr=err(v), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for a, t in enumerate(v): ax.text(a, t[2] + 1.5, lab(t[0], 2) + "%", ha="center")
    ax.set_xticks(range(3), [f"{n}個\n（{c:,}枚）" for n, c in ns]); ax.set_xlabel("本物の6点のほかに、でたらめに置いた点の数"); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("図の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("いちばん多く点が乗る線が本物だった割合（幅は片側1）"); save(fig, "a3542_best_line_real.png", SRC, -.06)

    # 図2：本物でない線を選んだ初めの図
    c = int(np.nonzero(x[0] == 0)[0][0]); p = np.concatenate([real[c], random_points(n=200, charts=c + 1)[c]]); n = on_line(p); i, j = pairs(len(p)); at = np.nonzero(n == n.max())[0]; m = far_from_lines(p, at) <= WIDTH
    _, first = np.unique(np.packbits(m, axis=1), axis=0, return_index=True); first = np.sort(first); u = np.random.default_rng([no, 2, 200]).random(CHARTS_200)[c]; pick = first[int(u * len(first))]
    out["sample"] = {"chart": c + 1, "top": int(n.max()), "tied_lines": len(first)}; finish(out, "a3542_main.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5))
    for ax, a, b, on, tt in ((axes[0], 0, 1, np.arange(len(p)) < 6, "本物の6点を通る線"), (axes[1], i[at[pick]], j[at[pick]], m[pick], f"選んだ線（{n.max()}点が乗る。本物ではない）")):
        draw_line(ax, p, a, b, zorder=1); ax.scatter(p[6:, 0], p[6:, 1], s=11, color=BLUE, zorder=2, label="でたらめな点（200個）"); ax.scatter(p[:6, 0], p[:6, 1], s=16, color=BROWN, zorder=3, label="本物の並びの点（6個）"); ax.scatter(p[on, 0], p[on, 1], s=55, facecolors="none", edgecolors=INK, lw=.9, zorder=4, label="引いた線に乗る点"); chart_axes(ax, tt)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -.07), ncol=3, frameon=False, fontsize=9); fig.suptitle(f"同じ図（200個の{c + 1}枚目）の、本物の線と、選んだ線", y=1.0); save(fig, "a3542_wrong_line.png", SRC, -.03)

    # 図3：幅と、本物の点の数
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), sharey=True); vr = {(r["change"], r["value"], r["points"]): r["real_pct"] for r in rows}
    for q, (n, _) in enumerate(ns):
        for ax, names, v, xl in ((axes[0, q], ["1", "2", "5"][:3 if n < 200 else 2], [r["real_pct"] for r in out["by_width"] if r["points"] == n], "線の幅（片側）"), (axes[1, q], ["5点", "6点", "7点"], [vr["real_points", 5, n], out["main"][str(n)]["real_pct"], vr["real_points", 7, n]], "本物の点の数（幅は片側1）")):
            ax.bar(range(len(v)), [t[0] for t in v], .55, color=BROWN, label="選んだ線が本物だった図"); ax.errorbar(range(len(v)), [t[0] for t in v], yerr=err(v), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            for a, t in enumerate(v): ax.text(a, t[2] + 2, lab(t[0], 1), ha="center", fontsize=9.5)
            ax.set_xticks(range(len(v)), names); ax.set_xlim(-.6, len(names) - .4); ax.set_xlabel(xl); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 25)); ax.set_title(f"でたらめな点{n}個", fontsize=11)
    for ax in axes[:, 0]: ax.set_ylabel("図の割合（%）")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", frameon=False, fontsize=9, bbox_to_anchor=(.99, 1.02)); fig.suptitle("選んだ線が本物だった割合は、幅と本物の点の数で動く", x=.4, y=1.0); fig.tight_layout(); save(fig, "a3542_width_and_real_points.png", SRC)
    print("cpu", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()
