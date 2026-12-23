"""3541 マス目に近くそろって並ぶ50個の点では、3点の並びは増えるのか、減るのか（一直線に並ぶ点）

共通の場（場の種3537）のでたらめな点と、マス目の真ん中から縦・横に少しずらした点とで、3点の並びと5点以上が乗る図を比べる。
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


SRC = "出典：作成者が置いた架空の図10,000枚（乱数の種 3537、マス目に近い点は 3541）"


def gap100(a, b):
    """別々の図どうしの割合の差（ポイント）と幅"""
    a, b = np.asarray(a, float), np.asarray(b, float); m = a.mean() - b.mean()
    h = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)); return tuple(float(100 * v) for v in (m, m - h, m + h))


def compare(a, b, q=0):
    """a：でたらめな点、b：マス目に近い点。q は幅の番号"""
    return {"triples": band(b[0][:, q]), "times": ratio_band(b[0][:, q], a[0][:, q], False),
            "charts4_pct": band(b[1][:, q] >= 4, 100), "charts5_pct": band(b[1][:, q] >= 5, 100),
            "charts5_up_pt": gap100(b[1][:, q] >= 5, a[1][:, q] >= 5)}


def main():
    t0 = time.process_time(); out = start(); no = 3541
    a = scan(random_points()); g = {s: scan(grid_points([no, 1, s * 10], s)) for s in (10, 50)}
    out["random"] = {"triples": band(a[0][:, 0]), "charts4_pct": band(a[1][:, 0] >= 4, 100), "charts5_pct": band(a[1][:, 0] >= 5, 100)}
    out["shift10"], out["shift50"] = compare(a, g[10]), compare(a, g[50])
    # ずれの大きさを変える（10 と 50 のほかは2,000枚）
    rows = []
    for s in (1, 2, 5, 10, 15, 20, 30, 40, 50):
        b = g[s] if s in g else scan(grid_points([no, 1, s * 10], s, charts=2000))
        rows.append({"shift": s, "charts": len(b[0]), **compare(a, b)})
    out["by_shift"] = rows; wcsv(RES / "by_shift.csv", rows)
    # 縦横7×7の49個（どちらも49個。マス目に近い点は4,000枚）
    a7 = scan(random_points(n=49)); r7 = []
    for s in (10, 20, 50): r7.append({"shift": s, "charts": 4000, **compare(a7, scan(grid_points([no, 2, s], s, 7, 7, 4000)))})
    out["seven_by_seven"] = {"random_triples": band(a7[0][:, 0]), "random_charts5_pct": band(a7[1][:, 0] >= 5, 100), "rows": r7}; wcsv(RES / "seven_by_seven.csv", r7)
    # 線の幅を変える（始めの2,000枚どうし）
    ws = (.5, 1., 2., 5.); aw = scan(random_points(charts=2000), ws); rw = []
    for s in (10, 20, 50):
        b = scan(grid_points([no, 1, s * 10], s, charts=2000), ws)
        for q, w in enumerate(ws): rw.append({"shift": s, "width": w, "random_triples": band(aw[0][:, q]), **compare(aw, b, q)})
    out["by_width"] = rw; wcsv(RES / "by_width.csv", rw)
    # 作り直し5通り
    re = []
    for s in REMAKE:
        x = scan(random_points(s))
        for sh in (10, 50): re.append({"seed": s, "shift": sh, **compare(x, scan(grid_points([s, 1, sh * 10], sh)))})
    wcsv(RES / "remake.csv", re)
    out["remake_range"] = {f"shift{sh}": {k: spread([r for r in re if r["shift"] == sh], k) for k in ("triples", "times", "charts5_pct", "charts5_up_pt")} for sh in (10, 50)}
    out["numpy_same"] = {"charts": 40, "same": both_ways(lambda: scan(random_points(charts=20)) + scan(grid_points([no, 1, 100], 10, charts=20)))}
    finish(out, "a3541_main.json")
    with open(DATA / "by_chart.csv", "w", encoding="utf-8") as f:
        f.write("chart,random_triples,random_top,shift10_triples,shift10_top,shift50_triples,shift50_top\n")
        for c in range(CHARTS): f.write(",".join(str(int(v)) for v in (c + 1, *[z[i][c, 0] for z in (a, g[10], g[50]) for i in (0, 1)])) + "\n")

    # 図1：見本
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2)); pts = []
    for ax, p, col, name in ((axes[0], random_points(charts=1)[0], BLUE, "でたらめな点"), (axes[1], grid_points([no, 1, 100], 10, charts=1)[0], GREEN, "マス目に近い点（ずれ10）"), (axes[2], grid_points([no, 1, 500], 50, charts=1)[0], GREEN, "マス目に近い点（ずれ50）")):
        m, at = distinct_lines(p, 4); i, j = pairs(len(p))
        for q in at: draw_line(ax, p, i[q], j[q], zorder=1)
        on = m.any(0) if len(at) else np.zeros(len(p), bool); ax.scatter(p[:, 0], p[:, 1], s=16, color=col, zorder=2, label="点"); ax.scatter(p[on, 0], p[on, 1], s=52, facecolors="none", edgecolors=INK, lw=.9, zorder=3, label="4点以上が乗る線の点")
        chart_axes(ax, f"{name}\n3点の並び{len(triples(p)[0])}本、4点以上の違う線{len(at)}本"); pts += [(name, k + 1, *v) for k, v in enumerate(p)]
    h = [axes[0].collections[0], axes[1].collections[0], axes[0].collections[1]]
    fig.legend(h, ["でたらめな点", "マス目に近い点", "4点以上が乗る線の点"], loc="upper center", bbox_to_anchor=(.5, .1), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("それぞれの1枚目の図（50個、幅は片側1。線は4点以上が乗るものだけ）", y=1.03, fontsize=12.5); save(fig, "a3541_sample.png", SRC, -.05)
    with open(DATA / "sample_points.csv", "w", encoding="utf-8") as f:
        f.write("kind,point,x,y\n"); [f.write(f"{n},{k},{x:.6f},{y:.6f}\n") for n, k, x, y in pts]

    # 図2：主な値
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2)); names = ["でたらめな点", "ずれ10", "ずれ50"]
    for ax, key, nd, yl, tt, hatch in ((axes[0], "triples", 1, "3点の並び（1枚あたり・本）", "3点の並び", None), (axes[1], "charts5_pct", 2, "図の割合（%）", "5点以上が乗る線のある図", "//")):
        v = [out[k][key] for k in ("random", "shift10", "shift50")]; top = max(t[2] for t in v)
        for x, t in enumerate(v):
            ax.bar(x, t[0], .58, color=BLUE if x == 0 else GREEN, hatch=hatch, edgecolor="white" if hatch else None, label=["でたらめな点", "マス目に近い点", None][x], zorder=1); ax.text(x, t[2] + top * .02, lab(t[0], nd), ha="center", fontsize=10)
        ax.errorbar(range(3), [t[0] for t in v], yerr=err(v), fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
        ax.set_xticks(range(3), names); ax.set_ylim(0, top * 1.22); ax.set_ylabel(yl); ax.set_title(tt)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("ずれ10では増え、ずれ50では減る（50個、幅は片側1、各10,000枚）", y=1.02); fig.tight_layout(); save(fig, "a3541_ten_and_fifty.png", SRC)

    # 図3：ずれを変える
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3)); x = range(len(rows))
    for ax, key, nd, yl, tt, base, bl in ((axes[0], "times", 2, "でたらめな点の図の何倍か", "3点の並び", 1., "でたらめな点と同じ（1倍）"), (axes[1], "charts5_pct", 1, "図の割合（%）", "5点以上が乗る線のある図", out["random"]["charts5_pct"][0], f"でたらめな点の図（{lab(out['random']['charts5_pct'][0], 2)}%）")):
        v = [r[key] for r in rows]; ax.errorbar(x, [t[0] for t in v], yerr=err(v), fmt="o-", color=GREEN, ecolor=INK, elinewidth=1, capsize=3, label="マス目に近い点"); ax.axhline(base, color=INK if key == "times" else BLUE, ls=":", lw=1.2, label=bl); top = max(t[2] for t in v)
        for q, t in enumerate(v): ax.text(q + .1, (t[0] if abs(t[0] - base) > top * .06 else max(t[2], base)) + top * .03, lab(t[0], nd), fontsize=8.5, ha="left" if q < 6 else "center")
        ax.set_xticks(x, [r["shift"] for r in rows]); ax.set_xlabel("マス目からのずれ（縦・横それぞれ ± いくつまでか）"); ax.set_ylim(0, top * 1.12); ax.set_ylabel(yl); ax.set_title(tt); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3541_by_shift.png", SRC + "。ずれ10・50のほかは2,000枚"); print("cpu", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()
