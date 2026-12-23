"""3543 点の並びを見てから幅を6通りの中で選ぶと、でたらめな図の何%で「珍しい並び」が見つかるのか（一直線に並ぶ点）

幅ごとの目安の点の数を別のでたらめな図で決め、共通の場（場の種3537）の図で、どれかの幅で目安に届く割合を数える。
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


SRC = "出典：作成者が置いた架空の図10,000枚（乱数の種 3537、目安を決める別の図は 3543）"
WS = (1., 2., 3., 4., 5., 6.)


def marks(cal, share=.1):
    """幅ごとの目安の点の数：別のでたらめな図で、いちばん多く乗る線がその数以上になる割合が share 以下になる、いちばん少ない数"""
    return np.array([next(k for k in range(3, 90) if (cal[:, q] >= k).mean() <= share) for q in range(6)])


def tops(s, no, n):
    """目安を決める別の図と、調べる図の、いちばん多く乗る線の点の数［図×幅］"""
    return scan(np.random.default_rng([no, 1, n]).random((CHARTS, n, 2)) * SIDE, WS, want3=False)[1], scan(random_points(s, n), WS, want3=False)[1]


def found(cal, top):
    l = marks(cal); f = top >= l
    return l, f, {"marks": l.tolist(), "each_pct": [band(f[:, q], 100) for q in range(6)], "any_pct": band(f.any(1), 100), "first3_pct": band(f[:, :3].any(1), 100)}


def main():
    t0 = time.process_time(); out = start(); no = 3543; keep = {}
    for n in (100, 50):
        cal, top = tops(FIELD_SEED, no, n); l, f, r = found(cal, top); keep[n] = (cal, top, l, f)
        r["sum_pct"] = float(f.mean(0).sum() * 100); r["unrelated_pct"] = float(100 * (1 - np.prod(1 - f.mean(0))))
        r["any_minus_width1_pt"] = band(f.any(1) * 1. - f[:, 0], 100)
        r["by_choices"] = [{"widths": q + 1, "any_pct": band(f[:, :q + 1].any(1), 100)} for q in range(6)]
        r["stricter"] = []
        for share in (.1, .05, .04, .03, .02):
            m = marks(cal, share); r["stricter"].append({"share_pct": round(share * 100), "marks": "-".join(map(str, m)), "any_pct": band((top >= m).any(1), 100)})
        # どの幅でもちょうど10%になるように、目安に1点足りない図を、足りない分だけでたらめに拾う
        u = np.random.default_rng([no, 3, n]).random(CHARTS); hi = np.array([(cal[:, q] >= l[q]).mean() for q in range(6)]); at = np.array([(cal[:, q] == l[q] - 1).mean() for q in range(6)])
        e = f | ((top == l - 1) & (u[:, None] < (.1 - hi) / at)); r["exact"] = {"each_pct": [band(e[:, q], 100) for q in range(6)], "any_pct": band(e.any(1), 100)}
        k = f.sum(1); r["widths_reached"] = np.bincount(k, minlength=7).tolist(); out[f"points{n}"] = r
    re = []
    for s in REMAKE:
        for n in (100, 50):
            r = found(*tops(s, s, n))[2]
            re.append({"seed": s, "points": n, "marks": "-".join(map(str, r["marks"])), "any_pct": r["any_pct"], "first3_pct": r["first3_pct"], **{f"width{q + 1}_pct": r["each_pct"][q] for q in range(6)}})
    wcsv(RES / "remake.csv", re)
    out["remake_range"] = {f"points{n}": {k: spread([r for r in re if r["points"] == n], k) for k in ["any_pct", "first3_pct"] + [f"width{q + 1}_pct" for q in range(6)]} | {"marks": [r["marks"] for r in re if r["points"] == n]} for n in (100, 50)}
    wcsv(RES / "by_width.csv", [{"points": n, "width": q + 1, "mark": int(keep[n][2][q]), "found_pct": out[f"points{n}"]["each_pct"][q], "exact10_pct": out[f"points{n}"]["exact"]["each_pct"][q]} for n in (100, 50) for q in range(6)])
    wcsv(RES / "stricter.csv", [{"points": n, **r} for n in (100, 50) for r in out[f"points{n}"]["stricter"]])
    wcsv(RES / "by_choices.csv", [{"points": n, **r} for n in (100, 50) for r in out[f"points{n}"]["by_choices"]])
    out["numpy_same"] = {"charts": 20, "same": both_ways(lambda: scan(random_points(n=100, charts=20), WS, want3=False))}
    cal, top, l, f = keep[100]
    with open(DATA / "top_by_width.csv", "w", encoding="utf-8") as h:
        h.write("chart," + ",".join(f"width{q}" for q in range(1, 7)) + ",found_any\n")
        for c in range(CHARTS): h.write(f"{c + 1}," + ",".join(str(int(v)) for v in top[c]) + f",{int(f[c].any())}\n")

    # 図1：幅ごとと、どれかの幅
    r = out["points100"]; fig, ax = plt.subplots(figsize=(9.5, 4.6)); v = r["each_pct"] + [r["any_pct"]]; x = [0, 1, 2, 3, 4, 5, 6.6]
    ax.bar(x, [t[0] for t in v], .62, color=BLUE, label="目安に届いた図"); ax.bar(7.6, r["unrelated_pct"], .62, color=GRAY, label="6つの幅に関わりがないとしたとき")
    ax.errorbar(x, [t[0] for t in v], yerr=err(v), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for a, t in zip(x, v): ax.text(a, max(t[2], 10) + .5 if abs(t[2] + 1 - 10) < 1.2 else t[2] + .5, lab(t[0], 2) + "%", ha="center", fontsize=9.5)
    ax.text(7.6, r["unrelated_pct"] + .5, lab(r["unrelated_pct"], 2) + "%", ha="center", fontsize=9.5); ax.axhline(10, color=INK, ls=":", lw=1.2, label="10回に1回")
    ax.set_xticks(x + [7.6], [f"片側{q + 1}\n{l[q]}点以上" for q in range(6)] + ["どれかの幅", "計算だけ"]); ax.set_ylim(0, 38); ax.set_ylabel("図の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1つの幅なら10%以下でも、6つから選ぶと2割を超える\n（100個のでたらめな点、10,000枚）"); save(fig, "a3543_one_or_any_width.png", SRC)

    # 図2：目安を厳しくする
    fig, ax = plt.subplots(figsize=(8, 4.4)); st = r["stricter"]; v = [z["any_pct"] for z in st]; x = range(len(st)); ax.bar(x, [t[0] for t in v], .58, color=BLUE, label="どれかの幅で目安に届いた図"); ax.errorbar(x, [t[0] for t in v], yerr=err(v), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for a, t in zip(x, v): ax.text(a, t[2] + .4, lab(t[0], 2) + "%", ha="center", fontsize=10)
    ax.axhline(10, color=INK, ls=":", lw=1.2, label="10回に1回"); ax.set_xticks(x, [f"{z['share_pct']}%以下\n" + "・".join(z["marks"].split("-")[:3]) + "\n" + "・".join(z["marks"].split("-")[3:]) for z in st], fontsize=9); ax.set_xlabel("1つの幅で届く図を何%以下にする目安か\n（下の6つの数は、上の段が片側1・2・3、下の段が片側4・5・6の点の数）"); ax.set_ylabel("図の割合（%）"); ax.set_ylim(0, 27); ax.legend(frameon=False, fontsize=9)
    ax.set_title("目安を厳しくすると、幅を選んでも10%より少なくなる（100個）"); save(fig, "a3543_stricter_marks.png", SRC, -.12)

    # 図3：片側1では届かず、別の1つの幅だけで届いた、初めの図
    c = int(np.nonzero((f.sum(1) == 1) & ~f[:, 0])[0][0]); q = int(np.nonzero(f[c])[0][0]); p = random_points(n=100, charts=c + 1)[c]; i, j = pairs(100); fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.9))
    out["sample"] = {"chart": c + 1, "width": q + 1, "tops": top[c].tolist()}; finish(out, "a3543_main.json")
    for ax, w, ql in ((axes[0], 1., 0), (axes[1], WS[q], q)):
        n = on_line(p, w); at = int(np.nonzero(n == n.max())[0][0]); m = far_from_lines(p, np.array([at]))[0] <= w; draw_line(ax, p, i[at], j[at], zorder=1); ax.scatter(p[:, 0], p[:, 1], s=14, color=BLUE, zorder=2, label="点"); ax.scatter(p[m, 0], p[m, 1], s=52, facecolors="none", edgecolors=INK, lw=.9, zorder=3, label="線に乗る点")
        chart_axes(ax, f"幅は片側{w:g}：いちばん多い線に{n.max()}点\n目安は{l[ql]}点以上なので" + ("届いた" if n.max() >= l[ql] else "届かない"))
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -.07), ncol=2, frameon=False, fontsize=9); fig.suptitle(f"同じでたらめな図（{c + 1:,}枚目）を、違う幅で見る", y=1.02); save(fig, "a3543_same_chart.png", SRC, -.03)
    print("cpu", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()
