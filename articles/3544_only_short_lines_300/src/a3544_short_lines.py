"""3544 2点の間が300以内の短い線だけを数えると、3点以上・4点以上が乗る線は何分の1になるのか（一直線に並ぶ点）

共通の場（場の種3537）の図で、2点の間にある点だけを数え、長さを限らないときと限ったときの線の数を比べる。
本物の並びを足した図では、いちばん多く乗る線が本物だった割合も比べる。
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


SRC = "出典：作成者が置いた架空の図（乱数の種 3537、本物の並びは 3544）"
REACH = 300.


def between(p, w=WIDTH):
    """2点の間の長さ［組］と、両端と間にある点を合わせた数［組］、間の点（組の番号と点の番号）"""
    at, k = triples(p, w); d = spans(p); return d, np.bincount(at, minlength=len(d)) + 2, at, k


def counts(p, reaches):
    """長さの限りごとの、3点以上・4点以上が乗る線の数と、いちばん多く乗る線の点の数"""
    d, n, _, _ = between(p); return [((m := n[d <= r]) >= 3).sum() if v == 0 else (m >= 4).sum() if v == 1 else (m.max() if len(m) else 0) for r in reaches for v in range(3)]


def chosen(q, k, reaches, u):
    """長さの限りごとに、いちばん多く乗る線（同点の違う線があればでたらめに1本）が本物か。先頭の k 点が本物。
    間の点を数えるのは、端のない線に least 点以上が乗る組だけ。least 点に届く組がなければ least を下げて数え直す（答えは全部の組を数えたときと同じ）"""
    n = on_line(q); d = spans(q); i, j = pairs(len(q)); out = []
    for r in reaches:
        for least in (6, 5, 4, 3, 2):
            at = np.nonzero((n >= least) & (d <= r))[0]
            if not len(at): continue
            m = far_from_lines(q, at) <= WIDTH; far = lambda e: np.hypot(q[None, :, 0] - q[e, 0][:, None], q[None, :, 1] - q[e, 1][:, None])
            m &= (far(i[at]) < d[at][:, None]) & (far(j[at]) < d[at][:, None]); z = np.arange(len(at)); m[z, i[at]] = m[z, j[at]] = True; e = m.sum(1)
            if e.max() >= least: break
        good = np.unique(m[e == e.max()], axis=0)[:, :k].sum(1) >= 4; out.append(good[int(u * len(good))])
    return out


def real_job(s, no, n, c, length=REACH):
    """本物の並びを足した図で、長さを限らないときと300以内のときに、選んだ線が本物か［図×2］"""
    main = length == REACH; real = real_points([no, 1] if main else [no, 3, int(length)], length=length)
    u = np.random.default_rng([no, 2, n] if main else [no, 4, int(length)]).random(c); p = random_points(s, n, c)
    return np.array([chosen(np.concatenate([real[q], p[q]]), REAL, (1e9, REACH), u[q]) for q in range(c)], float)


def real_row(x):
    return {"any_length_pct": band(x[:, 0], 100), "short_pct": band(x[:, 1], 100), "up_pt": band(x[:, 1] - x[:, 0], 100)}


def lines_row(a, b):
    """a：長さを限らない、b：限ったとき［図×（3点以上・4点以上・いちばん多い点の数）］"""
    return {"lines3": band(b[:, 0]), "lines4": band(b[:, 1]), "one_in3": ratio_band(a[:, 0], b[:, 0]), "one_in4": ratio_band(a[:, 1], b[:, 1]),
            "share3_pct": tuple(100 * v for v in ratio_band(b[:, 0], a[:, 0])), "share4_pct": tuple(100 * v for v in ratio_band(b[:, 1], a[:, 1])), "charts4_pct": band(b[:, 2] >= 4, 100)}


def main():
    t0 = time.process_time(); out = start(); no = 3544; limits = (1e9, 200., 300., 400., 600., 800.)
    x = np.array([counts(p, limits) for p in random_points()]).reshape(CHARTS, len(limits), 3); a, b = x[:, 0], x[:, 2]
    out["any_length"] = {"lines3": band(a[:, 0]), "lines4": band(a[:, 1]), "charts4_pct": band(a[:, 2] >= 4, 100)}
    v = (np.arange(200000) + .5) / 200000 * REACH / SIDE     # 2点の間が300以内の分だけの近い式（でたらめな2点の間の長さの分布から）
    out["formula_one_in3"] = float(.5214054331 / ((v * (2 * np.pi * v - 8 * v ** 2 + 2 * v ** 3)).mean() * REACH / SIDE))
    rows = [{"limit": int(r), **lines_row(a, x[:, q])} for q, r in enumerate(limits) if q]; out["short300"] = rows[1]; out["by_limit"] = rows; wcsv(RES / "by_limit.csv", rows)
    # 本物の並びを足す
    main_r = [{"real_length": 300, "points": n, "charts": c, **real_row(real_job(FIELD_SEED, no, n, c))} for n, c in ((50, 3000), (100, 3000), (200, 1000))]
    main_r += [{"real_length": int(L), "points": 100, "charts": 2000, **real_row(real_job(FIELD_SEED, no, 100, 2000, L))} for L in (600., 900.)]
    out["real"] = main_r; wcsv(RES / "real_chosen.csv", main_r)
    # 作り直し5通り
    re, rr = [], []
    for s in REMAKE:
        y = np.array([counts(p, (1e9, REACH)) for p in random_points(s)]).reshape(CHARTS, 2, 3); re.append({"seed": s, "any_lines3": band(y[:, 0, 0]), "any_lines4": band(y[:, 0, 1]), "any_charts4_pct": band(y[:, 0, 2] >= 4, 100), **lines_row(y[:, 0], y[:, 1])})
        rr += [{"seed": s, "real_length": 300, "points": n, "charts": c, **real_row(real_job(s, s, n, c))} for n, c in ((100, 3000), (200, 1000))]
    wcsv(RES / "remake.csv", re); wcsv(RES / "remake_real.csv", rr)
    out["remake_range"] = {k: spread(re, k) for k in ("one_in3", "one_in4", "any_charts4_pct", "charts4_pct")} | {f"up_pt_{n}": spread([r for r in rr if r["points"] == n], "up_pt") for n in (100, 200)}
    out["numpy_same"] = {"charts": 20, "same": both_ways(lambda: [np.array(counts(p, limits)) for p in random_points(charts=20)])}
    finish(out, "a3544_main.json")
    with open(DATA / "lines_by_chart.csv", "w", encoding="utf-8") as f:
        f.write("chart,any_lines3,any_lines4,any_top,short_lines3,short_lines4,short_top\n")
        for c in range(CHARTS): f.write(f"{c + 1}," + ",".join(str(int(z)) for z in (*a[c], *b[c])) + "\n")

    # 図1：1枚目の図で、長さを限る
    p = random_points(charts=1)[0]; d, n, at, mid = between(p); i, j = pairs(len(p)); fig, axes = plt.subplots(1, 2, figsize=(9.6, 5))
    for ax, r, tt in ((axes[0], 1e9, "長さを限らない"), (axes[1], REACH, "2点の間が300以内だけ")):
        use = np.nonzero((n >= 3) & (d <= r))[0]; on = np.unique(np.concatenate([i[use], j[use], mid[np.isin(at, use)]]))
        for q in use: ax.plot(p[[i[q], j[q]], 0], p[[i[q], j[q]], 1], color=INK, lw=.7, zorder=1)
        ax.scatter(p[:, 0], p[:, 1], s=14, color=BLUE, zorder=2, label="でたらめな点（50個）"); ax.scatter(p[on, 0], p[on, 1], s=48, facecolors="none", edgecolors=INK, lw=.9, zorder=3, label="3点以上が乗る線の点"); chart_axes(ax, f"{tt}\n3点以上が乗る線{len(use)}本、4点以上{int((n[use] >= 4).sum())}本")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -.07), ncol=2, frameon=False, fontsize=9); fig.suptitle("1枚目の図の、3点以上が乗る線（端の2点の間だけを引いた。幅は片側1）", y=1.03, fontsize=12.5); save(fig, "a3544_sample.png", SRC, -.03)

    # 図2：長さの限りごとに残る割合
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); wd = .38
    for z, (key, nm, h) in enumerate((("share3_pct", "3点以上が乗る線", None), ("share4_pct", "4点以上が乗る線", "//"))):
        v = [r[key] for r in rows]; at = np.arange(len(rows)) + (z - .5) * wd; ax.bar(at, [t[0] for t in v], wd * .9, facecolor="white", edgecolor=BLUE, lw=1.6, hatch=h, label=nm); ax.errorbar(at, [t[0] for t in v], yerr=err(v), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for q, t in zip(at, v): ax.text(q, t[2] + 1.2, lab(t[0], 1), ha="center", fontsize=9)
    ax.set_xticks(range(len(rows)), [f"{r['limit']}以内" for r in rows]); ax.set_xlabel("調べる2点の間の長さ"); ax.set_ylabel("長さを限らないときを100とした割合（%）"); ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("短い線だけにすると、4点以上の線のほうが大きく減る\n（50個のでたらめな点、10,000枚、幅は片側1）"); save(fig, "a3544_share_left.png", SRC)

    # 図3：本物を選べた割合
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, rs, names, tt, xl in ((axes[0], main_r[:3], [f"{r['points']}個" for r in main_r[:3]], "本物の並びの長さが300", "でたらめな点の数"), (axes[1], [main_r[1]] + main_r[3:], ["300", "600", "900"], "でたらめな点が100個", "本物の並びの長さ")):
        for z, (key, nm, fc) in enumerate((("any_length_pct", "長さを限らない", BROWN), ("short_pct", "2点の間が300以内だけ", "white"))):
            v = [r[key] for r in rs]; at = np.arange(3) + (z - .5) * wd; ax.bar(at, [t[0] for t in v], wd * .9, facecolor=fc, edgecolor=BROWN, lw=1.6, label=nm); ax.errorbar(at, [t[0] for t in v], yerr=err(v), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            for q, t in zip(at, v): ax.text(q, t[2] + 1.8, lab(t[0], 1), ha="center", fontsize=9)
        ax.set_xticks(range(3), names); ax.set_xlabel(xl); ax.set_title(tt); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("選んだ線が本物だった図の割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2); fig.suptitle("短い本物なら選びやすくなり、長い本物なら選びにくくなる", y=1.0); fig.tight_layout(); save(fig, "a3544_real_chosen.png", SRC)
    print("cpu", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()
