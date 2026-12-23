"""3188：離れた2つの山の点を増やしていくと、半分の図で2つが1つの塊につながるのは何個のときか（半径3画素と5画素）"""
import csv, json
from common import *

STEP = 50                                # 点の数の刻み
SRC = "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚。点の数は50個刻み。"


def joins(z, r, **k):
    """図ごとの、2つの山がつながって見え始める点の数（2つの山を合わせた数。20,000個までにつながらなければ無限大）"""
    return np.array([join_count(q, r, STEP, **k) for q in z], float)


def band(v):
    """50%点の幅：図を選び直した1,000回（種1）の2.5〜97.5%"""
    g = np.random.default_rng(1); b = [q_inv(v[g.integers(0, len(v), len(v))], .5) for _ in range(1000)]
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def row(v):
    n = lambda x: "20000個でもつながらない" if np.isinf(x) else int(x)
    return {"half_points": n(q_inv(v, .5)), "p10": n(q_inv(v, .1)), "p90": n(q_inv(v, .9)), "min": n(v.min()), "max": n(v.max()), "not_joined_figures": int(np.isinf(v).sum())}


def apart_again(z, r, step=250, top=10000):
    """いったんつながったあと、点を足して離れた回数（step 個刻み）"""
    k = 0
    for q in z:
        f = first_paint(two_by_turns(q, top), r); w = [joined(f < n) for n in range(step, top + 1, step)]; k += int((np.diff(np.array(w, int)) < 0).sum())
    return k


def tidy(x):
    if isinstance(x, dict): return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [tidy(v) for v in x]
    if isinstance(x, (float, np.floating)): return round_half_up(x, 4)
    return int(x) if isinstance(x, np.integer) else x


def table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(tidy(rows))


def main():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    z = make_hill(); v = {r: joins(z, r) for r in (3, 4, 5)}
    radius = [{"radius_px": r, **row(v[r]), "half_lo": band(v[r])[0], "half_hi": band(v[r])[1]} for r in v]
    h3, h5 = (int(q_inv(v[r], .5)) for r in (3, 5))
    rate = [{"points": n, "joined_pct_r3": 100 * (v[3] <= n).mean(), "joined_pct_r5": 100 * (v[5] <= n).mean()} for n in range(STEP, 12001, STEP)]
    setting = [{"gap_px": d, "spread_px": s, "radius_px": r, "figures": 100, **row(v[r][:100] if (d, s) == (200, 40) else joins(z[:100], r, spread=s, centers=((250 - d / 2, 250), (250 + d / 2, 250))))}
               for d, s in ((160, 40), (200, 40), (240, 40), (200, 35), (200, 45)) for r in (3, 5)]
    m = mean_band([(np.abs(two_by_turns(q, h3)[:, 0] - 250) < 20).sum() for q in z])
    middle = {"points": h3, "band_width_px": 40, "in_band": m[0], "in_band_lo": m[1], "in_band_hi": m[2], "in_band_pct": 100 * m[0] / h3}
    again = {"figures": 10, "step": 250, "top": 10000, "r3": apart_again(z[:10], 3), "r5": apart_again(z[:10], 5)}
    i0 = int(np.flatnonzero((v[3] > 5000) & (v[3] <= h3) & (v[5] > 1500) & (v[5] <= h5))[0])  # 見本：h3・h5 でつながり、その手前ではつながらない図のうち、いちばん若い番号
    ns = {3: (5000, h3), 5: (1500, h5)}; pic = {r: first_paint(two_by_turns(z[i0], h3), r) for r in (3, 5)}; del z
    remake = []
    for i in range(1, 6):
        s = FIELD_SEED * 100 + i; y = make_hill(s); a, b = joins(y, 3), joins(y, 5); del y
        remake.append({"seed": s, "half_r3": int(q_inv(a, .5)), "half_r5": int(q_inv(b, .5)), "r3_over_r5": q_inv(a, .5) / q_inv(b, .5)})
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "main": {"step": STEP, "r3": radius[0], "r5": radius[2], "r3_over_r5": h3 / h5, "radius_square_ratio": 25 / 9},
           "by_radius": radius, "joined_pct": [r for r in rate if r["points"] in (1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 10000)], "by_setting": setting, "middle_band": middle, "apart_again": again, "remake": remake, "sample_figure": i0 + 1}
    (RES / "a3188_main.json").write_text(json.dumps(tidy(out), ensure_ascii=False, indent=1), encoding="utf-8")
    for name, rows in (("by_radius", radius), ("by_setting", setting), ("remake", remake)): table(RES / (name + ".csv"), rows)
    table(DATA / "joined_share.csv", rate); table(DATA / "figures_join.csv", [{"figure": i + 1, "r3": int(v[3][i]), "r4": int(v[4][i]), "r5": int(v[5][i])} for i in range(FIGS)])

    # 図1：塊の見本
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(2, 2, figsize=(9.4, 9.8))
    for y, r in enumerate((3, 5)):
        for x, n in enumerate(ns[r]):
            p = pic[r] < n; row_, a, e, g = blobs(p); big = np.bincount(g, e - a).argmax(); m = p.astype(int)
            for k in np.flatnonzero(g == big): m[row_[k], a[k]:e[k]] = 2
            q = ax[y, x]; q.imshow(m, cmap=ListedColormap(["white", LIGHT, BLUE]), vmin=0, vmax=2, interpolation="nearest"); q.set_xticks([]); q.set_yticks([]); [s.set_visible(True) or s.set_color(GRAY) for s in q.spines.values()]
            assert joined(p) == (x == 1); q.set_title("半径%d画素・%s個：%s" % (r, format(n, ","), "つながっている" if x else "まだ離れている"), fontsize=12)
    fig.legend(handles=[Patch(fc=BLUE, label="いちばん大きい塊"), Patch(fc=LIGHT, label="ほかの塊（隠れた点ではない）")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.045))
    save(fig, "a3188_sample.png", SRC.replace("200枚", "見本は%d枚目" % (i0 + 1)), 0.04)

    # 図2：つながった図の割合
    fig, a = plt.subplots(figsize=(8.8, 4.8)); x = [r["points"] for r in rate]
    for r, st, mk, h in ((3, "-", "o", h3), (5, "--", "s", h5)):
        a.plot(x, [t["joined_pct_r%d" % r] for t in rate], st, color=BLUE, lw=2.2, marker=mk, markevery=(19, 20), ms=6, mfc=BLUE if r == 3 else "white", label="半径%d画素" % r)
        a.annotate("%s個" % format(h, ","), (h, 50), (h + 450, 40), fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    a.axhline(50, color=INK, ls=":", lw=1.2, label="半分の図"); a.set(xlim=(0, 12000), ylim=(0, 102), xlabel="点の数（2つの山を合わせた数）", ylabel="1つの塊につながった図（%）"); a.xaxis.set_major_formatter(lambda t, _: format(int(t), ",")); a.legend(frameon=False, loc="lower right"); a.set_title("半分の図でつながる点の数は、半径で大きく変わる"); save(fig, "a3188_joined_share.png", SRC)

    # 図3：中心の間・広がり
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for a, sel, key, t in ((ax[0], [s for s in setting if s["spread_px"] == 40], "gap_px", "中心の間（広がり40画素）"), (ax[1], sorted([s for s in setting if s["gap_px"] == 200], key=lambda s: s["spread_px"]), "spread_px", "山の広がり（中心の間200画素）")):
        for r, st, mk in ((3, "-", "o"), (5, "--", "s")):
            u = [s for s in sel if s["radius_px"] == r]; w = [s["half_points"] for s in u]; k = [i for i, c in enumerate(w) if isinstance(c, int)]
            a.plot(k, [w[i] for i in k], st, color=BLUE, marker=mk, ms=7, mfc=BLUE if r == 3 else "white", label="半径%d画素" % r)
            for i in k: a.text(i + (-0.06 if r == 3 and a is ax[0] else 0.06), w[i] + (400 if r == 3 or a is ax[1] else -780), format(w[i], ","), fontsize=10, ha="right" if r == 3 and a is ax[0] else "left")
            for i in range(len(w)):
                if i not in k: a.annotate("半径%d画素：20,000個\nでもつながらない" % r, (i, 16300), (i, 13400), ha="center", fontsize=10, arrowprops=dict(arrowstyle="->", color=INK))
        a.set_xticks(range(3), ["%d画素" % s[key] for s in u]); a.set_title(t, fontsize=12); a.set(xlim=(-0.3, 2.55), ylim=(0, 17000))
    ax[0].set_ylabel("半分の図でつながる点の数"); ax[0].yaxis.set_major_formatter(lambda t, _: format(int(t), ",")); ax[0].legend(frameon=False, loc="upper left"); fig.tight_layout(); save(fig, "a3188_by_setting.png", SRC.replace("200枚", "初めの100枚"))


if __name__ == "__main__":
    main()
