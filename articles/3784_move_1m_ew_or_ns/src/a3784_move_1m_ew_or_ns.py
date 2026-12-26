"""3784 鉢を東西に1m動かすのと南北に1m動かすのとで、日の当たる時間の変わる大きさは、冬と夏で何倍ずつ違うのか？

共通の場（場の種3777、300の庭）で、1m離れた置き場所の組を全部使い、時間の差の大きさを庭ごとに平均して比べる。
月・動かす距離・塀からの距離・場の決まり・刻みを変えた値と、作り直し5通りも数える。
"""
import csv, json, time
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import *

SRC = "出典：作成者が置いた架空の庭（記事3784。庭の乱数の種 3777）"
MODES = {"①北緯30度": dict(lat=30.0), "②北緯40度": dict(lat=40.0), "③塀なし": dict(wall=0.0), "④家の高さ5〜9m": dict(height=(5.0, 9.0)), "⑤家を2m遠くに": dict(gap=(3.0, 6.0)),
         "⑥4つの側の全部に家": dict(four=True), "⑦地面で調べる": dict(pot=0.0), "⑧高さ60cmで調べる": dict(pot=0.6), "⑨太陽が10度より上": dict(low=10.0)}
FINE = {"10分": dict(step=10.0), "5分（主）": {}, "2.5分": dict(step=2.5), "1.25分": dict(step=1.25), "場所を25cmおき": dict(grid=0.25)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
SUNKEYS = ("step", "grid", "pot", "lat", "low")
SUN_MAP = LinearSegmentedColormap.from_list("sun", ["white", GOLD])


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def r2(v):
    return f"{round_half_up(round(float(v), 9), 2):.2f}"


def hours(days=(WINTER, SUMMER), seed=FIELD_SEED, **m):
    s = {k: m.pop(k) for k in list(m) if k in SUNKEYS}
    return sun_hours(field_yards(seed, **m), days, **s)


def steps(h, dist=1.0, grid=GRID):
    """dist m 離れた組の差：東西（東−西）[庭, 日, y, x]・南北（北−南）[庭, 日, y, x]"""
    k = int(round(dist / grid))
    return h[..., k:] - h[..., :-k], h[:, :, k:] - h[:, :, :-k]


def compare(h, dist=1.0, grid=GRID):
    """日ごとの、東西・南北の差の大きさの平均と、南北÷東西（幅つき）"""
    ew, ns = (np.abs(v).mean((2, 3)) for v in steps(h, dist, grid)); out = []
    for i in range(h.shape[1]):
        a, b, r = mean_band(ew[:, i]), mean_band(ns[:, i]), ratio_band(ns[:, i], ew[:, i])
        out.append({"ew": a[0], "ew_band_low": a[1], "ew_band_high": a[2], "ns": b[0], "ns_band_low": b[1], "ns_band_high": b[2], "ratio": r[0], "ratio_band_low": r[1], "ratio_band_high": r[2],
                    "ns_bigger_yards_pct": float(100 * (ns[:, i] > ew[:, i]).mean())})
    return out


def two(h, **k):
    a, b = compare(h, **k); return {**{"winter_" + q: a[q] for q in ("ew", "ns", "ratio")}, **{"summer_" + q: b[q] for q in ("ew", "ns", "ratio")}}


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    h = hours(MONTHS + (WINTER, SUMMER)); hm = h[:, 12:]
    out["main"] = [{"season": n, **r} for n, r in zip(("冬", "夏"), compare(hm))]
    ew, ns = steps(hm)
    out["pairs_per_yard"] = {"ew": int(np.prod(ew.shape[2:])), "ns": int(np.prod(ns.shape[2:]))}
    ways = []
    for i, n in enumerate(("冬", "夏")):       # 動かした先で長くなる・短くなる・変わらない組の割合と、差の大きさの分位点
        for nme, v, up in (("東西（東へ）", ew, "east"), ("南北（北へ）", ns, "north")):
            a = v[:, i].ravel(); q = [float(q_inv(np.abs(a), p)) for p in (.1, .5, .9)]
            ways.append({"season": n, "way": nme, "longer_pct": float(100 * (a > 1e-9).mean()), "shorter_pct": float(100 * (a < -1e-9).mean()), "same_pct": float(100 * (np.abs(a) <= 1e-9).mean()),
                         "signed_mean": float(a.mean()), "size_p10": q[0], "size_p50": q[1], "size_p90": q[2]})
    out["ways"] = ways
    months = [{"month": k + 1, **r} for k, r in enumerate(compare(h[:, :12]))]; out["months"] = months
    # 塀からの距離で分ける：組のうち塀に近い方（南の方）の場所が、塀から1mまでにあるか、その先か
    near = []; c = int(round(1 / GRID))
    for i, n in enumerate(("冬", "夏")):
        for nme, cut in (("塀から1mまで", slice(0, c)), ("1mより先", slice(c, None))):
            a, b = np.abs(ew[:, i, cut]).mean((1, 2)), np.abs(ns[:, i, cut]).mean((1, 2)); r = ratio_band(b, a)
            near.append({"season": n, "place": nme, "ew": float(a.mean()), "ns": float(b.mean()), "ratio": r[0], "ratio_band_low": r[1], "ratio_band_high": r[2]})
    out["by_wall_distance"] = near
    dist = [{"move_m": d, **two(hm, dist=d)} for d in (.5, 1., 1.5, 2.)]; out["by_move"] = dist
    print("main", round(time.time() - t0, 1), flush=True)
    cases = [{"case": "共通の場", **two(hm)}]
    for n, m in MODES.items(): cases.append({"case": n, **two(hours(**m))}); print(n, round(time.time() - t0, 1), flush=True)
    fine = [{"case": n, **two(hours(**m), grid=m.get("grid", GRID))} for n, m in FINE.items()]
    rm = [{"seed": s, **two(hours(seed=s))} for s in REMAKE]
    out["cases"], out["fine"] = cases, fine
    out["remake"] = {"runs": rm, "range": {k: [min(r[k] for r in rm), max(r[k] for r in rm)] for k in rm[0] if k != "seed"}}
    ok = (np.abs(ns).mean((2, 3)) > np.abs(ew).mean((2, 3))).all(1); n = int(np.flatnonzero(ok)[0]); out["example_yard"] = n + 1
    out["example_values"] = {q: [float(v) for v in np.abs(a[n]).mean((1, 2))] for q, a in (("ew", ew), ("ns", ns))}
    json.dump(out, open(RES / "a3784_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for nme, r in (("months", months), ("by_wall_distance", near), ("by_move", dist), ("cases", cases), ("fine", fine), ("remake", rm)): wcsv(RES / f"{nme}.csv", r)
    e, s = np.abs(ew).mean((2, 3)), np.abs(ns).mean((2, 3))
    wcsv(DATA / "yards.csv", [{"yard": k + 1, "winter_ew": float(e[k, 0]), "winter_ns": float(s[k, 0]), "summer_ew": float(e[k, 1]), "summer_ns": float(s[k, 1])} for k in range(len(e))])

    # 図1：見本の庭
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 6.2)); B = field_yards()[n]
    for i, (a, t) in enumerate(zip(ax, ("冬のいちばん短い日", "夏のいちばん長い日"))):
        im = a.imshow(hm[n, i], origin="lower", extent=(0, WIDE, 0, DEEP), cmap=SUN_MAP, vmin=0, vmax=14, interpolation="nearest", zorder=1)
        for b in B[1:]:
            a.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fc=BROWN, alpha=.45, ec=BROWN))
            cx, cy = (np.clip(b[0], -5, 13) + np.clip(b[1], -5, 13)) / 2, (np.clip(b[2], -5.4, 9) + np.clip(b[3], -5.4, 9)) / 2
            a.text(cx, cy, f"家\n{r2(b[4])}m", ha="center", va="center", fontsize=9)
        a.plot([0, WIDE], [0, 0], color=BROWN, lw=5, solid_capstyle="butt"); a.set_xlim(-5, 13); a.set_ylim(-5.4, 9); a.set_aspect("equal"); a.set_facecolor("#eeece6")
        for sp in a.spines.values(): sp.set_visible(True); sp.set_color(GRAY)
        a.annotate("北", (-1.5, 8.5), (-1.5, 6.9), ha="center", va="center", fontsize=9, arrowprops=dict(arrowstyle="->", color=INK))
        a.annotate("", (5, 3.25), (4, 3.25), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.6, shrinkA=0, shrinkB=0)); a.annotate("", (2.75, 3.5), (2.75, 2.5), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.6, shrinkA=0, shrinkB=0))
        a.set_title(f"{t}：1mで東西{r2(e[n, i])}・南北{r2(s[n, i])}時間変わる", fontsize=11.5); a.set_xlabel("東西（m）"); a.set_ylabel("南北（m）")
    fig.tight_layout(rect=(0, .05, .93, 1)); cb = fig.colorbar(im, cax=fig.add_axes([.94, .2, .013, .62])); cb.set_label("日の当たる時間（時間）")
    fig.legend(handles=[Line2D([], [], color=BROWN, lw=5, label="高さ1.8mの塀"), Patch(fc=BROWN, alpha=.45, label="家（数字は高さ）"), Line2D([], [], color=INK, lw=1.6, label="矢印：1mの長さ")], loc="lower center", bbox_to_anchor=(.5, 0), bbox_transform=fig.transFigure, ncol=3, frameon=False, fontsize=9.5)
    save(fig, "a3784_yard.png", SRC + f"。{n + 1}つ目の庭（冬も夏も南北のほうが大きい、最初の番号）", y=-.03)

    # 図2：各月
    fig, ax = plt.subplots(figsize=(10.5, 4.9)); x = np.arange(12); col = [BLUE] * 2 + [GREEN] * 3 + [ORANGE] * 3 + [GREEN] * 3 + [BLUE]
    a, b = [r["ew"] for r in months], [r["ns"] for r in months]
    ax.bar(x - .2, a, .38, color=col, edgecolor=col); ax.bar(x + .2, b, .38, color="white", edgecolor=col, hatch="////", lw=1)
    for xx, r in zip(x, months): ax.text(xx, max(r["ew"], r["ns"]) + .05, f"{r2(r['ratio'])}倍", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}月" for k in range(1, 13)]); ax.set_ylim(0, 2.45); ax.set_xlabel("各月の15日"); ax.set_ylabel("1m動かしたときの差の大きさ（時間）")
    ax.legend(handles=[Patch(fc=GRAY, ec=GRAY, label="塗り：東西に1m"), Patch(fc="white", ec=GRAY, hatch="////", label="斜線：南北に1m"), Patch(fc=BLUE, label="12〜2月"), Patch(fc=GREEN, label="3〜5月・9〜11月"), Patch(fc=ORANGE, label="6〜8月")], frameon=False, fontsize=9, ncol=5, loc="upper center")
    ax.set_title("どの月も南北のほうが大きく、開きは春と秋がいちばん大きい（数字は南北÷東西）", fontsize=12); save(fig, "a3784_months.png", SRC)

    # 図3：決まりと距離を変えた倍率
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.7), gridspec_kw={"width_ratios": [1.5, 1]}); y = np.arange(len(cases))[::-1]
    for d, c, mk in (("winter", BLUE, "o"), ("summer", ORANGE, "s")):
        ax[0].plot([r[d + "_ratio"] for r in cases], y, mk, color=c, ms=8, label={"winter": "冬", "summer": "夏"}[d]); ax[1].plot([r["move_m"] for r in dist], [r[d + "_ratio"] for r in dist], mk + "-", color=c, ms=8, lw=1.8, label={"winter": "冬", "summer": "夏"}[d])
    for yy, r in zip(y, cases): ax[0].plot([r["winter_ratio"], r["summer_ratio"]], [yy, yy], color=GRAY, lw=1, zorder=0)
    ax[0].axvline(1, color=INK, ls=":", lw=1.2); ax[1].axhline(1, color=INK, ls=":", lw=1.2)
    ax[0].set_yticks(y); ax[0].set_yticklabels([r["case"] for r in cases], fontsize=9.5); ax[0].set_xlim(0, 3.6); ax[0].set_xlabel("南北÷東西（倍）。点線は同じ大きさ"); ax[0].legend(frameon=False, loc="upper left"); ax[0].set_title("決まりを変えても、どれも1倍より大きい", fontsize=12)
    ax[1].set_xticks([.5, 1, 1.5, 2]); ax[1].set_ylim(0, 3.8); ax[1].set_xlabel("動かす距離（m）"); ax[1].set_ylabel("南北÷東西（倍）"); ax[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, .05)); ax[1].set_title("距離で、冬と夏の順は入れかわる", fontsize=12)
    fig.tight_layout(); save(fig, "a3784_ratio_changes.png", SRC)
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), "yard", n + 1)


if __name__ == "__main__":
    main()
