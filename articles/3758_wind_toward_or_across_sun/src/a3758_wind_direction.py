"""3758 太陽の高さが30度のとき、雲が太陽へ向かって流れる日と、横切って流れる日とでは、1時間に日のかげる回数は何倍違い、20分以上続くかげりは何%ずつなのか？（雲の量の見方）

始まりが1時間の中にあるかげりを、終わりまで追う。1時間を20,000日。時間は刻まない。
"""
import csv, json, time
from common import *

NO = 3758                                  # 記事の番号（場面の乱数の種）
DAYS, SUN = 20000, 30
WINDS = ("cross", "along")                 # 横切る、太陽へ向かう
JA = {"cross": "横切って流れる", "along": "太陽へ向かって流れる"}
COL = {"cross": BLUE, "along": ORANGE}
SRC = "出典：作成者が置いた架空のデータ（記事3758）"
EB = dict(ecolor=INK, elinewidth=1, capsize=3)


def seed(q):
    """場面の乱数の種。q=0 が主な種、1〜5 が作り直し"""
    return NO if q == 0 else NO * 100 + q


def rng(q, k):
    return np.random.default_rng([seed(q), k])


def B(v):
    """平均と幅［平均, 下, 上］"""
    return list(mean_band(v))


def P(v):
    """割合を%で［平均, 下, 上］。幅は0〜100%で切る"""
    return [min(max(100 * t, 0.0), 100.0) for t in mean_band(np.asarray(v, float))]


def far_ratio(a, b):
    """別々に作った日どうしの、平均の割り算 a÷b と幅"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    h = 1.96 * r * np.sqrt(a.var() / len(a) / a.mean() ** 2 + b.var() / len(b) / b.mean() ** 2)
    return [float(r), float(r - h), float(r + h)]


def span(vals):
    return [float(min(vals)), float(max(vals))]


def r2(v, nd=2):
    return "%.*f" % (nd, round_half_up(v, nd))


def bars(q):
    """幅つきの図のための、上下の長さ"""
    q = np.asarray(q, float).reshape(-1, 3); return np.array([q[:, 0] - q[:, 1], q[:, 2] - q[:, 0]])


def formula_lines(ax, v):
    """棒ごとに、式の値を点線で引く"""
    for i, q in enumerate(v): ax.plot([i - .42, i + .42], [q, q], color=INK, ls=":", lw=1.6, label="式の値" if i == 0 else None)


def wcsv(path, rows):
    """［平均, 下, 上］の列は、_low・_high の列に分けて書く"""
    out = []
    for r in rows:
        q = {}
        for k, v in r.items():
            if isinstance(v, (list, tuple)): q[k], q[k + "_low"], q[k + "_high"] = v
            else: q[k] = v
        out.append({k: "%.6f" % v if isinstance(v, (float, np.floating)) else v for k, v in q.items()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(o):
    f = lambda v: {str(k): f(x) for k, x in v.items()} if isinstance(v, dict) else [f(x) for x in v] if isinstance(v, (list, tuple)) else v.item() if isinstance(v, np.generic) else v
    (RES / ("a%d_main.json" % NO)).write_text(json.dumps(f(o), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def separate(rng, runs, half, rmin=RMIN, rmax=RMAX, cover=COVER):
    """雲どうしが重ならない置き方（2×half km 四方）。順に置き、重なれば置き直す。端は反対の端とつなぐ"""
    n = rng.poisson(cover * (2 * half) ** 2 / (np.pi * mean_r(rmin, rmax)[1]), runs); top = n.max()
    X = np.zeros((runs, top)); Y = np.zeros((runs, top)); R = rng.uniform(rmin, rmax, (runs, top))
    for k in range(top):
        todo = np.nonzero(n > k)[0]; tries = 0
        while len(todo):
            tries += 1
            if tries > 3000: raise RuntimeError("雲が多すぎて、重ならずには置けない")
            x, y = rng.uniform(-half, half, (2, len(todo)))
            dx, dy = np.abs(X[todo, :k] - x[:, None]), np.abs(Y[todo, :k] - y[:, None])
            bad = (np.minimum(dx, 2 * half - dx) ** 2 + np.minimum(dy, 2 * half - dy) ** 2 < (R[todo, :k] + R[todo, k][:, None]) ** 2).any(1)
            X[todo[~bad], k], Y[todo[~bad], k] = x[~bad], y[~bad]; todo = todo[bad]
    ok = np.arange(top) < n[:, None]
    return {"day": np.nonzero(ok)[0], "x": X[ok], "y": Y[ok], "r": R[ok]}


def shade_from(c, sun, wind, half=20.0, far=3.0):
    """置いてある雲（2×half km 四方）から、かげりの区切りを出す。端から far km の所を時刻0に合わせる"""
    L = THICK / np.tan(np.radians(sun))
    mid, off = (c["y"], c["x"]) if wind == "cross" else (c["x"], c["y"])
    hit, w = shade_part(mid, off, c["r"], L, wind)
    d, a, b = merge_spells(c["day"][hit], (mid - w)[hit], (mid + w)[hit])
    return d, (a + half - far) / WIND * 60, (b + half - far) / WIND * 60


def counts(z, runs):
    """始まりが0〜60分の中のかげりの、日ごとの回数と長さの合計、1回ずつの長さ"""
    d, a, b = z; k = (a >= 0) & (a < 60); L = (b - a)[k]
    return np.bincount(d[k], minlength=runs), np.bincount(d[k], L, runs), L, d[k]


def part(z, runs, minutes=60):
    """日ごとの、かげった時間の割合"""
    d, a, b = z
    return np.bincount(d, np.clip(np.minimum(b, minutes) - np.maximum(a, 0), 0, None), runs) / minutes


def spell_share(z, runs, test):
    """始まりが1時間の中のかげりのうち、長さが test に合う割合（%）と幅。日を1つの単位にする"""
    n, _, L, d = counts(z, runs)
    return [100 * t for t in ratio_band(np.bincount(d, test(L), runs), n)]


def by_steps(z, runs, dt):
    """dt 分おきにだけ空を見たときの、日ごとの見た目の列（始めの60分）"""
    d, a, b = z; t = np.arange(0, 60, dt); on = np.zeros((runs, len(t)), bool)
    for i, m in enumerate(t): on[d[(a <= m) & (b >= m)], i] = True
    return on


def step_count(on, dt):
    """とびとびに見たときの、1時間あたりの、かげり始めの回数"""
    return float((on[:, 1:] & ~on[:, :-1]).sum() / len(on) * 60 / (60 - dt))


def same_by_look_up(rng, wind, sun=30, runs=1000):
    """別の作りとの照らし合わせ：同じ雲を、見上げる関数で1分ごとに見た結果と、区切りの式から出した結果の食い違いの数"""
    c = draw_clouds(rng, runs, half_x=25.0, half_y=8.0); L = THICK / np.tan(np.radians(sun))
    middle = (BASE + THICK / 2) / np.tan(np.radians(sun))
    mid, off = (-c["x"], c["y"] - middle) if wind == "cross" else (middle - c["x"], c["y"])
    hit, w = shade_part(mid, off, c["r"], L, wind); on = by_steps(
        merge_spells(c["day"][hit], (mid - w)[hit] / WIND * 60, (mid + w)[hit] / WIND * 60), runs, 1.0)
    turn = np.pi / 2 if wind == "cross" else 0.0
    points = np.array([np.tan(np.radians(sun))]), np.array([turn])
    seen = np.stack([look_up(c, runs, points, shift=m / 60 * WIND)[:, 0, 0] for m in range(60)], 1)
    return int((on != seen).sum()), int(on.size)


def strips(ax, z, color, days=10):
    """始めの何日かの、かげった時間の帯"""
    d, a, b = z
    for i in range(days):
        k = (d == i) & (b > 0) & (a < 60)
        ax.broken_barh([(max(s, 0), min(e, 60) - max(s, 0)) for s, e in zip(a[k], b[k])], (i + 0.6, 0.8), color=color)
    ax.set_xlim(0, 60); ax.set_ylim(days + 0.6, 0.4); ax.set_yticks(range(1, days + 1)); ax.set_xticks(range(0, 61, 10))
    ax.set_xlabel("時刻（分）")


def formula(sun=SUN):
    """式：1時間の回数（横切る・向かう）と、その倍率"""
    L = THICK / np.tan(np.radians(sun)); w = 2 * mean_r()[0]; free = 1 - formula_pct(sun) / 100
    return dict(cross=float(density() * (w + L) * WIND * free), along=float(density() * w * WIND * free), times=float((w + L) / w))


def one(z, runs=DAYS):
    n, tot, L, d = counts(z, runs)
    return dict(count=B(n), shade_pct=P(part(z, runs)), mean_min=list(ratio_band(tot, n)), median_min=float(q_inv(L, .5)), q90_min=float(q_inv(L, .9)),
                shortest_min=float(L.min()), longest_min=float(L.max()), over10_pct=spell_share(z, runs, lambda v: v > 10), over20_pct=spell_share(z, runs, lambda v: v > 20),
                over30_pct=spell_share(z, runs, lambda v: v > 30), over20_per_hour=B(np.bincount(d[L > 20], minlength=runs)), day_with_over20_pct=P(np.bincount(d[L > 20], minlength=runs) > 0))


def pair(z, runs=DAYS):
    """横切る・向かうの組の値と、その倍率"""
    v = {w: one(z[w], runs) for w in WINDS}; n = {w: counts(z[w], runs) for w in WINDS}
    v["count_times"] = far_ratio(n["cross"][0], n["along"][0])
    a, c = v["along"]["mean_min"], v["cross"]["mean_min"]; r = a[0] / c[0]
    h = r * np.hypot((a[2] - a[0]) / a[0], (c[2] - c[0]) / c[0]); v["length_times"] = [r, r - h, r + h]
    return v


def main():
    t0 = time.time(); o = start_results()
    z = {w: shade_spells(rng(0, i + 1), DAYS, SUN, w) for i, w in enumerate(WINDS)}
    o["main"] = m = pair(z); o["formula"] = {**formula(), "shade_pct": float(formula_pct(SUN))}
    re = [pair({w: shade_spells(rng(q, i + 1), DAYS, SUN, w) for i, w in enumerate(WINDS)}) for q in range(1, 6)]
    o["remake"] = {**{w: {k: span([r[w][k][0] for r in re]) for k in ("count", "mean_min", "over10_pct", "over20_pct", "over30_pct", "over20_per_hour")} for w in WINDS},
                   "count_times": span([r["count_times"][0] for r in re]), "length_times": span([r["length_times"][0] for r in re])}
    wcsv(RES / "remake.csv", [dict(remake=q + 1, count_cross=r["cross"]["count"][0], count_along=r["along"]["count"][0], count_times=r["count_times"][0], over20_cross_pct=r["cross"]["over20_pct"][0], over20_along_pct=r["along"]["over20_pct"][0]) for q, r in enumerate(re)])
    # 太陽の高さを変える
    o["by_height"] = {SUN: {**m, "formula_times": formula()["times"]}}
    for j, s in enumerate((60, 20)):
        o["by_height"][s] = {**pair({w: shade_spells(rng(0, 3 + 2 * j + i), DAYS, s, w) for i, w in enumerate(WINDS)}), "formula_times": formula(s)["times"]}
    flat = lambda v: dict(count_cross=v["cross"]["count"], count_along=v["along"]["count"], count_times=v["count_times"], over20_cross_pct=v["cross"]["over20_pct"], over20_along_pct=v["along"]["over20_pct"])
    wcsv(RES / "by_height.csv", [dict(sun_deg=s, formula_times=o["by_height"][s]["formula_times"], **flat(o["by_height"][s])) for s in (60, 30, 20)])
    # 雲の置き方を変える
    G = lambda k: np.random.default_rng([3757, k]); sep = separate(G(99), 4000, 20.0); o["settings"] = {}
    ways = (("共通の決まり（別の種）", dict(k=98)), ("上下左右のまるい雲", dict(k=97, shape="egg")), ("雲どうしが重ならない", None), ("雲の大きさ半分", dict(k=96, scale=.5)), ("雲の大きさ2倍", dict(k=95, scale=2)), ("真上から見て5割の雲", dict(k=94, cover=.5)))
    for name, kw in ways:
        if kw is None: o["settings"][name] = pair({w: shade_from(sep, SUN, w) for w in WINDS}, 4000)
        else: o["settings"][name] = pair({w: shade_spells(G(kw["k"]), DAYS, SUN, w, **{a: b for a, b in kw.items() if a != "k"}) for w in WINDS})
    wcsv(RES / "by_setting.csv", [dict(setting=n, **flat(v)) for n, v in o["settings"].items()])
    # とびとびに見る
    o["by_step"] = {"なし": {**{w: m[w]["count"][0] for w in WINDS}, "times": m["count_times"][0]}}
    for dt in (2, 1, .5, .25):
        n = {w: by_steps(z[w], DAYS, dt) for w in WINDS}; c = {w: step_count(n[w], dt) for w in WINDS}
        o["by_step"][dt] = {**c, "times": c["cross"] / c["along"], **{"shade_%s_pct" % w: float(n[w].mean() * 100) for w in WINDS}}
    wcsv(RES / "by_step.csv", [dict(step_min=dt, **o["by_step"][dt]) for dt in (2, 1, .5, .25)])
    o["look_up_check"] = {w: dict(zip(("mismatch", "looked"), same_by_look_up(rng(0, 30 + i), w))) for i, w in enumerate(WINDS)}
    # 長さの線ごとの割合
    x = np.arange(0, 61); S = {w: [float((counts(z[w], DAYS)[2] > v).mean() * 100) for v in x] for w in WINDS}
    wcsv(DATA / "longer_than.csv", [dict(minutes=int(v), cross_pct=S["cross"][i], along_pct=S["along"][i]) for i, v in enumerate(x)])
    wcsv(DATA / "first_10_days.csv", [dict(wind=w, day=int(d) + 1, start_min=float(a), end_min=float(b)) for w in WINDS for d, a, b in zip(*z[w]) if d < 10 and b > 0 and a < 60])
    o["first_10_days"] = {w: dict(count=int(counts(z[w], DAYS)[0][:10].sum()), shade_pct=float(part(z[w], DAYS)[:10].mean() * 100)) for w in WINDS}
    dump(o)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, w in zip(axes, WINDS):
        strips(ax, z[w], COL[w]); ax.set_title("%s日：10日で%d回始まる" % (JA[w], o["first_10_days"][w]["count"]), fontsize=12)
    axes[0].set_ylabel("何日めか"); fig.suptitle("日がかげった時間（色の所）。始めの10日をそのまま並べた", fontsize=11, y=1.0); fig.tight_layout()
    save(fig, "a3758_first_10_days.png", SRC)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for ax, key, title, yl in ((axes[0], "count", "1時間にかげる回数", "回"), (axes[1], "over20_pct", "20分以上続くかげりの割合", "%")):
        v = [m[w][key] for w in WINDS]
        for i, w in enumerate(WINDS): ax.bar(i, v[i][0], color=COL[w], width=.55, yerr=bars(v[i]), error_kw=EB, label=JA[w]); ax.text(i, v[i][2] * 1.02 + max(q[0] for q in v) * .01, r2(v[i][0]) + yl, ha="center", fontsize=10)
        ax.set_xticks([]); ax.set_ylim(0, max(q[2] for q in v) * 1.32); ax.set_ylabel(yl); ax.set_title(title, fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right" if key == "count" else "upper left")
    axes[0].plot([-.32, .32], [o["formula"]["cross"]] * 2, color=INK, ls=":"); axes[0].plot([.68, 1.32], [o["formula"]["along"]] * 2, color=INK, ls=":", label="式の値"); axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); save(fig, "a3758_count_and_long.png", SRC)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for w in WINDS: ax.plot(x, S[w], color=COL[w], lw=2.2, label="%s日" % JA[w])
    ax.axvline(20, color=INK, lw=1, ls="--")
    for w, dy in (("cross", 3), ("along", 3)): ax.text(20.7, S[w][20] + dy, r2(S[w][20]) + "%", color=COL[w], fontsize=10)
    ax.set_xlim(0, 60); ax.set_ylim(0, 102); ax.set_xlabel("かげりの長さの線（分）"); ax.set_ylabel("線より長く続くかげりの割合（%）"); ax.set_title("長く続くかげりの割合は、太陽へ向かって流れる日のほうが多い", fontsize=12); ax.legend(frameon=False)
    save(fig, "a3758_longer_than.png", SRC)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True); names = ["主な場（円柱）"] + [n for n in o["settings"] if "別の種" not in n]; vals = [m] + [o["settings"][n] for n in names[1:]]; y = np.arange(len(names))
    axes[0].barh(y, [v["count_times"][0] for v in vals], color=[BLUE] + [GRAY] * 5, height=.55)
    for i, v in enumerate(vals): axes[0].text(v["count_times"][0] + .05, i, r2(v["count_times"][0]) + "倍", va="center", fontsize=9)
    axes[0].set_xlim(0, 4); axes[0].set_yticks(y, names); axes[0].invert_yaxis(); axes[0].set_xlabel("倍"); axes[0].set_title("回数の倍率（横切る÷向かう）", fontsize=12)
    for j, w in enumerate(WINDS): axes[1].barh(y + (j - .5) * .36, [v[w]["over20_pct"][0] for v in vals], color=COL[w], height=.34, label=JA[w] + "日")
    for i, v in enumerate(vals):
        for j, w in enumerate(WINDS): axes[1].text(v[w]["over20_pct"][0] + .7, i + (j - .5) * .36, r2(v[w]["over20_pct"][0]), va="center", fontsize=8.5)
    axes[1].set_xlim(0, 58); axes[1].set_xlabel("%"); axes[1].set_title("20分以上続くかげりの割合", fontsize=12); axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); save(fig, "a3758_by_setting.png", SRC)
    print("%.0f秒" % (time.time() - t0), o["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
