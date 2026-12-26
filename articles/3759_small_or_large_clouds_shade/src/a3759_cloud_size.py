"""3759 雲の割合と厚みが同じで、雲の大きさが半分の日と2倍の日とでは、1時間に日のかげる回数は何倍違い、5分もたたずに終わるかげりは何%ずつなのか？（雲の量の見方）

太陽の高さ30度、雲は横切って流れる。1時間を10,000日。始まりが1時間の中のかげりを終わりまで追う。時間は刻まない。
"""
import csv, json, time
from common import *

NO = 3759                                  # 記事の番号（場面の乱数の種）
DAYS, SUN = 10000, 30
SIZES = (.5, 1, 2)
JA = {.5: "半分", 1: "もとの大きさ", 2: "2倍"}
K = {(.5, 1): 1, (.5, .5): 2, (1, 1): 3, (2, 1): 5, (2, 2): 6}      # （大きさ、厚み）ごとの乱数の番号
SRC = "出典：作成者が置いた架空のデータ（記事3759）"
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


def formula(size, thick):
    p = float(formula_pct(SUN, thick=thick, rmin=RMIN * size, rmax=RMAX * size))
    w = 2 * mean_r()[0] * size + thick / np.tan(np.radians(SUN))
    return dict(formula_shade_pct=p, formula_count=float(density(rmin=RMIN * size, rmax=RMAX * size) * w * WIND * (1 - p / 100)))


def one(z, runs=DAYS):
    n, tot, L, d = counts(z, runs)
    return dict(count=B(n), shade_pct=P(part(z, runs)), within3_pct=spell_share(z, runs, lambda v: v <= 3), within5_pct=spell_share(z, runs, lambda v: v <= 5), within10_pct=spell_share(z, runs, lambda v: v <= 10),
                mean_min=list(ratio_band(tot, n)), median_min=float(q_inv(L, .5)), longest_min=float(L.max()), days=runs)


def times(a, b, runs=(DAYS, DAYS)):
    return far_ratio(counts(a, runs[0])[0], counts(b, runs[1])[0])


def main():
    t0 = time.time(); o = start_results(); cut = lambda q, s, t: shade_spells(rng(q, K[s, t]), DAYS, SUN, "cross", scale=s, thick=float(t))
    z = {k: cut(0, *k) for k in K}
    o["main"] = m = {s: {**one(z[s, 1]), **formula(s, 1.)} for s in SIZES}; m["count_times"] = times(z[.5, 1], z[2, 1])
    m["formula_times"] = m[.5]["formula_count"] / m[2]["formula_count"]
    a, c = m[2]["mean_min"], m[.5]["mean_min"]; r = a[0] / c[0]; h = r * np.hypot((a[2] - a[0]) / a[0], (c[2] - c[0]) / c[0]); m["length_times"] = [r, r - h, r + h]
    o["thick_by_size"] = {**{s: {**one(z[s, t]), **formula(s, t)} for s, t in ((.5, .5), (1, 1), (2, 2))}, "count_times": times(z[.5, .5], z[2, 2])}
    re = []
    for q in range(1, 6):
        y = {s: cut(q, s, 1) for s in SIZES}; re.append({**{s: one(y[s]) for s in SIZES}, "count_times": times(y[.5], y[2])})
    o["remake"] = {**{s: {k: span([r[s][k][0] for r in re]) for k in ("count", "within3_pct", "within5_pct", "within10_pct")} for s in SIZES}, "count_times": span([r["count_times"][0] for r in re])}
    wcsv(RES / "remake.csv", [dict(remake=q + 1, count_half=r[.5]["count"][0], count_same=r[1]["count"][0], count_double=r[2]["count"][0], count_times=r["count_times"][0], within5_half_pct=r[.5]["within5_pct"][0], within5_same_pct=r[1]["within5_pct"][0], within5_double_pct=r[2]["within5_pct"][0]) for q, r in enumerate(re)])
    keep = ("count", "formula_count", "shade_pct", "formula_shade_pct", "mean_min", "median_min", "within3_pct", "within5_pct", "within10_pct")
    wcsv(RES / "by_size.csv", [dict(size=s, thick_km=t, **{k: v[k] for k in keep}) for s, t, v in [(s, 1., m[s]) for s in SIZES] + [(s, float(s), o["thick_by_size"][s]) for s in (.5, 2)]])
    # 雲の置き方を変える
    G = lambda k: np.random.default_rng([NO, k]); o["settings"] = {}
    def put(name, f, runs=DAYS):
        y = {s: f(s) for s in (.5, 2)}; o["settings"][name] = {**{s: {k: v for k, v in one(y[s], runs).items() if k in ("count", "shade_pct", "within5_pct")} for s in y}, "count_times": times(y[.5], y[2], (runs, runs))}
    put("上下左右のまるい雲", lambda s: shade_spells(G(97), DAYS, SUN, "cross", scale=s, shape="egg"))
    put("雲どうしが重ならない", lambda s: shade_from(separate(G(96 if s == 2 else 95), 1000, 20.0, RMIN * s, RMAX * s), SUN, "cross"), 1000)
    put("真上から見て5割の雲", lambda s: shade_spells(G(94), DAYS, SUN, "cross", scale=s, cover=.5))
    put("太陽へ向かって流れる雲", lambda s: shade_spells(G(93), DAYS, SUN, "along", scale=s))
    o["settings"]["厚みも大きさに合わせる"] = {**{s: {k: o["thick_by_size"][s][k] for k in ("count", "shade_pct", "within5_pct")} for s in (.5, 2)}, "count_times": o["thick_by_size"]["count_times"]}
    wcsv(RES / "by_setting.csv", [dict(setting=n, count_half=v[.5]["count"], count_double=v[2]["count"], count_times=v["count_times"], within5_half_pct=v[.5]["within5_pct"], within5_double_pct=v[2]["within5_pct"], shade_half_pct=v[.5]["shade_pct"], shade_double_pct=v[2]["shade_pct"]) for n, v in o["settings"].items()])
    # とびとびに見る
    o["by_step"] = {"なし": {**{s: m[s]["count"][0] for s in SIZES}, "times": m["count_times"][0]}}
    for dt in (5, 2, 1, .5, .25):
        c = {s: step_count(by_steps(z[s, 1], DAYS, dt), dt) for s in SIZES}; o["by_step"][dt] = {**c, "times": c[.5] / c[2]}
    wcsv(RES / "by_step.csv", [dict(step_min=dt, count_half=v[.5], count_same=v[1], count_double=v[2], times=v["times"]) for dt, v in o["by_step"].items() if dt != "なし"])
    n10 = {s: int(counts(z[s, 1], DAYS)[0][:10].sum()) for s in (.5, 2)}; o["first_10_days_count"] = n10
    x = np.arange(0, 31); S = {s: [float((counts(z[s, 1], DAYS)[2] <= v).mean() * 100) for v in x] for s in SIZES}
    wcsv(DATA / "ended_within.csv", [dict(minutes=int(v), half_pct=S[.5][i], same_pct=S[1][i], double_pct=S[2][i]) for i, v in enumerate(x)])
    wcsv(DATA / "first_10_days.csv", [dict(size=s, day=int(d) + 1, start_min=float(a), end_min=float(b)) for s in (.5, 2) for d, a, b in zip(*z[s, 1]) if d < 10 and b > 0 and a < 60])
    dump(o)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, s in zip(axes, (.5, 2)): strips(ax, z[s, 1], BLUE); ax.set_title("雲の大きさ%s：10日で%d回始まる" % (JA[s], n10[s]), fontsize=12)
    axes[0].set_ylabel("何日めか"); fig.suptitle("日がかげった時間（色の所）。始めの10日をそのまま並べた", fontsize=11, y=1.0); fig.tight_layout(); save(fig, "a3759_first_10_days.png", SRC)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2))
    for ax, key, title, yl, fk in ((axes[0], "count", "1時間にかげる回数", "回", "formula_count"), (axes[1], "within5_pct", "5分以内に終わるかげりの割合", "%", None), (axes[2], "shade_pct", "かげる時間の割合", "%", "formula_shade_pct")):
        v = [m[s][key] for s in SIZES]; ax.bar(range(3), [q[0] for q in v], color=BLUE, width=.58, yerr=bars(v), error_kw=EB, label="数えた値"); top = max(q[2] for q in v)
        for i, q in enumerate(v): ax.text(i, q[2] + top * .02, r2(q[0]) + yl, ha="center", fontsize=9.5)
        if fk: formula_lines(ax, [m[s][fk] for s in SIZES])
        ax.set_xticks(range(3), [JA[s] for s in SIZES]); ax.set_xlabel("雲の大きさ"); ax.set_ylim(0, top * 1.3); ax.set_ylabel(yl); ax.set_title(title, fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); save(fig, "a3759_by_size.png", SRC)
    fig, ax = plt.subplots(figsize=(8, 4.4)); st = [5, 2, 1, .5, .25, "なし"]
    for s, mk in zip(SIZES, "o^s"):
        v = [o["by_step"][d][s] for d in st]; ax.plot(range(6), v, color=BLUE, marker=mk, lw=1.8, label="雲の大きさ%s" % JA[s] if s != 1 else JA[s])
        for i, q in enumerate(v): ax.text(i if i else -.12, q + .25 if i else q + {.5: -.13, 1: .13, 2: 0}[s], r2(q), ha="center" if i else "right", va="bottom" if i else "center", fontsize=8.5)
    ax.set_xticks(range(6), ["%g分" % d if d != "なし" else "刻みなし" for d in st]); ax.set_xlim(-.55, 5.35); ax.set_ylim(0, 10.5); ax.set_xlabel("空を見る間隔"); ax.set_ylabel("1時間にかげる回数（回）")
    ax.set_title("間をあけて見るほど、小さい雲のかげりを多く数え落とす", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper left"); save(fig, "a3759_by_step.png", SRC)
    print("%.0f秒" % (time.time() - t0), o["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
