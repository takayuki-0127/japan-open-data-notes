"""3760 10分おきに3回見た割合の平均は、30分おきに3回見た平均より、日ごとの振れが何%大きいのか？（雲の量の見方）

雲は形を変えずに1時間18kmで流れる。同じ日の空を時刻を変えて見上げ、3回の平均を出す。10,000日。
"""
import csv, json, time
from common import *

NO = 3760                                  # 記事の番号（場面の乱数の種）
DAYS = 10000
GAPS = (5, 10, 20, 30, 60)
SRC = "出典：作成者が置いた架空のデータ（記事3760）"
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


def three(clouds, runs, gaps, far, look=None, seven=False):
    """時刻0・間隔・間隔の2倍の3回見る。clouds の x は −far〜far。人の上から13km以内の雲だけを使う"""
    keep = {}
    def at(m):
        if m not in keep:
            s = m / 60 * WIND - far + 13; k = np.abs(clouds["x"] + s) < 14
            keep[m] = seen_pct(look_up({a: b[k] for a, b in clouds.items()}, runs, shift=s, **(look or {})))
        return keep[m]
    o = {"one": list(sd_band(at(0))), "one_mean": B(at(0)), "gap": {}}; v = {}
    for g in gaps:
        w = [at(0), at(g), at(2 * g)]; v[g] = sum(w) / 3
        o["gap"][g] = dict(sd=list(sd_band(v[g])), mean=B(v[g]), looks_worth=float(np.mean([x.var(ddof=1) for x in w]) / v[g].var(ddof=1)), alike_next=float(np.corrcoef(at(0), at(g))[0, 1]))
    o["times_10_30"] = list(sd_ratio_band(v[10], v[30])); o["three_days_sd"] = o["one"][0] / np.sqrt(3)
    if seven:
        w = [at(m) for m in range(0, 61, 10)]; s = sum(w) / 7
        o["seven_looks_every10"] = dict(sd=list(sd_band(s)), looks_worth=float(np.mean([x.var(ddof=1) for x in w]) / s.var(ddof=1)), sd_vs_3_every30=list(sd_ratio_band(s, v[30])))
        mid = at(0).mean(); o["far_day_10_more_than_30_pct"] = P(np.abs(v[10] - mid) > np.abs(v[30] - mid))
        o["off_by_10pt_pct"] = {"one": P(np.abs(at(0) - mid) >= 10), **{g: P(np.abs(v[g] - mid) >= 10) for g in gaps}}
        n = runs // 3 * 3; o["three_other_days_sd"] = list(sd_band(at(0)[:n].reshape(-1, 3).mean(1)))
    return o, v, keep


def place(q, runs, gaps, k=1, **kw):
    far = 13 + 2 * max(gaps) / 60 * WIND
    return draw_clouds(rng(q, k), runs, half_x=far, half_y=13.0, **kw), far


def main():
    t0 = time.time(); o = start_results(); c, far = place(0, DAYS, GAPS); o["main"], v, keep = three(c, DAYS, GAPS, far, seven=True); m = o["main"]
    re = []
    for q in range(1, 6):
        c1, f1 = place(q, DAYS, GAPS); re.append(three(c1, DAYS, GAPS, f1)[0])
    o["remake"] = {"one": span([r["one"][0] for r in re]), "times_10_30": span([r["times_10_30"][0] for r in re]), "sd": {g: span([r["gap"][g]["sd"][0] for r in re]) for g in GAPS}, "looks_worth": {g: span([r["gap"][g]["looks_worth"] for r in re]) for g in GAPS}}
    wcsv(RES / "remake.csv", [dict(remake=q + 1, one_sd=r["one"][0], **{"sd_every%d" % g: r["gap"][g]["sd"][0] for g in GAPS}, times_10_30=r["times_10_30"][0]) for q, r in enumerate(re)])
    wcsv(RES / "by_gap.csv", [dict(gap_min=g, moved_km=g / 60 * WIND, sd=m["gap"][g]["sd"], looks_worth=m["gap"][g]["looks_worth"], alike_next=m["gap"][g]["alike_next"], mean_pct=m["gap"][g]["mean"][0]) for g in GAPS])
    # 雲の置き方を変える
    o["settings"] = {}
    def put(name, r): o["settings"][name] = dict(one=r["one"], sd10=r["gap"][10]["sd"], sd30=r["gap"][30]["sd"], worth10=r["gap"][10]["looks_worth"], worth30=r["gap"][30]["looks_worth"], times=r["times_10_30"])
    g2 = (10, 30); n = 2000; base, f = place(0, n, g2)
    put("共通の決まり（2,000日）", three(base, n, g2, f)[0]); put("上下左右のまるい雲", three(base, n, g2, f, dict(shape="egg"))[0])
    for name, kw in (("真上から見て5割の雲", dict(cover=.5)), ("雲の大きさ2倍", dict(rmin=.6, rmax=2.4)), ("雲の大きさ半分", dict(rmin=.15, rmax=.6))):
        c1, f1 = place(0, n, g2, **kw); put(name, three(c1, n, g2, f1)[0])
    c1 = separate(rng(0, 99), 1500, 22.0); put("雲どうしが重ならない", three(c1, 1500, g2, 13 + 18.0)[0])
    wcsv(RES / "by_setting.csv", [dict(setting=k, **r) for k, r in o["settings"].items()])
    # 見る点の数を変える
    o["by_points"] = {b * t: three(base, n, g2, f, dict(points=sky_points(bands=b, turns=t)))[0]["times_10_30"] for b, t in ((10, 30), (20, 60), (40, 120))}
    dump(o)
    wcsv(DATA / "first_1000_days.csv", [dict(day=i + 1, one_look_pct=keep[0][i], every10_mean_pct=v[10][i], every30_mean_pct=v[30][i]) for i in range(1000)])

    # 図1：上から見た、見上げる範囲の重なり
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True); R = (BASE + THICK) / np.tan(np.radians(LOW)); k = c["day"] == 0
    for ax, g, col in zip(axes, (10, 30), (BLUE, BLUE)):
        for j in range(3):
            ax.add_patch(plt.Circle((-j * g / 60 * WIND, 0), R, fc="none", ec=BROWN, lw=1.8, ls=("-", "--", ":")[j], label="%d回め" % (j + 1))); ax.plot(-j * g / 60 * WIND, 0, "x", color=BROWN, ms=6)
        for x, y, r in zip(c["x"][k] - far + 13, c["y"][k], c["r"][k]):
            if -31 < x < 13: ax.add_patch(plt.Circle((x, y), r, fc=BLUE, alpha=.35, lw=0))
        ax.set_xlim(-31, 13); ax.set_ylim(-14.5, 14.5); ax.set_aspect("equal"); ax.set_xlabel("km（雲は右へ流れる）"); ax.set_title("%d分おき：%gkmずつずれる" % (g, g / 60 * WIND), fontsize=12)
    axes[0].set_ylabel("km"); axes[0].legend(framealpha=1, edgecolor="white", fontsize=9, loc="lower left")
    fig.suptitle("流れる雲の側から見た、見上げる範囲（円。×は人の位置）。間が短いと、3つの円は大きく重なる", fontsize=11, y=1.0); fig.tight_layout()
    save(fig, "a3760_overlap.png", SRC + "。1日めの空。円は、10度の視線が雲のてっぺんの高さに届く所まで（半径%skm）" % r2(R, 1))
    # 図2：間隔ごとの振れ
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); q = [m["one"]] + [m["gap"][g]["sd"] for g in GAPS]
    ax.bar(range(6), [x[0] for x in q], color=BLUE, width=.6, yerr=bars(q), error_kw=EB)
    for i, x in enumerate(q): ax.text(i, x[2] + .25, r2(x[0]), ha="center", fontsize=9.5)
    ax.axhline(m["three_days_sd"], color=INK, ls=":", label="別々の日の3回分に当たる値（%s）" % r2(m["three_days_sd"])); ax.set_xticks(range(6), ["1回だけ"] + ["%d分おき\n3回" % g for g in GAPS])
    ax.set_ylim(0, 17); ax.set_ylabel("日ごとの振れ（ポイント）"); ax.set_title("3回見た平均の振れは、30分おきから先はほとんど縮まない", fontsize=12); ax.legend(frameon=False, loc="upper right"); save(fig, "a3760_by_gap.png", SRC)
    # 図3：置き方ごとの倍率
    names = ["主な場（円柱、10,000日）"] + [x for x in o["settings"] if "共通" not in x]; val = [m["times_10_30"]] + [o["settings"][x]["times"] for x in names[1:]]
    pc = [[100 * (t - 1) for t in x] for x in val]; fig, ax = plt.subplots(figsize=(8.4, 4.0)); y = np.arange(len(names))
    ax.barh(y, [x[0] for x in pc], color=[BLUE] + [GRAY] * 5, height=.56, xerr=bars(pc), error_kw=EB)
    for i, x in enumerate(pc): ax.text(x[2] + .8, i, r2(x[0]) + "%", va="center", fontsize=9.5)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 45); ax.set_xlabel("10分おきの振れは、30分おきより何%大きいか"); ax.set_title("どの置き方でも10分おきのほうが大きいが、開きは動く", fontsize=12); save(fig, "a3760_by_setting.png", SRC)
    print("%.0f秒" % (time.time() - t0), o["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
