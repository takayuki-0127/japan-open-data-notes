"""3757 同じ3割の雲でも、太陽の高さが60度・30度・20度と下がると、日のかげる時間の割合は何%ずつに増え、1時間の半分より長くかげる日は何%ずつあるのか？（雲の量の見方）

雲は太陽の向きと直角に流れる。1時間を20,000日。時間は刻まず、雲ごとの始まりと終わりを式で出してつなぐ。
"""
import csv, json, time
from common import *

NO = 3757                                  # 記事の番号（場面の乱数の種）
DAYS = 20000
SUNS = (60, 30, 20)
SRC = "出典：作成者が置いた架空のデータ（記事3757）"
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


def formula_count(sun):
    """式：横切って流れる雲での、1時間のかげり始めの回数"""
    return float(density() * (2 * mean_r()[0] + THICK / np.tan(np.radians(sun))) * WIND * (1 - formula_pct(sun) / 100))


def row(z, sun, runs=DAYS):
    p = part(z, runs)
    return dict(shade_pct=P(p), over_half_pct=P(p > .5), over_third_pct=P(p > 1 / 3), over_two_thirds_pct=P(p > 2 / 3),
                none_pct=P(p == 0), whole_pct=P(p > 1 - 1e-9), q10_pct=100 * q_inv(p, .1), median_pct=100 * q_inv(p, .5), q90_pct=100 * q_inv(p, .9),
                count=B(counts(z, runs)[0]), formula_shade_pct=float(formula_pct(sun)))


def main():
    t0 = time.time(); o = start_results(); z = {}; o["main"] = {}; o["toward_sun"] = {}
    for i, s in enumerate(SUNS):
        z[s] = shade_spells(rng(0, 2 * i + 1), DAYS, s, "cross")
        o["main"][s] = {**row(z[s], s), "formula_count": formula_count(s)}
        o["toward_sun"][s] = row(shade_spells(rng(0, 2 * i + 2), DAYS, s, "along"), s)
    m = o["main"]
    # 作り直し5通り
    re = [{s: (lambda p: (100 * p.mean(), 100 * (p > .5).mean()))(part(shade_spells(rng(q, 2 * i + 1), DAYS, s, "cross"), DAYS)) for i, s in enumerate(SUNS)} for q in range(1, 6)]
    o["remake"] = {s: dict(shade_pct=span([r[s][0] for r in re]), over_half_pct=span([r[s][1] for r in re])) for s in SUNS}
    wcsv(RES / "remake.csv", [dict(remake=q + 1, sun_deg=s, shade_pct=r[s][0], over_half_pct=r[s][1]) for q, r in enumerate(re) for s in SUNS])
    # 太陽の高さを足す
    for k, s in ((7, 45), (8, 10)):
        o.setdefault("more_heights", {})[s] = {**row(shade_spells(rng(0, k), DAYS, s, "cross"), s), "formula_count": formula_count(s)}
    allh = {**m, **o["more_heights"]}
    wcsv(RES / "by_height.csv", [dict(sun_deg=s, **{k: allh[s][k] for k in ("shade_pct", "formula_shade_pct", "over_half_pct", "count", "formula_count", "none_pct", "whole_pct", "q10_pct", "median_pct", "q90_pct")}) for s in (60, 45, 30, 20, 10)])
    # 見る時間の長さ
    o["by_hours"] = {}
    for j, h in enumerate((.5, 2, 4)):
        o["by_hours"][h] = {s: P(part(shade_spells(rng(0, 11 + 3 * j + i), DAYS, s, "cross", hours=h), DAYS, 60 * h) > .5) for i, s in enumerate(SUNS)}
    o["by_hours"][1] = {s: m[s]["over_half_pct"] for s in SUNS}
    wcsv(RES / "by_hours.csv", [dict(hours=h, **{"over_half_sun%d_pct" % s: o["by_hours"][h][s] for s in SUNS}) for h in (.5, 1, 2, 4)])
    # 雲の置き方を変える
    G = lambda k: np.random.default_rng([NO, k]); sep = separate(G(99), 4000, 20.0); o["settings"] = {}
    ways = (("共通の決まり（別の種）", lambda s: shade_spells(G(98), DAYS, s, "cross"), DAYS), ("上下左右のまるい雲", lambda s: shade_spells(G(97), DAYS, s, "cross", shape="egg"), DAYS),
            ("雲どうしが重ならない", lambda s: shade_from(sep, s, "cross"), 4000), ("雲の大きさ半分", lambda s: shade_spells(G(96), DAYS, s, "cross", scale=.5), DAYS),
            ("雲の大きさ2倍", lambda s: shade_spells(G(95), DAYS, s, "cross", scale=2), DAYS), ("真上から見て5割の雲", lambda s: shade_spells(G(94), DAYS, s, "cross", cover=.5), DAYS))
    for name, f, runs in ways:
        o["settings"][name] = {s: (lambda p: dict(shade_pct=P(p), over_half_pct=P(p > .5)))(part(f(s), runs)) for s in SUNS}
    o["settings"]["太陽へ向かって流れる雲"] = {s: {k: o["toward_sun"][s][k] for k in ("shade_pct", "over_half_pct")} for s in SUNS}
    wcsv(RES / "by_setting.csv", [dict(setting=n, sun_deg=s, **v[s]) for n, v in o["settings"].items() for s in SUNS])
    # 大きさ半分・20度の100%を、別の種で5倍の日数で数える
    p = np.concatenate([part(shade_spells(G(200 + i), DAYS, 20, "cross", scale=.5), DAYS) for i in range(5)])
    o["half_size_sun20_100000days"] = dict(days=len(p), not_over_half=int((p <= .5).sum()))
    # とびとびに見る
    o["by_step"] = {"なし": {s: m[s]["over_half_pct"][0] for s in SUNS}}
    for dt in (2, 1, .5, .25):
        o["by_step"][dt] = {}
        for s in SUNS: p = by_steps(z[s], DAYS, dt).mean(1); o["by_step"][dt].update({s: float((p > .5).mean() * 100), "just_half_sun%d_pct" % s: float((p == .5).mean() * 100)})
    wcsv(RES / "by_step.csv", [dict(step_min=dt, **{"over_half_sun%d_pct" % s: o["by_step"][dt][s] for s in SUNS}, **{"just_half_sun%d_pct" % s: o["by_step"][dt]["just_half_sun%d_pct" % s] for s in SUNS}) for dt in (2, 1, .5, .25)])
    o["look_up_check"] = dict(zip(("mismatch", "looked"), same_by_look_up(rng(0, 30), "cross")))
    dump(o)
    edges = np.linspace(0, 100, 21); H = {s: np.histogram(100 * part(z[s], DAYS), edges)[0] / DAYS * 100 for s in SUNS}
    wcsv(DATA / "share_histogram.csv", [dict(share_from_pct=int(edges[i]), share_to_pct=int(edges[i + 1]), **{"days_sun%d_pct" % s: H[s][i] for s in SUNS}) for i in range(20)])

    # 図1：横から見た断面
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.5), sharey=True)
    for ax, s in zip(axes, SUNS):
        t = np.tan(np.radians(s))
        for x, w in ((.35, 1.1), (3.0, 1.7), (6.1, 1.3)):
            ax.add_patch(plt.Rectangle((x, 1), w, 1, color=BLUE, alpha=.45, lw=0))
        ax.plot([0, 2.6 / t], [0, 2.6], color=BROWN, lw=1.5)
        ax.plot([1 / t, 2 / t], [1, 2], color=ORANGE, lw=4, solid_capstyle="butt")
        ax.plot([1 / t, 2 / t], [.8, .8], color=INK, lw=1.2, marker="|")
        ax.text(1.5 / t if s < 60 else 1.25, .7, "%s km" % r2(1 / t), ha="center" if s < 60 else "left", va="top" if s < 60 else "center", fontsize=9)
        ax.plot(0, .05, "o", color=BROWN, ms=7, clip_on=False)
        ax.set_xlim(0, 7.8); ax.set_ylim(0, 2.8); ax.set_aspect("equal"); ax.set_title("太陽の高さ%d度" % s); ax.set_xlabel("人からの距離（km）")
    axes[0].set_ylabel("高さ（km）")
    fig.suptitle("太陽が低いほど、視線は雲のある高さを横に長く通る（青：雲、茶：太陽への視線、橙：雲の高さを通る所）", fontsize=11, y=1.0)
    save(fig, "a3757_section.png", SRC + "。雲の位置は説明のための例", y=0.0)
    # 図2：高さごとの割合
    hs = (60, 45, 30, 20, 10); fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, key, title in ((axes[0], "shade_pct", "日のかげる時間の割合（平均）"), (axes[1], "over_half_pct", "1時間の半分より長くかげる日の割合")):
        v = [allh[s][key] for s in hs]; ax.bar(range(5), [x[0] for x in v], color=BLUE, width=.6, yerr=bars(v), error_kw=EB, label="数えた値（1時間を20,000日）")
        for i, x in enumerate(v): ax.text(i, x[2] + 1.5, r2(x[0]) + "%", ha="center", fontsize=9)
        ax.set_xticks(range(5), ["%d度" % s for s in hs]); ax.set_xlabel("太陽の高さ"); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("%"); ax.set_title(title, fontsize=12)
    formula_lines(axes[0], [allh[s]["formula_shade_pct"] for s in hs])
    for ax in axes: ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); save(fig, "a3757_by_height.png", SRC)
    # 図3：日ごとの割合の散らばり
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    for ax, s in zip(axes, SUNS):
        ax.bar(edges[:-1] + 2.5, H[s], width=4.6, color=LIGHT, label="日の割合"); ax.axvline(50, color=INK, lw=1, ls="--", label="1時間の半分")
        ax.set_title("太陽の高さ%d度：半分より長い日 %s%%" % (s, r2(m[s]["over_half_pct"][0])), fontsize=11); ax.set_xlabel("1時間のうち、かげった時間（%）"); ax.set_xlim(0, 100)
    axes[0].set_ylabel("日の割合（%）"); axes[0].set_ylim(0, max(h.max() for h in H.values()) * 1.3); axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); save(fig, "a3757_day_spread.png", SRC)
    # 図4：置き方ごと
    names = [n for n in o["settings"] if n != "共通の決まり（別の種）"]; mk = dict(zip(names, "osDv^P"))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for n in names:
        ax.plot(range(3), [o["settings"][n][s]["over_half_pct"][0] for s in SUNS], color=ORANGE if "向かって" in n else GRAY, marker=mk[n], lw=1.3, ms=6, label=n)
    ax.plot(range(3), [m[s]["over_half_pct"][0] for s in SUNS], color=BLUE, marker="o", lw=2.6, label="主な場（円柱・横切る）")
    ax.set_xticks(range(3), ["%d度" % s for s in SUNS]); ax.set_xlim(-.2, 2.2); ax.set_ylim(0, 105); ax.set_xlabel("太陽の高さ"); ax.set_ylabel("半分より長くかげる日（%）")
    ax.set_title("増える向きは同じだが、値は雲の置き方で大きく動く"); ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, .5)); save(fig, "a3757_by_setting.png", SRC)
    print("%.0f秒" % (time.time() - t0), o["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
