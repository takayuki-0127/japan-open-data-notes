"""4123 影の向きを1度、長さを1cm読み違えるとき、長さで読む方が時刻のずれの小さい時間は昼の何%か"""
import csv, json, time
from common import *

SEED = 4123
SRC = "作成者が置いた架空の庭（北緯35度・棒1m）"
R4 = lambda x: round_half_up(x, 4)
MONTHS12 = (15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349)
SEASONS = (("夏", SUMMER), ("春", SPRING), ("冬", WINTER))


def both(cm=1.0, deg=1.0, phi=PHI, step=5.0, stick=STICK, blur=0.0):
    """全部の日と時刻で、両側に読み違えたうちの大きい方の時刻のずれ（分）。返り値：日、南中からの分、長さのずれ、向きのずれ"""
    d, h, dec, v = day_grid(step_min=step, phi=phi)
    if blur:                                   # 影の先を、ぼけの端で読んだうえで読み違える
        up = height_of(v)
        far, near = (stick / np.tan((up + s * blur) * RAD) + s2 * cm / 100 for s, s2 in ((-1, 1), (1, -1)))
    else:
        x = np.hypot(*shadow_tip(v, stick).T)
        far, near = x + cm / 100, x - cm / 100
    a = np.maximum(*[np.abs(angle_from_length(np.maximum(x, 1e-6), dec, phi, stick) - np.abs(h)) for x in (far, near)]) * 4
    b = np.zeros(len(h))
    g = np.arange(-125, 125.01, .25)
    for q in np.unique(d):
        m = d == q
        t = np.unwrap(shadow_turn_of(sun_vector(g, sun(q, g)[0], phi)) * RAD) / RAD
        t -= 360 * np.round(np.interp(0, g, t) / 360)
        c = np.interp(h[m], g, t)
        b[m] = np.maximum(np.abs(np.interp(c + deg, t, g) - h[m]), np.abs(np.interp(c - deg, t, g) - h[m])) * 4
    return d, h * 4, a, b


def summary(d, t, a, b):
    w = a < b
    return {"length_better_pct": R4(w.mean() * 100), "length_mean_min": R4(a.mean()), "turn_mean_min": R4(b.mean()), "better_mean_min": R4(np.minimum(a, b).mean()),
            **{f"{k}_pct": R4(w[d == q].mean() * 100) for k, q in (("summer", SUMMER), ("spring", SPRING), ("winter", WINTER))}}


def scattered(seed, n=100000):
    """読むたびに散る場合：長さは標準偏差1cm、向きは標準偏差1度"""
    rng = np.random.default_rng(seed)
    d, h = random_reads(rng, n)
    z = rng.normal(0, 1, (2, n))
    dec = sun(d, h)[0]
    x = np.hypot(*shadow_tip(sun_vector(h, dec)).T)
    a = np.abs(angle_from_length(np.maximum(x + z[0] * .01, 1e-6), dec) - np.abs(h)) * 4
    s = 1 / 15                                 # 前後4秒ずつの差から、1度あたりの時刻
    r = ((shadow_turn_of(sun_vector(h + s, dec)) - shadow_turn_of(sun_vector(h - s, dec)) + 180) % 360 - 180) / (2 * s)
    b = np.abs(z[1] / r) * 4
    return {"length_better_pct": R4((a < b).mean() * 100), "length_mean_min": R4(a.mean()), "turn_mean_min": R4(b.mean())}


def crosscheck(days=(15, 80, 172, 266, 356), every=30):
    """別の作り：高さと向きを三角の式から出し、読み違えた値になる時刻を半分ずつ狭めて探す"""
    p = PHI * RAD
    gap_a = gap_b = 0.0; n = 0; same = 0
    d, t, a, b = both()
    for q, tt, aa, bb in zip(d, t, a, b):
        if q not in days or round(tt) % every:
            continue
        dec0 = float(sun(q, tt / 4)[0]) * RAD
        up = lambda m, de: math.sin(p) * math.sin(de) + math.cos(p) * math.cos(de) * math.cos(m / 4 * RAD)
        length = lambda m: math.sqrt(max(1 - up(m, dec0) ** 2, 0)) / max(up(m, dec0), 1e-9)

        def turn(m):
            de = float(sun(q, m / 4)[0]) * RAD
            # 影の向き＝太陽の反対。真北から東回り
            return math.atan2(math.cos(de) * math.sin(m / 4 * RAD), math.sin(p) * math.cos(de) * math.cos(m / 4 * RAD) - math.cos(p) * math.sin(de)) / RAD

        def find(f, want, lo, hi):
            for _ in range(45):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if f(mid) < want else (lo, mid)
            return (lo + hi) / 2

        m0 = abs(tt); x0 = length(m0)
        e = [abs((0.0 if x0 + s <= length(0) else find(length, x0 + s, 0, 479)) - m0) for s in (.01, -.01)]
        base = turn(tt)
        un = lambda m: base + (turn(m) - base + 180) % 360 - 180
        f = [abs(find(un, base + s, tt - 60, tt + 60) - tt) for s in (1, -1)]
        gap_a, gap_b = max(gap_a, abs(max(e) - aa)), max(gap_b, abs(max(f) - bb)); n += 1; same += int((max(e) < max(f)) == (aa < bb))
    return {"points": n, "max_gap_length_min": R4(gap_a), "max_gap_turn_min": R4(gap_b), "same_side_points": same}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    d, t, a, b = both()
    w = a < b; T = np.abs(t)
    out["main"] = summary(d, t, a, b)
    out["main"]["points"] = len(d); out["main"]["length_better_points"] = int(w.sum())
    # 決まりを変える
    rows = []
    for name, k in (("長さ1cm・向き1度（主）", {}), ("長さ0.5cm・向き1度", {"cm": .5}), ("長さ2cm・向き1度", {"cm": 2.0}), ("長さ3cm・向き1度", {"cm": 3.0}), ("長さ5cm・向き1度", {"cm": 5.0}),
                    ("長さ1cm・向き2度", {"deg": 2.0}), ("長さ1cm・向き0.5度", {"deg": .5}), ("長さ1cm・向き0.25度", {"deg": .25}), ("北緯26度", {"phi": 26.0}), ("北緯43度", {"phi": 43.0}),
                    ("棒0.5m", {"stick": .5}), ("棒2m", {"stick": 2.0}), ("2.5分おきの表", {"step": 2.5}), ("影の先のぼけの端で読んだうえで1cm・向き1度", {"blur": SUN_HALF})):
        rows.append({"case": name, **summary(*both(**k))})
    wcsv(RES / "by_rule.csv", rows)
    # 南中からの時間ごと
    B = ((0, 30), (30, 60), (60, 120), (120, 180), (180, 240), (240, 481))
    bt = []
    zb = both(blur=SUN_HALF)
    for lo, hi in B:
        m = (T >= lo) & (T < hi)
        bt.append({"from_noon_min": lo, "to_min": hi, "points": int(m.sum()), "length_better_pct": R4(w[m].mean() * 100), "length_mean_min": R4(a[m].mean()), "turn_mean_min": R4(b[m].mean()),
                   "length_with_blur_mean_min": R4(zb[2][m].mean()), "length_with_blur_better_pct": R4((zb[2] < zb[3])[m].mean() * 100)})
    wcsv(RES / "by_time.csv", bt)
    # 日ごと：長さの方がよくなる境
    db = []
    for q in DAYS:
        m = d == q
        g = T[m & ~w].max(); l = T[m & w].min()
        db.append({"day": int(q), "length_better_pct": R4(w[m].mean() * 100), "last_turn_better_min": R4(g), "first_length_better_min": R4(l)})
    wcsv(DATA / "by_day.csv", db)
    P = np.array([r["length_better_pct"] for r in db]); L = np.array([r["last_turn_better_min"] for r in db]); F = np.array([r["first_length_better_min"] for r in db])
    out["by_day"] = {"pct_low": R4(P.min()), "pct_low_day": int(DAYS[P.argmin()]), "pct_high": R4(P.max()), "pct_high_day": int(DAYS[P.argmax()]),
                     "last_turn_better_low": R4(L.min()), "last_turn_better_high": R4(L.max()), "first_length_better_low": R4(F.min()), "first_length_better_high": R4(F.max())}
    out["by_month"] = [{"month": i + 1, "day": q, "length_better_pct": db[q - 1]["length_better_pct"], "last_turn_better_min": db[q - 1]["last_turn_better_min"]} for i, q in enumerate(MONTHS12)]
    # 切りかえ
    cut = lambda m, c: float(np.where(T < c, b, a)[m].mean())
    allm = np.ones(len(d), bool); C = list(range(0, 241, 5))
    sw = [{"turn_until_min": c, "year_min": R4(cut(allm, c)), **{f"{k}_min": R4(cut(d == q, c)) for k, q in (("summer", SUMMER), ("spring", SPRING), ("winter", WINTER))}} for c in C]
    wcsv(RES / "by_switch.csv", sw)
    out["switch"] = {}
    for k in ("year", "summer", "spring", "winter"):
        r = min(sw, key=lambda r: r[f"{k}_min"])
        out["switch"][k] = {"best_turn_until_min": r["turn_until_min"], "mean_min": r[f"{k}_min"], "at_75_min": sw[C.index(75)][f"{k}_min"], "turn_only_min": R4(b[allm if k == "year" else d == dict(summer=SUMMER, spring=SPRING, winter=WINTER)[k]].mean()), "length_only_min": sw[0][f"{k}_min"]}
    bl = [(R4(np.where(T < c, zb[3], zb[2]).mean()), c) for c in C]
    out["switch_with_blur"] = {"best_turn_until_min": min(bl)[1], "mean_min": min(bl)[0], "at_75_min": bl[C.index(75)][0], "length_only_min": bl[0][0]}
    # 日と時刻の表
    wcsv(RES / "by_hour.csv", [{"season": n, "day": q, "minutes_after_noon": x, "length_min": R4(a[(d == q) & (np.abs(t - x) < .01)][0]), "turn_min": R4(b[(d == q) & (np.abs(t - x) < .01)][0])}
                               for n, q in SEASONS for x in (0, 30, 60, 90, 120, 180, 240)])
    # 読むたびに散る
    r = [scattered([SEED * 100 + i, 1]) for i in range(1, 6)]
    out["scattered"] = {"main": scattered([SEED, 1]), "remake_low": min(x["length_better_pct"] for x in r), "remake_high": max(x["length_better_pct"] for x in r)}
    out["crosscheck"] = crosscheck()
    json.dump(out, open(RES / "a4123_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # 図1
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (n, q) in zip(axes, SEASONS):
        m = d == q
        ax.plot(t[m] / 60, a[m], color=BLUE, lw=2, label="影の長さを1cm読み違える"); ax.plot(t[m] / 60, b[m], color=ORANGE, lw=2, label="影の向きを1度読み違える")
        ax.set_ylim(0, 24); ax.set_xlim(-7, 7); ax.set_title(f"{n}（{q}日目）", fontsize=12); ax.set_xlabel("南中からの時間（負は午前）")
    axes[0].set_ylabel("時刻のずれ（分）")
    hd, lb = axes[0].get_legend_handles_labels(); fig.legend(hd, lb, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.0), frameon=False)
    fig.suptitle("南中の近くでは長さが、離れると向きが大きく外れる", y=1.05); fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "a4123_by_hour.png", SRC + "。両側に読み違えたうちの大きい方。影の先のぼけは入れていない")
    # 図2：決まり
    pick = ("長さ0.5cm・向き1度", "長さ1cm・向き1度（主）", "長さ2cm・向き1度", "長さ3cm・向き1度", "長さ5cm・向き1度", "長さ1cm・向き2度", "長さ1cm・向き0.5度", "長さ1cm・向き0.25度")
    g = {x["case"]: x["length_better_pct"] for x in rows}
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); y = np.arange(len(pick))[::-1]
    ax.barh(y, [g[k] for k in pick], color=[BLUE if "主" in k else GRAY for k in pick])
    for yy, k in zip(y, pick):
        ax.text(g[k] + 1, yy, f"{round_half_up(g[k], 1):.1f}%", va="center", bbox=dict(fc="white", ec="none", pad=1))
    ax.axvline(50, color=INK, ls=":", lw=1, zorder=.5); ax.set_yticks(y, [k.replace("（主）", "") for k in pick]); ax.set_xlim(0, 100); ax.set_xlabel("長さで読む方がずれの小さい時間（読める時間に対する%）")
    ax.set_title("長さと向きを、どこまで細かく読めるかで割合が動く"); save(fig, "a4123_by_rule.png", SRC + "。青は長さ1cm・向き1度")
    # 図3：切りかえ
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); k = [x for x in sw if x["turn_until_min"] <= 180]
    ax.plot([x["turn_until_min"] for x in k], [x["year_min"] for x in k], "-", color=LIGHT, lw=3, label="南中の近くは向き、あとは長さ")
    ax.axhline(a.mean(), color=BLUE, lw=1.5, label="長さだけ"); ax.axhline(b.mean(), color=ORANGE, lw=1.5, label="向きだけ"); ax.axhline(np.minimum(a, b).mean(), color=INK, ls=":", label="いつもよい方を選べたとき")
    ax.set_ylim(0, 5.4); ax.set_xlim(0, 180); ax.set_xticks(range(0, 181, 30)); ax.set_xlabel("南中から何分までを向きで読むか"); ax.set_ylabel("時刻のずれの平均（分）")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .7)); ax.set_title("南中から75分までを向きで読むと、ずれは1.34分になる")
    save(fig, "a4123_switch.png", SRC + "。長さ1cm・向き1度、1年の平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
