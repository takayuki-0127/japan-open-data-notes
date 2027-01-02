"""4122 影の時計の台が東西に2度傾くのと南北に2度傾くのとで、時刻のずれは何分ずつか"""
import csv, json, time
from common import *

SEED = 4122
SRC = "作成者が置いた架空の庭の影の時計（北緯35度）"
R4 = lambda x: round_half_up(x, 4)
MONTHS12 = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
SEASONS = (("夏", SUMMER), ("春", SPRING), ("秋", AUTUMN), ("冬", WINTER))
SIDES = (("東", 90), ("西", 270), ("北", 0), ("南", 180))


def errors(grid, deg, toward, phi=PHI):
    return dial_error(tilted(grid[3], deg, toward), grid[1], phi=phi)


def stats(e, h):
    return {"mean_min": R4(np.abs(e).mean()), "max_min": R4(np.abs(e).max()), "bias_min": R4(e.mean()),
            "morning_min": R4(e[h < 0].mean()), "afternoon_min": R4(e[h > 0].mean())}


def formula(deg, toward, h, dec, phi=PHI):
    """小さな傾きの式（分）。東へ下がる分：4×(cos緯度＋sin緯度×tan向き×cos角度)、北へ下がる分：−4×tan向き×sin角度（どちらも1度あたり）"""
    e, n = deg * math.sin(toward * RAD), deg * math.cos(toward * RAD)
    t = np.tan(dec * RAD)
    return 4 * (e * (math.cos(phi * RAD) + math.sin(phi * RAD) * t * np.cos(h * RAD)) - n * t * np.sin(h * RAD))


def one_check(e):
    """1回だけ太陽の時刻と比べ、その差でいつも直す。調べる1回と使う1回の全部の組で、残りの平均と、悪くなる組の割合（%）"""
    s = np.sort(e); n = len(s)
    left = 2 * float((s * (2 * np.arange(n) - n + 1)).sum()) / n ** 2
    r = np.abs(e)                             # |使う−調べる| > |使う| となる、調べる側の個数
    worse = np.searchsorted(s, e - r - 1e-9, "left") + n - np.searchsorted(s, e + r + 1e-9, "right")
    return left, float(worse.sum()) / n ** 2 * 100


def stands(seed, sd=1.0, n=4000):
    """東西・南北とも標準偏差 sd 度のぶれで置いた台。台ごとの平均（分）"""
    _, h, _, v = day_grid(MONTHS12, 15.0)
    z = np.random.default_rng(seed).normal(0, sd, (n, 2))
    q, t = np.hypot(z[:, 0], z[:, 1]), np.arctan2(z[:, 0], z[:, 1]) / RAD
    return np.concatenate([np.abs(dial_error(tilted(v[None], q[i:i + 250, None], t[i:i + 250, None]), h[None])).mean(1) for i in range(0, n, 250)])


def crosscheck():
    """別の作り：台の東・北・上の向きを立体で回し、棒の先の影にいちばん近い目盛りを0.01度おきに探す"""
    d, h, dec, v = day_grid(MONTHS12, 30.0)
    fine = np.arange(-125, 125.0001, .01)
    mark = np.unwrap(np.arctan2(np.sin(fine * RAD) * math.sin(PHI * RAD), np.cos(fine * RAD)))
    c, s = math.cos(2 * RAD), math.sin(2 * RAD)
    res = {}
    for name, tow, axes in (("東", 90, ((c, 0, -s), (0, 1, 0), (s, 0, c))), ("北", 0, ((1, 0, 0), (0, c, -s), (0, s, c)))):
        E, N, U = map(np.array, axes)
        st = math.cos(PHI * RAD) * N + math.sin(PHI * RAD) * U
        got = []
        for x, hh in zip(v, h):
            p = st - (st @ U) / (x @ U) * x
            a = math.atan2(p @ E, p @ N)
            a += 2 * math.pi * round((np.interp(hh, fine, mark) - a) / (2 * math.pi))
            got.append((fine[np.abs(mark - a).argmin()] - hh) * 4)
        e = dial_error(tilted(v, 2.0, tow), h)
        res[name] = {"points": len(h), "other_way_mean": R4(np.abs(got).mean()), "this_way_mean": R4(np.abs(e).mean()), "max_gap_min": R4(np.abs(np.array(got) - e).max())}
    return res


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    G = day_grid(); d, h, dec, v = G
    E = {n: errors(G, 2.0, w) for n, w in SIDES}
    out["main"] = {n: stats(E[n], h) for n in E}
    ratio = lambda e: float((np.abs(e["東"]).mean() + np.abs(e["西"]).mean()) / (np.abs(e["北"]).mean() + np.abs(e["南"]).mean()))
    out["ratio"] = R4(ratio(E))
    out["over_5min_pct"] = {n: R4((np.abs(E[n]) > 5).mean() * 100) for n in E}
    out["formula"] = {"east_equinox_min": R4(8 * math.cos(PHI * RAD)),
                      **{n: {"mean_min": R4(np.abs(formula(2.0, w, h, dec)).mean()), "max_gap_min": R4(np.abs(formula(2.0, w, h, dec) - E[n]).max())} for n, w in SIDES}}
    # 決まりを変える
    rows = []
    for name, deg, phi, step in (("2度（主）", 2.0, PHI, 5.0), ("1度", 1.0, PHI, 5.0), ("3度", 3.0, PHI, 5.0), ("5度", 5.0, PHI, 5.0),
                                 ("2度・北緯26度", 2.0, 26.0, 5.0), ("2度・北緯43度", 2.0, 43.0, 5.0), ("2度・2.5分おきの表", 2.0, PHI, 2.5)):
        g = day_grid(step_min=step, phi=phi)
        e = {n: errors(g, deg, w, phi) for n, w in SIDES}
        rows.append({"case": name, **{f"{k}_mean_min": R4(np.abs(e[n]).mean()) for k, n in (("east", "東"), ("west", "西"), ("north", "北"), ("south", "南"))},
                     "east_max_min": R4(np.abs(e["東"]).max()), "north_max_min": R4(np.abs(e["北"]).max()), "ratio": R4(ratio(e))})
    wcsv(RES / "by_rule.csv", rows)
    # 傾く向き5度ごと
    W = np.arange(0, 360, 5); m = np.array([np.abs(errors(G, 2.0, float(w))).mean() for w in W])
    wcsv(DATA / "by_direction.csv", [{"toward_deg": int(w), "mean_min": R4(x)} for w, x in zip(W, m)])
    out["directions"] = {"mean_min": R4(m.mean()), "best_deg": int(W[m.argmin()]), "best_min": R4(m.min()), "worst_deg": int(W[m.argmax()]), "worst_min": R4(m.max()),
                         "within_5min_pct": R4((m <= 5).mean() * 100), "eight": {str(int(w)): R4(m[w // 5]) for w in range(0, 360, 45)}}
    # 月・時刻・日ごと
    mon = []
    for i, q in enumerate(MONTHS12):
        a, b = np.abs(E["東"][d == q]), np.abs(E["北"][d == q])
        mon.append({"month": i + 1, "day": int(q), "sun_ns_deg": R4(float(sun(q)[0])), "east_mean_min": R4(a.mean()), "east_max_min": R4(a.max()),
                    "north_mean_min": R4(b.mean()), "north_max_min": R4(b.max()), "ratio": R4(a.mean() / b.mean())})
    wcsv(RES / "by_month.csv", mon)
    wcsv(RES / "by_hour.csv", [{"season": n, "day": q, "hours_from_noon": int(x / 15), "east_min": R4(float(E["東"][(d == q) & (h == x)][0])),
                                "north_min": R4(float(E["北"][(d == q) & (h == x)][0]))} for n, q in SEASONS for x in (-60., -30., 0., 30., 60.)])
    day = {n: np.array([np.abs(E[n][d == q]).mean() for q in DAYS]) for n in ("東", "北")}
    rr = day["東"] / day["北"]
    out["by_day"] = {"east_low": R4(day["東"].min()), "east_high": R4(day["東"].max()), "north_low": R4(day["北"].min()), "north_high": R4(day["北"].max()),
                     "ratio_low": R4(rr.min()), "ratio_low_day": int(DAYS[rr.argmin()]), "days_north_larger": int((rr < 1).sum())}
    wcsv(DATA / "by_day.csv", [{"day": int(q), "east_mean_min": R4(a), "north_mean_min": R4(b)} for q, a, b in zip(DAYS, day["東"], day["北"])])
    # 1回だけ比べて直す（全部の組）
    out["one_check"] = {n: dict(zip(("before_min", "after_min", "worse_pct"), (R4(np.abs(E[n]).mean()), *map(R4, one_check(E[n]))))) for n in E}
    # ぶれて置いた台
    S = [stands([SEED, 1])] + [stands([SEED * 100 + i, 1]) for i in range(1, 6)]
    mm, ww = [float(x.mean()) for x in S], [float((x <= 5).mean() * 100) for x in S]
    out["stands"] = {"mean_min": R4(mm[0]), "within_5min_pct": R4(ww[0]), "remake_mean": [R4(min(mm[1:])), R4(max(mm[1:]))], "remake_within": [R4(min(ww[1:])), R4(max(ww[1:]))]}
    out["crosscheck"] = crosscheck()
    json.dump(out, open(RES / "a4122_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # 図1
    fig, ax = plt.subplots(figsize=(8, 4.3))
    v1, v2 = [np.abs(E[n]).mean() for n in E], [np.abs(E[n]).max() for n in E]; C = [BROWN, BROWN, PURPLE, PURPLE]
    ax.bar(np.arange(4) - .2, v1, .38, color=C); ax.bar(np.arange(4) + .2, v2, .38, color="white", edgecolor=C, lw=1.5)
    for i in range(4):
        ax.text(i - .2, v1[i] + .12, f"{round_half_up(v1[i], 2):.2f}", ha="center"); ax.text(i + .2, v2[i] + .12, f"{round_half_up(v2[i], 2):.2f}", ha="center")
    ax.set_xticks(range(4), [f"{n}が下がる" for n in E]); ax.set_ylabel("時刻のずれ（分）"); ax.set_ylim(0, 9.8)
    ax.set_title("台が2度傾いたときのずれ（塗り＝1年の平均、白抜き＝最大）")
    save(fig, "a4122_four_sides.png", SRC + "。1年365日、5分おきの全部の時刻")
    # 図2
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, n, c in zip(axes, ("東", "北"), (BROWN, PURPLE)):
        for (sn, q), ls in zip((SEASONS[0], SEASONS[1], SEASONS[3]), ("-", "--", ":")):
            k = d == q; ax.plot(h[k] / 15, E[n][k], color=c, ls=ls, lw=2, label=sn)
        ax.axhline(0, color=GRAY, lw=.6); ax.set_title(f"{n}が2度下がる", fontsize=12); ax.set_xlabel("南中からの時間（負は午前）"); ax.set_xlim(-7, 7); ax.set_ylim(-5, 10)
        ax.legend(frameon=False, ncol=3, loc="lower center" if n == "東" else "upper center")
    axes[0].set_ylabel("影の時計の進み（分）")
    fig.suptitle("東の傾きは一日中同じ向き、北の傾きは午前と午後で向きが変わる", y=1.02); fig.tight_layout()
    save(fig, "a4122_by_hour.png", SRC)
    # 図3
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(np.r_[W, 360], np.r_[m, m[0]], color=GRAY, lw=2)
    ax.plot([90, 270], m[[18, 54]], "o", color=BROWN, ms=9, label="東・西が下がる"); ax.plot([0, 180, 360], m[[0, 36, 0]], "o", color=PURPLE, ms=9, label="北・南が下がる", clip_on=False)
    ax.set_xticks(range(0, 361, 45), ["北", "北東", "東", "南東", "南", "南西", "西", "北西", "北"]); ax.set_xlim(0, 360); ax.set_ylim(0, 8.2)
    ax.set_xlabel("下がる側"); ax.set_ylabel("ずれの平均（分）"); ax.legend(frameon=False, ncol=2, loc="upper center"); ax.set_title("2度傾いた台のずれは、下がる向きで1.31〜6.60分")
    save(fig, "a4122_by_direction.png", SRC + "。傾く向きを5度ごとに72通り")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
