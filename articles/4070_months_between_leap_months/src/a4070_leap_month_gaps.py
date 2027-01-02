"""記事4070：節目の入らない月を閏月にしたときの、閏月から次の閏月までの月の数を、節目の決め方2通りで数える"""
import csv, json, time
from collections import Counter
from common import *

NO = 4070
SRC = f"出典：作成者が置いた架空の暦（記事{NO}）。日と月と太陽の動きは近い式の値"
HOURS = [h / 24 for h in range(24)]
BASES = (0, 400, 800, 1200, 1600)
KINDS = (("angle", "角度で分ける", BLUE, False), ("equal", "日数で等分する", ORANGE, True))
SPAN = range(28, 37)
r4 = lambda v: round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def leaps(equal=False, shift=SHIFT, base=0, years=YEARS, moon=moon_time, late=0.0, first=WINTER_0):
    """閏月の番号・節目ごとの月の番号・月ごとの節目の数・月の始まりの日。late は節目を遅らせる日数。
    等分で first を替えると、その節目から前後に等しく並べる"""
    k = moon_numbers(base + years, 6, 20); d = day_of(moon(k), shift); n = 12 * years + 1
    if equal:
        back = round((first - WINTER_0) / 30); m = float(sun_time(first + 360 * base)) + YEAR / 12 * (np.arange(n) - back)
    else:
        m = marks(n, first=WINTER_0 + 360 * base)
    return (*leap_months(d, day_of(m + late, shift)), d)


def table(lm):
    g = np.diff(lm); c = Counter(g.tolist()); n = len(g); top = max(c, key=c.get)
    return {"leap_months": len(lm), "gaps": n, "count": {str(q): c[q] for q in sorted(c)}, "pct": {str(q): r4(100 * c[q] / n) for q in sorted(c)}, "shortest": int(g.min()), "longest": int(g.max()), "mean": r4(g.mean()), "most_often": int(top), "most_often_pct": r4(100 * c[top] / n)}


def by_hand(equal):
    """別の作り：新月と節目を時刻の順に1つの列に並べ、頭から読んで、月ごとに節目を数える"""
    k = moon_numbers(YEARS, 6, 20); ev = [(math.floor(t + SHIFT), 0, i) for i, t in enumerate(moon_time(k).tolist())] + [(math.floor(t + SHIFT), 1, i) for i, t in enumerate(marks(12 * YEARS + 1, equal=equal).tolist())]
    ev.sort(); now, held, winters, out = None, {}, [], []
    for _, kind, i in ev:
        if kind == 0: now = i; held[i] = 0
        else:
            held[now] += 1
            if i % 12 == 0: winters.append(now)
    for a, b in zip(winters, winters[1:]):
        if b - a == 13: out.append(min(m for m in range(a + 1, b) if held[m] == 0))
    return out


def main():
    t0 = time.time(); fc = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}, "formula_mean_gap": r4(MONTH / (YEAR / 12 - MONTH) + 1), "main": {}, "checks": {}}
    rows, keep, places = [], {}, {}
    for key, name, _, eq in KINDS:
        lm, at, held, d = leaps(eq); keep[key] = (lm, at, held, d); o = out["main"][key] = table(lm)
        a, b = at[0], at[-1]; none = [m for m in range(a + 1, b) if held[m] == 0]; o["months_without_mark"] = len(none); o["without_mark_but_not_leap"] = len(set(none) - set(lm.tolist())); o["months_with_two_marks"] = int((held[a:b] == 2).sum())
        g = np.diff(none); o["if_every_such_month_is_leap"] = {"gaps": len(g), "count": {str(q): c for q, c in sorted(Counter(g.tolist()).items())}, "gap_6_or_less": int((g <= 6).sum())}
        w = at[::12]; place = np.array([int(q - w[np.searchsorted(w, q, side="right") - 1]) for q in lm]); places[key] = place
        o["place_after_winter_month"] = {str(q): int((place == q).sum()) for q in range(1, 13)}; o["place_4_to_10"] = [int(((place >= 4) & (place <= 10)).sum()), r4(100 * ((place >= 4) & (place <= 10)).mean())]
        gp = np.diff(lm); o["place_of_first_by_gap"] = {n: {str(q): int((place[:-1][f(gp)] == q).sum()) for q in range(1, 13) if (place[:-1][f(gp)] == q).any()} for n, f in (("28_to_30", lambda v: v <= 30), ("31_to_34", lambda v: (v > 30) & (v < 35)), ("35_to_36", lambda v: v >= 35))}
        o["next_gap_after_short"] = {str(q): c for q, c in sorted(Counter(gp[1:][gp[:-1] <= 30].tolist()).items())}
        z = []
        for base in BASES:
            for h, sh in enumerate(HOURS):
                t = table(leaps(eq, sh, base)[0]); z.append((base, h, t)); rows.append([name, base + 1, base + 400, h, t["leap_months"], t["shortest"], t["longest"], t["most_often"], t["most_often_pct"], t["mean"]] + [t["count"].get(str(q), 0) for q in SPAN])
        f = lambda t: {"shortest": {str(q): c for q, c in sorted(Counter(x["shortest"] for x in t).items())}, "longest": {str(q): c for q, c in sorted(Counter(x["longest"] for x in t).items())}, "most_often": {str(q): c for q, c in sorted(Counter(x["most_often"] for x in t).items())}, "most_often_pct": [min(x["most_often_pct"] for x in t), max(x["most_often_pct"] for x in t)], "mean": [min(x["mean"] for x in t), max(x["mean"] for x in t)],
                       "pct_by_gap": {str(q): [min(x["pct"].get(str(q), 0.0) for x in t), max(x["pct"].get(str(q), 0.0) for x in t)] for q in SPAN}}
        o["hours_24"] = f([t for b0, _, t in z if b0 == 0]); o["hours_with_28_months"] = [h for b0, h, t in z if b0 == 0 and t["shortest"] == 28]; o["blocks_5"] = f([t for _, h, t in z if h == 9]); o["all_120"] = f([t for _, _, t in z])
        c = out["checks"][key] = {"marks_15_minutes_late": table(leaps(eq, late=15 / 1440)[0]), "marks_15_minutes_early": table(leaps(eq, late=-15 / 1440)[0]), "mean_moon_table": table(leaps(eq, moon=moon_mean)[0]), "finer_moon_formula": table(leaps(eq, moon=moon_time_fine)[0]), "years_2000": table(leaps(eq, years=2000)[0])}
        if eq: c.update({f"from_{n}": table(leaps(True, first=a0)[0]) for n, a0 in (("spring", 720.0), ("summer", 810.0), ("autumn", 900.0))})
        mine = by_hand(eq); o["check_by_hand"] = {"leap_months": len(mine), "same": mine == lm.tolist()}
    m = np.diff(marks(13)); out["days_between_marks_year1"] = [r4(v) for v in m]; out["shortest_longest_between_marks"] = [r4(m.min()), r4(m.max())]; out["equal_between_marks"] = r4(YEAR / 12); out["longest_shortest_round"] = [r4(v) for v in (np.diff(moon_time(moon_numbers())).min(), np.diff(moon_time(moon_numbers())).max())]
    write(RES / "settings_120.csv", ["節目の決め方", "始めの年", "終わりの年", "区切り（時間）", "閏月の数", "最短（か月）", "最長（か月）", "いちばん多い間（か月）", "その割合（%）", "平均（か月）"] + [f"{q}か月の数" for q in SPAN], rows)
    write(RES / "gaps.csv", ["間（か月）", "角度で分ける（回）", "角度で分ける（%）", "日数で等分する（回）", "日数で等分する（%）"], [[q] + [v for key in ("angle", "equal") for v in (out["main"][key]["count"].get(str(q), 0), out["main"][key]["pct"].get(str(q), 0.0))] for q in SPAN])
    data = []
    for key, name, _, _ in KINDS:
        lm, _, _, d = keep[key]; g = np.diff(lm); y = np.searchsorted(year_starts(YEARS + 1), d[lm], side="right")
        data += [[name, i + 1, int(y[i]), int(d[q]), int(places[key][i]), int(g[i]) if i < len(g) else ""] for i, q in enumerate(lm)]
    write(DATA / "leap_months.csv", ["節目の決め方", "何番目の閏月か", "始まる年", "始まりの日の番号", "冬の節目の月から何か月目か", "次の閏月までの間（か月）"], data)

    # 図1：間の割合（区切り24通りの幅を線で）
    fig, ax = plt.subplots(figsize=(9.4, 4.8)); x = np.array(SPAN)
    for j, (key, name, col, _) in enumerate(KINDS):
        o = out["main"][key]; y = [o["pct"].get(str(q), 0.0) for q in x]; r = np.array([o["hours_24"]["pct_by_gap"][str(q)] for q in x]); p = x + (j - .5) * .4
        ax.bar(p, y, .38, color=col, label=name); on = r[:, 1] > 0; ax.vlines(p[on], r[on, 0], r[on, 1], color=INK, lw=1.3, label="区切り24通りの幅" if j else None)
        for a, w, top in zip(p, y, np.maximum(r[:, 1], y)):
            if w: ax.text(a, top + .8, f"{round_half_up(w, 1)}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xlabel("閏月から次の閏月までの間（か月、番号の差）"); ax.set_ylabel("間の割合（%）"); ax.set_ylim(0, 62); ax.legend(loc="upper left"); ax.set_title("閏月の間：平均は同じ約33.6か月でも、散らばり方が違う（年1〜400）"); save(fig, f"a{NO}_gaps.png", SRC + "。棒と数字は区切り9時間の値")

    # 図2：閏月の並び（始めの60年）
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.4), sharex=True)
    for ax, (key, name, col, _) in zip(axes, KINDS):
        lm, _, _, d = keep[key]; q = d[lm] / 365.2425; g = np.diff(lm); n = int((q < 60).sum())
        for i in range(n):
            ax.plot([q[i], q[i + 1]], [0, 0], color=GRAY, lw=1); ax.text((q[i] + q[i + 1]) / 2, .22, str(g[i]), ha="center", fontsize=10, color=INK, clip_on=True) if (q[i] + q[i + 1]) / 2 < 60 else None
        ax.scatter(q[:n + 1], [0] * (n + 1), s=55, color=col, zorder=3); ax.set_xlim(-.8, 61.2); ax.set_ylim(-.5, .75); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_title(f"{name}（点が閏月、数字は次の閏月までの月の数）", fontsize=11.5, loc="left")
    axes[1].set_xlabel("年1の始まりからの年数"); fig.tight_layout(); save(fig, f"a{NO}_first_60_years.png", SRC)

    # 図3：閏月の入る場所
    fig, ax = plt.subplots(figsize=(9.4, 4.5)); x = np.arange(1, 13)
    for j, (key, name, col, _) in enumerate(KINDS):
        y = [out["main"][key]["place_after_winter_month"][str(q)] for q in x]; ax.bar(x + (j - .5) * .4, y, .38, color=col, label=name)
        for a, w in zip(x, y): ax.text(a + (j - .5) * .4, w + .4, str(w), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xlabel("冬の節目の入る月から数えて何か月目が閏月か"); ax.set_ylabel("閏月の数（400年で148）"); ax.set_ylim(0, 33); ax.legend(loc="upper left"); ax.set_title("閏月の入る場所：角度で分けると4〜10か月目に集まる（年1〜400）"); save(fig, f"a{NO}_places.png", SRC)
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({q: v for q, v in out.items() if q != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"], "%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
