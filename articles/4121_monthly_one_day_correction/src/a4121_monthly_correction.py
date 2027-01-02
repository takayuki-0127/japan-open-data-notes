"""4121 月に1日だけ調べた時計との差で影の時計を直すと、残るずれは何分か（月に1つの値・直線で結ぶ表）"""
import csv, json, time
from common import *

SEED = 4121
SRC = "作成者が置いた架空の庭の影の時計（乱数の種 4121）"
R4 = lambda x: round_half_up(x, 4)
MONTHS12 = (15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349)
AHEAD = sun(DAYS)[1]


def blocks(per=None):
    """1年の分け方。返り値：各区切りの始めの日の前の日、長さ"""
    if per is None:
        return np.r_[0, np.cumsum(MONTH_LEN)][:-1], np.array(MONTH_LEN)
    e = np.round(np.arange(per + 1) * 365 / per).astype(int)
    return e[:-1], np.diff(e)


def line(x, y):
    """調べた日どうしを直線で結ぶ。年の終わりは始めとつなぐ"""
    return np.interp(DAYS, np.r_[x - 365, x, x + 365], np.r_[y, y, y])


def draws(seed, n, sd=2.0, per=None, pick="random"):
    s, ln = blocks(per)
    rng = np.random.default_rng(seed)
    u, z = rng.random((n, len(s))), rng.normal(0, 1, (n, len(s))) * sd
    if pick == "random":
        x = s + 1 + np.floor(u * ln).astype(int)
    elif pick == "middle":
        x = np.broadcast_to(s + 1 + (ln - 1) // 2, u.shape)
    else:                                     # いつも1日目
        x = np.broadcast_to(s + 1, u.shape)
    return x, AHEAD[x - 1] + z, np.repeat(np.arange(len(s)), ln)


def tables(seed, n=4000, **k):
    """1通りずつの表。列：1つの値の平均・直線の平均・1つの値の最大・直線の最大。日ごとの残りの平均も返す"""
    x, y, g = draws(seed, n, **k)
    o, by_day = np.empty((n, 4)), np.zeros((2, 365))
    for i in range(n):
        a, b = np.abs(AHEAD - y[i][g]), np.abs(AHEAD - line(x[i], y[i]))
        o[i] = a.mean(), b.mean(), a.max(), b.max()
        by_day += a, b
    return o, by_day / n


def summary(o):
    raw = np.abs(AHEAD).mean()
    return {"one_mean_min": R4(o[:, 0].mean()), "one_half_width": R4(half_width(o[:, 0])),
            "line_mean_min": R4(o[:, 1].mean()), "line_half_width": R4(half_width(o[:, 1])),
            "one_max_min": R4(o[:, 2].mean()), "line_max_min": R4(o[:, 3].mean()),
            "line_better_pct": R4((o[:, 1] < o[:, 0] - 1e-12).mean() * 100), "line_not_better_tables": int((o[:, 1] >= o[:, 0] - 1e-12).sum()),
            "line_within_2min_pct": R4((o[:, 1] <= 2).mean() * 100), "one_within_2min_pct": R4((o[:, 0] <= 2).mean() * 100),
            "one_worse_than_none_pct": R4((o[:, 0] > raw).mean() * 100), "line_worse_than_none_pct": R4((o[:, 1] > raw).mean() * 100)}


def line_floor(sd=2.0):
    """式の見込み：結んだ線に残る調べのぶれの平均（分）。2つの調べの間を同じ割合で進むとする"""
    w = (np.arange(100000) + .5) / 100000
    return sd * math.sqrt(2 / math.pi) * float(np.sqrt(w ** 2 + (1 - w) ** 2).mean())


def parts():
    """進みを、速さの波の分と、通り道の傾きの分に分ける（分）"""
    g = (357.5 + 0.98560 * (DAYS - 1.0)) * RAD
    speed = -(1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) * 4
    return speed, AHEAD - speed


def crosscheck(n=200):
    """別の作り：表を1つずつ、日を1日ずつ、前後の調べた日を順に探して計算する"""
    x, y, _ = draws([SEED, 1], 4000)
    A, B = [], []
    for i in range(n):
        s, a, b = 0, 0.0, 0.0
        P = [(int(p), float(q)) for p, q in zip(x[i], y[i])]
        P = [(P[-1][0] - 365, P[-1][1])] + P + [(P[0][0] + 365, P[0][1])]
        for m, ln in enumerate(MONTH_LEN):
            for d in range(s + 1, s + ln + 1):
                t = float(AHEAD[d - 1])
                a += abs(t - P[m + 1][1])
                for (d0, v0), (d1, v1) in zip(P, P[1:]):
                    if d0 <= d <= d1:
                        b += abs(t - (v0 + (v1 - v0) * (d - d0) / (d1 - d0)))
                        break
            s += ln
        A.append(a / 365); B.append(b / 365)
    o = tables([SEED, 1])[0][:n]
    return {"tables": n, "one_other_way": R4(np.mean(A)), "one_this_way": R4(o[:, 0].mean()), "line_other_way": R4(np.mean(B)),
            "line_this_way": R4(o[:, 1].mean()), "max_gap_min": R4(max(np.abs(np.array(A) - o[:, 0]).max(), np.abs(np.array(B) - o[:, 1]).max()))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    speed, tilt = parts()
    out["no_correction"] = {"mean_min": R4(np.abs(AHEAD).mean()), "max_min": R4(np.abs(AHEAD).max())}
    out["parts"] = {"speed_wave_max_min": R4(np.abs(speed).max()), "path_tilt_max_min": R4(np.abs(tilt).max()),
                    "speed_wave_mean_min": R4(np.abs(speed).mean()), "path_tilt_mean_min": R4(np.abs(tilt).mean())}
    o, by_day = tables([SEED, 1])
    out["main"] = summary(o)
    rs = [summary(tables([SEED * 100 + i, 1])[0]) for i in range(1, 6)]
    out["remake"] = {f"{k}_{s}": f(r[k] for r in rs) for k in ("one_mean_min", "line_mean_min", "one_max_min", "line_max_min", "line_better_pct", "line_within_2min_pct")
                     for s, f in (("low", min), ("high", max))}
    out["remake"]["tables_where_line_not_better"] = sum(r["line_not_better_tables"] for r in rs)
    # 決まりを変える
    rows = [{"case": "月に1日・ぶれ2分（主）", "days_a_year": 12, "noise_min": 2.0, **out["main"]}]
    for q in (0.0, 1.0, 4.0, 8.0):
        rows.append({"case": f"月に1日・ぶれ{q:g}分", "days_a_year": 12, "noise_min": q, **summary(tables([SEED, 1], sd=q)[0])})
    rows.append({"case": "いつも月の真ん中の日", "days_a_year": 12, "noise_min": 2.0, **summary(tables([SEED, 1], pick="middle")[0])})
    rows.append({"case": "いつも月の1日目", "days_a_year": 12, "noise_min": 2.0, **summary(tables([SEED, 1], pick="first")[0])})
    for p in (4, 6, 24, 52, 365):
        for q in (2.0, 0.0):
            rows.append({"case": f"1年に{p}日・ぶれ{q:g}分", "days_a_year": p, "noise_min": q, **summary(tables([SEED, 1], n=2000, sd=q, per=p)[0])})
    wcsv(RES / "by_rule.csv", rows)
    out["line_formula_floor_min"] = R4(line_floor())
    out["every_day_formula_min"] = R4(2 * math.sqrt(2 / math.pi))
    # 比べる値（ぶれなし）
    s, ln = blocks()
    g = np.repeat(np.arange(12), ln)
    mm = np.array([AHEAD[g == i].mean() for i in range(12)])
    mid = s + (ln + 1) // 2
    e1, e2 = np.abs(AHEAD - mm[g]), np.abs(AHEAD - line(mid, AHEAD[mid - 1]))
    out["ideal"] = {"true_month_mean": {"mean_min": R4(e1.mean()), "max_min": R4(e1.max())},
                    "true_middle_day_line": {"mean_min": R4(e2.mean()), "max_min": R4(e2.max())}}
    # 月ごと
    mon = [{"month": i + 1, "ahead_first_day_min": R4(AHEAD[s[i]]), "middle_day": MONTHS12[i], "ahead_middle_day_min": R4(AHEAD[MONTHS12[i] - 1]),
            "ahead_last_day_min": R4(AHEAD[s[i] + ln[i] - 1]), "none_min": R4(np.abs(AHEAD[g == i]).mean()),
            "one_min": R4(by_day[0][g == i].mean()), "line_min": R4(by_day[1][g == i].mean())} for i in range(12)]
    wcsv(RES / "by_month.csv", mon)
    wcsv(DATA / "ahead_by_day.csv", [{"day": int(d), "ahead_min": R4(a), "speed_wave_min": R4(b), "path_tilt_min": R4(c), "left_one_min": R4(p), "left_line_min": R4(q)}
                                     for d, a, b, c, p, q in zip(DAYS, AHEAD, speed, tilt, by_day[0], by_day[1])])
    out["crosscheck"] = crosscheck()
    # 図1：平均にいちばん近い表
    k = int(np.abs(o[:, :2] - o[:, :2].mean(0)).sum(1).argmin())
    x, y, g = draws([SEED, 1], 4000)
    out["figure_table"] = {"number": k + 1, "one_min": R4(o[k, 0]), "line_min": R4(o[k, 1])}
    json.dump(out, open(RES / "a4121_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.axhline(0, color=GRAY, lw=.6)
    for i in range(12):
        ax.plot([s[i] + .5, s[i] + ln[i] + .5], [y[k][i]] * 2, color=GRAY, lw=3, label="月ごとに1つの値" if i == 0 else None)
    ax.plot(DAYS, line(x[k], y[k]), color=LIGHT, lw=3, label="調べた日どうしを直線で結ぶ")
    ax.plot(DAYS, AHEAD, color=INK, lw=1.5, label="本当の進み")
    ax.plot(x[k], y[k], "o", color="white", mec=INK, ms=6, label="調べた日（ぶれ2分）")
    ax.set_xlim(0, 366); ax.set_ylim(-20, 27); ax.set_xlabel("年の何日目か"); ax.set_ylabel("影の時計の進み（分）")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9.5)
    ax.set_title("月に1日だけ調べた差で作った表の例")
    save(fig, "a4121_example_table.png", SRC + "。4,000通りのうち、残るずれが2つの直し方とも平均にいちばん近い表")
    # 図2：調べる日の数
    by = {(r["days_a_year"], r["noise_min"]): r for r in rows if not r["case"].startswith("いつも")}
    P = (4, 6, 12, 24, 52, 365)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for j, (key, c, lab) in enumerate((("one_mean_min", GRAY, "区切りごとに1つの値"), ("line_mean_min", LIGHT, "直線で結ぶ"))):
        v = [by[(p, 2.0)][key] for p in P]
        ax.bar(np.arange(6) + (j - .5) * .38, v, .36, color=c, label=lab)
        for a, b in zip(np.arange(6) + (j - .5) * .38, v):
            ax.text(a, b + .08, f"{round_half_up(b, 2):.2f}", ha="center", fontsize=9.5)
    ax.axhline(line_floor(), color=INK, ls=":", lw=1.2, label="結んだ線に残る、調べのぶれの式の値（1.30分）")
    ax.set_xticks(range(6), ["4日", "6日", "12日\n（月に1日）", "24日", "52日", "365日\n（毎日）"]); ax.set_ylim(0, 5.6)
    ax.set_xlabel("1年に調べる日の数"); ax.set_ylabel("残るずれの平均（分）"); ax.legend(frameon=False)
    ax.set_title("調べる日を増やすと縮むが、調べのぶれの分は残る")
    save(fig, "a4121_by_days.png", SRC + "。調べのぶれ2分。4,000通り（12日以外は2,000通り）", y=-0.06)
    # 図3：調べのぶれ
    Q = (0.0, 1.0, 2.0, 4.0, 8.0)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(Q, [by[(12, q)]["one_mean_min"] for q in Q], "-o", color=GRAY, lw=2, label="月ごとに1つの値")
    ax.plot(Q, [by[(12, q)]["line_mean_min"] for q in Q], "-o", color=LIGHT, lw=2.5, label="直線で結ぶ")
    ax.axhline(np.abs(AHEAD).mean(), color=INK, ls=":", label="直さない（7.19分）")
    ax.set_ylim(0, 8); ax.set_xlim(-.2, 8.3); ax.set_xlabel("調べるときのぶれ（分）"); ax.set_ylabel("残るずれの平均（分）")
    ax.legend(frameon=False, loc="lower right"); ax.set_title("調べ方が粗いと、直す得は小さくなる（月に1日）")
    save(fig, "a4121_by_noise.png", SRC + "。4,000通りの平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
