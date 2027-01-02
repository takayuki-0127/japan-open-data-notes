"""4068 月の始まりを平均の長さで決めた表は、月の速さの変わり方まで入れた始まりと、何%の月で日が違うのか？（暦の合わせ方）

本当の始まり＝平均の時刻に6つの波を足した新月の時刻が入る日（この場の式の値という意味）。
平均の表＝29.530588861日ずつ足した時刻が入る日。400年に始まる4,947か月で、2つの日を比べる。乱数は使わない。
"""
import csv
import json
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
from common import (BLUE, DATA, FIELD_EXPECTED, GRAY, INK, LIGHT, MONTH, MOON_0, ORANGE, RES, SHIFT, day_of, field_check, month_table,
                    moon_mean, moon_numbers, moon_time, moon_time_fine, rounded, runs_of, save, sun_angle)

SRC = "出典：作成者が置いた架空の暦（記事4068）"
AVG_YEAR = 365.2425


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def months(shift=SHIFT, base=0, years=400):
    """base 年あとから years 年に始まる月：回の番号と、本当の始まりの日"""
    a = int(round(base * AVG_YEAR))
    k = moon_numbers(base + years)
    d = day_of(moon_time(k), shift)
    ok = (d >= a) & (d < a + years * AVG_YEAR)
    return k[ok], d[ok]


def pct(x):
    return 100.0 * float(np.mean(x))


def by_hand(k, d):
    """別の作り：平均の表を1か月ずつ足し算で進め、1日ずつ「この日に本当の新月があるか」を見る"""
    t = MOON_0 + MONTH * int(k[0]) + SHIFT
    table = []
    for _ in k:
        table.append(int(t // 1)); t += MONTH
    true = {int(v // 1) for v in moon_time(k) + SHIFT}
    return 100.0 * sum(v not in true for v in table) / len(table)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    k, d = months()
    late = day_of(moon_mean(k)) - d                     # 表の日−本当の日
    dl = moon_time(k) - moon_mean(k)                    # 本当の時刻−平均の時刻（日）
    wrong = late != 0
    out["main"] = {"months": len(k), "wrong_months": int(wrong.sum()), "wrong_percent": pct(wrong),
                   "table_1_day_early_percent": pct(late == -1), "table_1_day_late_percent": pct(late == 1),
                   "two_days_or_more": int((np.abs(late) > 1).sum()), "by_hand_percent": by_hand(k, d)}
    out["formula"] = {"mean_abs_days": float(np.abs(dl).mean()), "mean_abs_hours": float(np.abs(dl).mean() * 24),
                      "wrong_percent": 100 * float(np.abs(dl).mean()), "largest_abs_days": float(np.abs(dl).max()), "largest_abs_hours": float(np.abs(dl).max() * 24)}

    # ---- 決まりを変える ----
    s24 = []
    for h in range(24):
        k1, d1 = months(h / 24)
        s24.append({"boundary_shift_hours": h, "wrong_percent": pct(day_of(moon_mean(k1), h / 24) != d1)})
    write_csv(RES / "by_day_boundary.csv", s24)
    b5 = []
    for b in range(0, 2000, 400):
        k1, d1 = months(base=b)
        b5.append({"years": f"年{b + 1}〜{b + 400}", "months": len(k1), "wrong_percent": pct(day_of(moon_mean(k1)) != d1)})
    write_csv(RES / "by_400_years.csv", b5)
    dm = day_of(moon_mean(k))
    waves = []
    for t in range(7):
        z = moon_time(k, terms=t)
        waves.append({"waves": t, "wrong_percent": pct(day_of(z) != dm), "formula_percent": 100 * float(np.abs(z - moon_mean(k)).mean())})
    z = moon_time_fine(k)
    waves.append({"waves": 39, "wrong_percent": pct(day_of(z) != dm), "formula_percent": 100 * float(np.abs(z - moon_mean(k)).mean())})
    write_csv(RES / "by_waves.csv", waves)
    move = [{"table_moved_hours": h, "wrong_percent": pct(day_of(moon_mean(k) + h / 24) != d),
             "formula_percent": 100 * float(np.minimum(np.abs(dl - h / 24), 1).mean())} for h in range(-12, 13)]
    write_csv(RES / "table_moved.csv", move)
    alt = d[0] + np.floor(np.arange(len(k)) * 29.5 + 0.5).astype(int)
    alternate = [{"years": y, "months": n, "wrong_percent": pct(alt[:n] != d[:n])} for y, n in ((1, 12), (3, 37), (10, 124), (100, 1237))]
    write_csv(RES / "alternate_30_29.csv", alternate)
    out["day_boundary_24"] = {"min": min(r["wrong_percent"] for r in s24), "max": max(r["wrong_percent"] for r in s24)}
    out["by_400_years"], out["waves"], out["table_moved"], out["alternate"] = b5, waves, move, alternate

    # ---- 続き方 ----
    run = Counter(runs_of(wrong.astype(int).tolist(), 1))
    total = sum(run.values())
    p = wrong.mean()
    rr = [{"length_months": n, "runs": run[n], "percent": 100.0 * run[n] / total, "if_scattered_percent": 100 * float(p ** (n - 1) * (1 - p))} for n in (1, 2, 3, 4)]
    write_csv(RES / "runs_of_wrong_months.csv", rr)
    ok = runs_of(wrong.astype(int).tolist(), 0)
    out["runs"] = {"rows": rr, "longest_wrong": max(run), "longest_right": max(ok), "right_right_after_wrong_percent": pct(~wrong[1:][wrong[:-1]])}
    lag = [{"months_later": g, "both_wrong_percent": pct(wrong[g:][wrong[:-g]])} for g in range(1, 31)]
    write_csv(RES / "wrong_again_after.csv", lag)
    out["wrong_again_after"] = lag
    year = np.floor(d / AVG_YEAR).astype(int)
    per = np.bincount(year, wrong).astype(int)
    c = Counter(per.tolist())
    out["per_year"] = {"mean": float(per.mean()), "years": {str(n): c[n] for n in sorted(c)}}

    # ---- 数え足し：1年のどこで違うか ----
    start, _ = month_table()
    mon = (np.searchsorted(start.ravel(), d, side="right") - 1) % 12
    season = []
    for m in range(12):
        i = mon == m
        season.append({"month": m + 1, "months": int(i.sum()), "wrong_percent": pct(wrong[i]), "formula_percent": 100 * float(np.abs(dl[i]).mean()),
                       "table_early_percent": pct(late[i] == -1), "table_late_percent": pct(late[i] == 1), "mean_shift_hours": float(dl[i].mean() * 24)})
    write_csv(RES / "by_calendar_month.csv", season)
    out["by_month"] = season
    five = []
    for b in range(0, 2000, 400):
        k1, d1 = months(base=b)
        l1, m1 = day_of(moon_mean(k1)) - d1, np.floor((d1 % AVG_YEAR) / AVG_YEAR * 12).astype(int)      # 1年を12に等しく分けた近い月
        for name, ms in (("2〜5月ごろ", (1, 2, 3, 4)), ("8〜11月ごろ", (7, 8, 9, 10))):
            i = np.isin(m1, ms)
            five.append({"years": f"年{b + 1}〜{b + 400}", "part": name, "months": int(i.sum()), "table_early_percent": pct(l1[i] == -1),
                         "table_late_percent": pct(l1[i] == 1), "wrong_percent": pct(l1[i] != 0)})
    write_csv(RES / "direction_by_400_years.csv", five)
    out["direction_by_400_years"] = five
    quarter = np.floor(((sun_angle(moon_time(k)) + 45) % 360) / 90).astype(int)
    out["by_quarter"] = [{"quarter": n, "months": int((quarter == q).sum()), "wrong_percent": pct(wrong[quarter == q]),
                          "blocks_400": [pct((day_of(moon_mean(kk)) != dd)[np.floor(((sun_angle(moon_time(kk)) + 45) % 360) / 90).astype(int) == q])
                                         for kk, dd in (months(base=b) for b in range(0, 2000, 400))]}
                         for q, n in enumerate(("春の節目の前後", "夏の節目の前後", "秋の節目の前後", "冬の節目の前後"))]

    write_csv(DATA / "months.csv", [{"k": int(a), "true_day": int(b), "table_day": int(c_), "true_minus_mean_hours": float(e * 24)} for a, b, c_, e in zip(k, d, dm, dl)])

    # ---- 図1 ----
    n = 62
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(1, n + 1)
    ax.axhline(0, color=ORANGE, lw=2.2, label="平均の長さで決めた時刻")
    ax.plot(x, dl[:n] * 24, color=BLUE, lw=1.3, marker="o", ms=4, label="月の速さの変わり方まで入れた時刻")
    ax.scatter(x[wrong[:n]], dl[:n][wrong[:n]] * 24, s=95, facecolors="none", edgecolors=INK, lw=1.3, zorder=4, label="表と日が違う月")
    ax.set_ylim(-16, 21); ax.set_yticks([-12, -6, 0, 6, 12]); ax.set_xlim(0, n + 1); ax.set_xlabel("年1からの月（何か月目か）"); ax.set_ylabel("平均の時刻からのずれ（時間）")
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9.5); ax.set_title(f"始めの5年ほど（{n}か月）のずれと、日が違った{int(wrong[:n].sum())}か月")
    save(fig, "a4068_first_5_years.png", SRC)
    out["figure_1"] = {"months": n, "wrong": int(wrong[:n].sum())}

    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    h = np.linspace(-12, 12, 97)
    ax.plot(h, [100 * np.minimum(np.abs(dl - v / 24), 1).mean() for v in h], color=INK, ls=":", lw=1.6, label="式：ずれの大きさの平均から")
    ax.scatter([r["table_moved_hours"] for r in move], [r["wrong_percent"] for r in move], color=GRAY, s=34, zorder=3, label="表の時刻をずらして数えた値")
    ax.scatter([0], [out["main"]["wrong_percent"]], color=BLUE, s=80, zorder=4, label="もと（ずらさない）")
    ax.text(0, 21.5, f"{out['main']['wrong_percent']:.1f}%", ha="center", fontsize=11, color=BLUE)
    ax.set_ylim(0, 60); ax.set_xticks(range(-12, 13, 3)); ax.set_xlabel("平均の表の時刻をずらした時間（−は早める、＋は遅らせる）"); ax.set_ylabel("表と日が違う月（%）")
    ax.legend(frameon=False, loc="lower left"); ax.set_title("表の始まりの合わせ方を12時間外すと、半分の月で日が違う")
    save(fig, "a4068_table_moved.png", SRC)

    # ---- 図3 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    e, l = (np.array([r[f"table_{q}_percent"] for r in season]) for q in ("early", "late"))
    ax.bar(range(12), e, color=BLUE, width=0.65, label="表が1日早い")
    ax.bar(range(12), l, bottom=e, color=LIGHT, width=0.65, label="表が1日遅い")
    for i in range(12):
        ax.text(i, e[i] + l[i] + 0.7, f"{e[i] + l[i]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(12)); ax.set_xticklabels([f"{m}月" for m in range(1, 13)], fontsize=9.5); ax.set_ylim(0, 38); ax.set_ylabel("表と日が違う月（%）")
    ax.set_title("暦の何月に始まる月か"); ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9.5)
    ax = axes[1]
    ax.bar(np.arange(3) - 0.19, [r["percent"] for r in rr[:3]], width=0.36, color=BLUE, label="数えた値")
    ax.bar(np.arange(3) + 0.19, [r["if_scattered_percent"] for r in rr[:3]], width=0.36, color=GRAY, label="ばらばらに来たら（式）")
    for i, r in enumerate(rr[:3]):
        ax.text(i - 0.19, r["percent"] + 1.5, f"{r['percent']:.1f}", ha="center", fontsize=9.5); ax.text(i + 0.19, r["if_scattered_percent"] + 1.5, f"{r['if_scattered_percent']:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1か月だけ", "2か月続く", "3か月続く"]); ax.set_ylim(0, 115); ax.set_ylabel("続きの所のうちの割合（%）")
    ax.set_title("日が違う月の続き方"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    fig.tight_layout()
    save(fig, "a4068_season_and_runs.png", SRC)
    with open(RES / "a4068_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
