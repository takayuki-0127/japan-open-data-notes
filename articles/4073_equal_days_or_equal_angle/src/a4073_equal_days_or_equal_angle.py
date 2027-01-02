"""4073 1年を24に分けた節目を、日数で等しく分けた日と太陽の角度で分けた日とで比べ、2日以上違う節目を数える（暦の合わせ方）"""
import csv, json, time
from common import *
NO, PARTS = 4073, 24
SRC = "出典：作成者が置いた架空の暦（記事4073）"
STARTS = (("winter", "冬の節目から", 630.0), ("summer", "夏の節目から", 810.0), ("spring", "春の節目から", 720.0), ("autumn", "秋の節目から", 900.0))
r4 = lambda v: int(v) if isinstance(v, (int, np.integer)) else round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert {len(r) for r in csv.reader(open(path, encoding="utf-8"))} == {len(head)}


def both(first=630.0, years=YEARS, base=0, parts=PARTS, average=False, shift=SHIFT):
    """年ごと・節目ごとの、時刻の差（等分−角度、日）と、日付の差。どの年も始めの節目で時刻を合わせる。
    average=True は、1年の節目の時刻の差の平均が0になるように合わせる"""
    y = np.arange(base, base + years)[:, None]; i = np.arange(parts)[None, :]
    a = sun_time(first + 360.0 * y + 360.0 / parts * i); e = a[:, :1] + YEAR / parts * i
    if average:
        e = e - (e - a).mean(1, keepdims=True)
    return e - a, day_of(e, shift) - day_of(a, shift)


def summary(t, d, limit=2):
    ct, cd = (np.abs(t) >= limit).sum(1), (np.abs(d) >= limit).sum(1)
    tally = lambda c: {str(int(v)): int(n) for v, n in zip(*np.unique(c, return_counts=True))}
    return {"by_time_year1": int(ct[0]), "by_time_years": tally(ct), "by_time_mean": r4(ct.mean()),
            "by_date_mean": r4(cd.mean()), "by_date_min": int(cd.min()), "by_date_max": int(cd.max()), "by_date_years": tally(cd),
            "expected_by_date": r4((np.clip(np.abs(t) - limit + 1, 0, 1)).sum(1).mean()),
            "largest_year1_days": r4(np.abs(t[0]).max()), "largest_last_year_days": r4(np.abs(t[-1]).max()), "largest_date": int(np.abs(d).max())}


def by_bisect(angle):
    """別の作り：太陽の向きが angle になる時刻を、1日ずつ進めて挟み、半分ずつ狭めてさがす"""
    lo = math.floor((angle - 280.459) / SUN_SPEED - 365.5) - 5
    while sun_angle(lo + 1) < angle:
        lo += 1
    hi = lo + 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sun_angle(mid) < angle else (lo, mid)
    return hi


def more_terms(angle):
    """波の数と、長い年月でのゆっくりした変わり方を足した式で、太陽の向きが angle になる時刻"""
    angle = np.asarray(angle, dtype=float); t = (angle - 280.459) / SUN_SPEED - 365.5
    for _ in range(15):
        n = t + 365.5; c = n / 36525; g = (357.52911 + 35999.05029 * c - 0.0001537 * c * c) * RAD
        a = (280.46646 + 36000.76983 * c + 0.0003032 * c * c + (1.914602 - 0.004817 * c) * np.sin(g) + 0.019993 * np.sin(2 * g)
             + 0.000289 * np.sin(3 * g) - 0.00569 - 0.00478 * np.sin((125.04 - 1934.136 * c) * RAD))
        t = t - (a - angle) / SUN_SPEED
    return t


def main():
    t0 = time.time(); out = {}; i24 = np.arange(PARTS)
    T, D = {}, {}
    for key, _, first in STARTS:
        T[key], D[key] = both(first); out[key] = summary(T[key], D[key])
    T["average"], D["average"] = both(average=True); out["average"] = summary(T["average"], D["average"])
    t, d = T["winter"], D["winter"]
    out["winter_diff_year1_days"] = [r4(v) for v in t[0]]
    out["winter_marks_2days_by_time"] = {"year1": np.flatnonzero(np.abs(t[0]) >= 2).tolist(), "year400": np.flatnonzero(np.abs(t[-1]) >= 2).tolist()}
    # 1日の区切り24通り、400年ずつ5つ
    q = [summary(*both(shift=h / 24)) for h in range(24)]
    out["cuts24"] = {"by_date_mean": [min(v["by_date_mean"] for v in q), max(v["by_date_mean"] for v in q)],
                     "by_date_min": min(v["by_date_min"] for v in q), "by_date_max": max(v["by_date_max"] for v in q)}
    out["blocks5"] = [{"from_year": b + 1, **summary(*both(base=b))} for b in (0, 400, 800, 1200, 1600)]
    # 何日以上を数えるか
    out["limits"] = []
    for lim in (0.5, 1, 1.5, 2, 2.5, 3):
        ct = (np.abs(t) >= lim).sum(1)
        out["limits"].append({"limit_days": lim, "by_time_min": int(ct.min()), "by_time_max": int(ct.max()), "by_time_mean": r4(ct.mean()),
                              "by_date_mean": r4((np.abs(d) >= lim).sum(1).mean()) if lim == int(lim) else None})
    # いくつに分けるか
    out["parts"] = []
    for p in (4, 12, 24, 72):
        a, b = both(parts=p); s = summary(a, b); out["parts"].append({"parts": p, "by_time_year1": s["by_time_year1"], "by_time_pct_year1": r4(100.0 * s["by_time_year1"] / p), "by_date_mean": s["by_date_mean"], "by_date_pct": r4(100 * float((np.abs(b) >= 2).mean()))})
    # 毎年は合わせず、年1から日数で並べ続ける
    a = marks(PARTS * YEARS, PARTS); e = marks(PARTS * YEARS, PARTS, True)
    out["no_reset"] = summary((e - a).reshape(YEARS, PARTS), (day_of(e) - day_of(a)).reshape(YEARS, PARTS))
    # 節目ごとの、日付の差の割合
    rows = []
    for i in range(PARTS):
        c = [100.0 * float((np.abs(d[:, i]) == v).mean()) for v in range(4)]
        rows.append([i, i * 15, r4(t[0, i]), r4(t[-1, i])] + [r4(v) for v in c] + [r4(c[2] + c[3]), "遅い" if t[0, i] > 0 else "同じ" if i == 0 else "早い"])
    write(RES / "by_mark.csv", ["mark", "angle_from_winter_deg", "diff_year1_days", "diff_year400_days", "date_diff0_pct", "date_diff1_pct", "date_diff2_pct", "date_diff3_pct", "date_2days_or_more_pct", "equal_days_side"], rows)
    out["always_2days_by_date"] = [r[0] for r in rows if r[8] == 100.0]
    out["sometimes_2days_by_date"] = [r[0] for r in rows if 0 < r[8] < 100]
    out["never_2days_by_date"] = [r[0] for r in rows if r[8] == 0]
    out["same_date_pct"] = r4(100.0 * float((d == 0).mean()))
    # 時刻では2日未満なのに、日付では2日以上になった節目
    x = np.abs(t); under = x < 2
    out["under2_by_time_but_2_by_date_per_year"] = r4(float((under & (np.abs(d) >= 2)).sum(1).mean()))
    out["over2_by_time_but_under2_by_date_per_year"] = r4(float((~under & (np.abs(d) < 2)).sum(1).mean()))
    # 節目の間の長さ
    g = np.diff(sun_time(630.0 + 15.0 * np.arange(25))); out["gaps_year1_days"] = {"shortest": r4(g.min()), "longest": r4(g.max()), "equal": r4(YEAR / 24)}
    # 項を増やした式
    out["more_terms"] = []
    for b in (0, 400, 800, 1200, 1600):
        f = more_terms(630.0 + 360.0 * np.arange(b, b + YEARS)[:, None] + 15.0 * i24[None, :]); e = f[:, :1] + YEAR / PARTS * i24; v = summary(e - f, day_of(e) - day_of(f))
        v = {k: v[k] for k in ("by_time_year1", "by_time_years", "by_date_mean", "largest_year1_days")}
        if b == 0: v["largest_gap_from_main_year1_minutes"] = r4(float(np.abs(f[0] - sun_time(630.0 + 15.0 * i24)).max() * 1440))
        out["more_terms"].append({"from_year": b + 1, **v})
    # 別の作り
    y3 = [0, 199, 399]; w = np.array([[by_bisect(630 + 360 * y + 15 * i) for i in range(PARTS)] for y in y3])
    e = w[:, :1] + YEAR / PARTS * np.arange(PARTS); dd = (np.floor(e + SHIFT) - np.floor(w + SHIFT)).astype(int)
    out["another_way"] = {"years": [y + 1 for y in y3], "largest_time_gap_seconds": r4(float(np.abs((e - w) - t[y3]).max() * 86400)), "date_mismatches": int((dd != d[y3]).sum())}
    write(DATA / "counts_by_year.csv", ["year", "winter_by_time", "winter_by_date", "spring_by_time", "spring_by_date", "average_by_time", "average_by_date"],
          [[y + 1] + [int((np.abs(z[k][y]) >= 2).sum()) for k in ("winter", "spring", "average") for z in (T, D)] for y in range(YEARS)])

    # ---- 図1：年1のずれの曲線 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); i = np.arange(PARTS)
    ax.axhspan(-2, 2, color=LIGHT, alpha=.28, lw=0); ax.axhline(0, color=INK, lw=.8)
    ax.plot(i, t[0], color=ORANGE, lw=2.2, marker="o", ms=5, label="冬の節目でそろえる（主）")
    ax.plot(i, np.roll(T["spring"][0], 6), color=GRAY, lw=1.6, ls="--", marker="s", ms=3.5, label="春の節目でそろえる")
    ax.plot(i, T["average"][0], color=GRAY, lw=1.6, ls=":", marker="^", ms=4, label="24個の平均でそろえる")
    ax.set_xticks([0, 6, 12, 18]); ax.set_xticklabels(["冬の節目\n（0番目）", "春の節目\n（6番目）", "夏の節目\n（12番目）", "秋の節目\n（18番目）"])
    ax.set_ylabel("日数で等分した時刻−角度で分けた時刻（日）"); ax.set_title("どこでそろえるかで、2日（水色の帯）から出る節目の数が変わる（年1）")
    ax.set_ylim(-4.3, 5.6); ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.text(7, 2.62, "5個", color=ORANGE, ha="center", fontsize=12, fontweight="bold"); ax.text(9.5, -3.1, "春でそろえると11個", color=INK, ha="center", fontsize=10)
    save(fig, "a4073_gap_curve.png", SRC)
    # ---- 図2：節目ごとの日付の差 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); b = np.zeros(PARTS)
    for v, c, h in ((0, "#e9e8e4", None), (1, GRAY, None), (2, LIGHT, None), (3, BLUE, None)):
        z = np.array([r[4 + v] for r in rows]); ax.bar(i, z, bottom=b, color=c, width=.82, edgecolor="white", lw=.6, label=f"{v}日" if v else "同じ日"); b += z
    ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xticklabels(["冬\n0", "春\n6", "夏\n12", "秋\n18", "\n23"]); ax.set_xlabel("冬の節目から何番目の節目か")
    ax.set_ylabel("400年のうちの割合（%）"); ax.set_ylim(0, 100); ax.set_title("日付の差が毎年2日以上なのは5〜9番目。前後の節目は年による")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.2), title="2つの決め方の日付の差")
    save(fig, "a4073_date_gap_by_mark.png", SRC, y=-.12)
    # ---- 図3：1年の個数 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); ks = np.arange(4, 14)
    ct, cd = (np.abs(t) >= 2).sum(1), (np.abs(d) >= 2).sum(1)
    ax.bar(ks - .2, [(ct == k).sum() for k in ks], width=.38, color=GRAY, label="時刻で2日以上"); ax.bar(ks + .2, [(cd == k).sum() for k in ks], width=.38, color=BLUE, label="日付で2日以上")
    for k in ks:
        for o, c in ((-.2, ct), (.2, cd)):
            n = int((c == k).sum())
            if n: ax.text(k + o, n + 4, n, ha="center", fontsize=9)
    ax.set_xticks(ks); ax.set_xlabel("1年に、2日以上違う節目の数（個）"); ax.set_ylabel("年の数（400年）"); ax.set_ylim(0, 270)
    ax.set_title("時刻で数えると5・6個、日付で数えると7〜12個（冬の節目から）"); ax.legend(frameon=False)
    save(fig, "a4073_counts_per_year.png", SRC)
    finish(out, t0)


def finish(out, t0):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    assert out["field_check"]["all_equal"]
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
