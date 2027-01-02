"""4114 まっすぐな棒のまわりに1時間15度ずつの目盛りを付けたとき、影の向きで読んだ時刻が15分より大きく外れる割合"""
import csv, json, time
from common import *

SRC = "作成者が置いた架空の庭（北緯35度・まっすぐ立てた棒。乱数は使っていない）"
R4 = lambda x: round_half_up(x, 4)
GRID = np.arange(-125, 125.01, 0.25)
MONTHS12 = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
SEASONS = (("夏", SUMMER), ("春", SPRING), ("冬", WINTER))


def turns(h, v):
    """影の向き（真北から東回りの度）。南へ回りこむ朝夕も、午前は負・午後は正のままつなぐ"""
    a = shadow_turn_of(v)
    a = np.where((a < -90) & (h > 60), a + 360, a)
    return np.where((a > 90) & (h < -60), a - 360, a)


def day_marks(day, phi=PHI):
    """その日の太陽の南北の向きで、太陽の時刻どおりに付けた印（GRID の時刻ごとの、影の向き）"""
    a = np.unwrap(shadow_turn_of(sun_vector(GRID, sun(day)[0], phi)) * RAD) / RAD
    return a - 360 * np.round(np.interp(0, GRID, a) / 360)


def miss(h, v, marks=None):
    """影の向きで読んだ時刻と太陽の時刻の差（分。正は進み）。marks を書かなければ1時間15度ずつの目盛り"""
    a = turns(h, v)
    return ((a if marks is None else np.interp(a, marks, GRID)) - h) * 4


def share(e, lim=15):
    return R4((np.abs(e) > lim).mean() * 100)


def table(name, phi=PHI, step=5.0, marks=None):
    d, h, _, v = day_grid(step_min=step, phi=phi)
    e = miss(h, v, marks); a = np.abs(e)
    row = {"case": name, "over15_year": share(e), "mean_year": R4(a.mean())}
    for n, q in SEASONS:
        m = d == q
        row |= {f"over15_{n}": share(e[m]), f"mean_{n}": R4(a[m].mean()), f"max_{n}": R4(a[m].max())}
    return row, d, h, e


def crosscheck():
    """別の作り：1点ずつ、太陽の高さと方位の式で影の向きを出し、15度で割って時刻にする（夏・春・冬の3日）"""
    out = {}
    for n, q in SEASONS:
        got = []
        for k in range(-96, 97):
            ha = k * 1.25; d = math.radians(float(sun(q, ha)[0])); p = math.radians(PHI); t = math.radians(ha)
            up = math.asin(math.sin(p) * math.sin(d) + math.cos(p) * math.cos(d) * math.cos(t))
            if math.degrees(up) <= LOW:
                continue
            c = (math.sin(p) * math.sin(up) - math.sin(d)) / (math.cos(p) * math.cos(up))   # 真南からの角度
            turn = math.degrees(math.acos(max(-1, min(1, c))))
            got.append(abs(turn / 15 * 60 - abs(ha) * 4))
        out[n] = {"points": len(got), "over15_points": sum(x > 15 for x in got), "over15_pct": R4(100 * sum(x > 15 for x in got) / len(got)), "mean": R4(sum(got) / len(got)), "max": R4(max(got))}
    return out


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    main_row, d, h, e = table("1時間15度ずつ"); a = np.abs(e)
    out["main"] = main_row
    out["points"] = {n: int((d == q).sum()) for n, q in SEASONS} | {"1年": len(d)}
    out["within15_points_summer"] = int((a[d == SUMMER] <= 15).sum())
    out["by_limit"] = [{"limit_min": L, "year": share(e, L)} | {n: share(e[d == q], L) for n, q in SEASONS} for L in (5, 15, 30, 60)]
    rows = [main_row, table("2.5分おきの表", step=2.5)[0], table("北緯26度", 26.0)[0], table("北緯43度", 43.0)[0]]
    for n, q in SEASONS:
        rows.append(table(f"{n}の1日で付けた印", marks=day_marks(q))[0])
    wcsv(RES / "by_rule.csv", rows)
    hh = np.array([-60, -45, -30, -15, 0, 15, 30, 45, 60.0])
    out["signed_by_hour"] = [{"season": n} | {f"{x / 15:+.0f}h": R4(y) for x, y in zip(hh, miss(hh, sun_vector(hh, sun(q)[0])))} for n, q in SEASONS]

    # 1日ごと
    by_day = [{"day": int(q), "over15_pct": share(e[d == q]), "over30_pct": share(e[d == q], 30), "mean_min": R4(a[d == q].mean()), "max_min": R4(a[d == q].max())} for q in DAYS]
    wcsv(DATA / "by_day.csv", by_day)
    p15 = np.array([r["over15_pct"] for r in by_day]); p30 = np.array([r["over30_pct"] for r in by_day])
    front, back = p15[:172], p15[171:]
    out["lowest_days"] = {"first_half": {"day": int(front.argmin()) + 1, "pct": R4(front.min())}, "second_half": {"day": int(back.argmin()) + 172, "pct": R4(back.min())},
                          "highest": {"day": int(p15.argmax()) + 1, "pct": R4(p15.max())},
                          "days_below_winter_day": int((p15 < p15[WINTER - 1]).sum()), "days_over_90pct": int((p15 > 90).sum()), "days_below_10pct": int((p15 < 10).sum())}
    _, d2, h2, e2 = table("", step=2.5)
    q15 = np.array([(np.abs(e2[d2 == q]) > 15).mean() * 100 for q in DAYS])
    out["lowest_days_2_5min_grid"] = {"first_half": {"day": int(q15[:172].argmin()) + 1, "pct": R4(q15[:172].min())}, "second_half": {"day": int(q15[171:].argmin()) + 172, "pct": R4(q15[171:].min())}}
    a_day = np.array([r["mean_min"] for r in by_day])
    out["smallest_mean_day"] = {"day": int(a_day.argmin()) + 1, "mean_min": R4(a_day.min())}
    wcsv(RES / "by_month.csv", [{"month": i + 1, "day": int(q), "over15_pct": R4(p15[q - 1]), "over30_pct": R4(p30[q - 1]), "mean_min": by_day[q - 1]["mean_min"], "max_min": by_day[q - 1]["max_min"]} for i, q in enumerate(MONTHS12)])

    # 印をどの1日に合わせると、1年の割合がいちばん小さいか（365通り）
    v = sun_vector(h, sun(d, h)[0]); tu = turns(h, v)
    s = np.array([(np.abs(np.interp(tu, day_marks(q), GRID) - h) * 4 > 15).mean() * 100 for q in DAYS])
    m = np.array([(np.abs(np.interp(tu, day_marks(q), GRID) - h) * 4).mean() for q in DAYS])
    out["one_day_marks_365"] = {"best_day": int(s.argmin()) + 1, "best_over15": R4(s.min()), "worst_day": int(s.argmax()) + 1, "worst_over15": R4(s.max()),
                                "days_better_than_even": int((s < main_row["over15_year"]).sum()), "best_mean_day": int(m.argmin()) + 1, "best_mean": R4(m.min()),
                                "days_better_mean_than_even": int((m < main_row["mean_year"]).sum())}
    keep = {}
    for n, q in SEASONS:       # その日に付けた印を、後の日と秋の日に使う
        x = np.abs(np.interp(tu, day_marks(q), GRID) - h) * 4
        keep[n] = {f"{k}_days_later": share(x[d == (q + k - 1) % 365 + 1]) for k in (10, 20, 30, 60, 90)}
        z = np.array([(x[d == k] > 15).mean() * 100 for k in DAYS])
        keep[n] |= {"days_below_10pct": int((z < 10).sum()), "autumn_day": R4(z[AUTUMN - 1])}
    out["one_day_marks_later"] = keep
    out["crosscheck"] = crosscheck()
    json.dump(out, open(RES / "a4114_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：1日ごとの割合
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(DAYS, p15, color=ORANGE, lw=2.2); ax.set_xlim(1, 365); ax.set_ylim(0, 105)
    for n, q, dy, ha in (("春", SPRING, -9, "left"), ("夏", SUMMER, -9, "center"), ("冬", WINTER, 5, "right")):
        ax.plot(q, p15[q - 1], "o", color=INK, ms=6); ax.text(q + (4 if ha == "left" else 0), p15[q - 1] + dy, f"{n} {round_half_up(p15[q - 1], 1)}%", ha=ha)
    for k, x, ha in (("first_half", 14, "left"), ("second_half", -14, "right")):
        r = out["lowest_days"][k]; ax.plot(r["day"], r["pct"], "o", mfc="white", mec=INK, ms=7); ax.text(r["day"] + x, r["pct"] - 1, f"{r['day']}日目 {round_half_up(r['pct'], 1)}%", ha=ha)
    ax.set_xlabel("年の何日目か"); ax.set_ylabel("15分より大きく外れる時間（%）")
    ax.set_title("割合がいちばん小さいのは、冬の節目の前と後")
    save(fig, "a4114_share_by_day.png", SRC + "。読める時間を5分おきに数えた")

    # 図2：時刻ごとの外れ
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (n, q) in zip(axes, SEASONS):
        k = d == q; ax.axhspan(-15, 15, color=GRAY, alpha=.3, lw=0); ax.axhline(0, color=INK, lw=.7)
        ax.plot(h[k] / 15, e[k], color=ORANGE, lw=2.2); ax.set_title(f"{n}（{q}日目）", fontsize=12); ax.set_xlabel("南中からの時間"); ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xlim(-7.2, 7.2)
    axes[0].set_ylabel("読んだ時刻の外れ（分。正は進み）")
    fig.suptitle("影の向きを1時間15度で読んだときの外れ。灰色の帯が±15分", y=1.02, fontsize=12.5)
    fig.tight_layout(); save(fig, "a4114_miss_by_hour.png", SRC)

    # 図3：1日に合わせて付け直した印
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    pick = [("1時間\n15度ずつ", rows[0], ORANGE), ("夏の1日\nの印", rows[4], GRAY), ("春の1日\nの印", rows[5], GRAY), ("冬の1日\nの印", rows[6], GRAY)]
    for ax, (n, q) in zip(axes, SEASONS):
        for i, (lab, r, c) in enumerate(pick):
            y = r[f"over15_{n}"]; ax.bar(i, y, color=c, width=.65); ax.text(i, y + 2, f"{round_half_up(y, 1)}", ha="center", fontsize=9.5)
        ax.set_xticks(range(4), [p[0] for p in pick], fontsize=8.5); ax.set_title(f"{n}の日に読む", fontsize=12); ax.set_ylim(0, 112)
    axes[0].set_ylabel("15分より大きく外れる時間（%）")
    fig.suptitle("1日に合わせて付けた印は、ほかの2つの季節の日では外れる", y=1.02, fontsize=12.5)
    fig.tight_layout(); save(fig, "a4114_marks_for_one_day.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
