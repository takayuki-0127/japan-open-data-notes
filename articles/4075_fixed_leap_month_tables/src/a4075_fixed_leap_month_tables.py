"""4075 閏月を決まった表で入れると、新年の日が200年の間に何日の幅で動くか（暦の合わせ方）"""
import csv, json, time
from fractions import Fraction
from itertools import combinations
from common import *
NO, LOOK = 4075, 200
SRC = "出典：作成者が置いた架空の暦（記事4075）"
TABLES = ((3, 1, "3年に1回", ORANGE), (8, 3, "8年に3回", PURPLE), (11, 4, "11年に4回", GREEN), (19, 7, "19年に7回", BLUE))
r4 = lambda v: int(v) if isinstance(v, (int, np.integer)) else round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert {len(r) for r in csv.reader(open(path, encoding="utf-8"))} == {len(head)}


def even(p, q, years, turn=0):
    """なるべく等しい間で入れる表。年ごとに、閏月を入れるなら1。turn は回りの何年目から始めるか"""
    y = np.arange(years) + turn
    return ((y + 1) * q) // p - (y * q) // p


def packed(p, q, years):
    """回りの終わりの q 年にまとめて入れる表"""
    return (np.arange(years) % p >= p - q).astype(np.int64)


def new_year(leap):
    """年1〜の新年の日の、太陽の1年から見たずれ（日）。月は平均の長さ"""
    leap = np.atleast_2d(leap); y = np.arange(leap.shape[1])
    m = np.concatenate([np.zeros((len(leap), 1), dtype=np.int64), np.cumsum(12 + leap, axis=1)[:, :-1]], axis=1)
    return m, m * MONTH - y * YEAR


def width(leap):
    d = new_year(leap)[1]
    return d.max(1) - d.min(1)


def every_table(p, q, years=LOOK):
    """回りの p 年のうち q 年を選ぶ、すべての表の幅"""
    picks = np.array(list(combinations(range(p), q))); out = []
    for i in range(0, len(picks), 5000):
        one = np.zeros((len(picks[i:i + 5000]), p), dtype=np.int64); np.put_along_axis(one, picks[i:i + 5000], 1, axis=1)
        out.append(width(np.tile(one, (1, years // p + 1))[:, :years]))
    return picks, np.concatenate(out)


def true_start_width(p, q, shift=SHIFT, groups=200):
    """月の始まりを、速さの変わり方まで入れた始まりにしたときの幅。始める月を12か月ずつ替えて groups 通り"""
    k = moon_numbers(YEARS, 6, 20); day = day_of(moon_time(k), shift); m = new_year(even(p, q, LOOK))[0][0]
    return np.array([np.ptp(day[a + m] - np.arange(LOOK) * YEAR) for a in range(0, 12 * groups, 12)])


def by_marks(shift=SHIFT):
    """節目の入らない月を閏月にする決まりでの、新年の日のずれ（400年）。新年は、冬の節目の月から数えて、閏月を除いて2つ先の月の始まり"""
    k = moon_numbers(YEARS); nd = day_of(moon_time(k), shift); lm, at, _ = leap_months(nd, day_of(marks(12 * YEARS + 1), shift)); lm = set(lm.tolist()); out = []
    for y in range(YEARS):
        m = at[12 * y]; c = 0
        while c < 2:
            m += 1; c += m not in lm
        out.append(nd[m] - y * YEAR)
    return np.array(out)


def main():
    t0 = time.time(); out = {"tables": [], "years_seen": [], "every_table": []}; D = {}; ALL = {}
    for p, q, nm, _ in TABLES:
        lp = even(p, q, LOOK); m, d = new_year(lp); D[nm] = d[0]; w = float(width(lp)[0]); drift = (12 + q / p) * MONTH - YEAR
        whole = np.floor(m[0] * MONTH + .5) - np.arange(LOOK) * YEAR; ts = true_start_width(p, q)
        turns = [float(width(even(p, q, LOOK, s))[0]) for s in range(p)]
        cuts = [true_start_width(p, q, h / 24, 1)[0] for h in range(24)]
        # 別の作り：1か月ずつ数え、分数のまま足す
        mo, yr, at, late = Fraction("29.530588861"), Fraction("365.2422"), Fraction(0), []
        for y in range(LOOK):
            late.append(at - y * yr)
            for _ in range(12 + (1 if ((y + 1) * q) // p > (y * q) // p else 0)): at += mo
        out["tables"].append({"table": nm, "leap_years_in_cycle": (np.flatnonzero(lp[:p]) + 1).tolist(), "width_days": r4(w), "formula_days": r4(abs(drift) * (LOOK - p) + MONTH * (1 - 1 / p)),
                              "drift_per_year_days": r4(drift), "drift_200_years_days": r4(drift * LOOK), "written_in_days_width": r4(float(np.ptp(whole))), "turn_min": r4(min(turns)), "turn_max": r4(max(turns)),
                              "true_start_min": r4(ts.min()), "true_start_max": r4(ts.max()), "cuts24_min": r4(min(cuts)), "cuts24_max": r4(max(cuts)), "packed_width_days": r4(float(width(packed(p, q, LOOK))[0])),
                              "earliest_days": r4(d.min()), "latest_days": r4(d.max()), "another_way_gap_days": r4(abs(float(max(late) - min(late)) - w))})
        out["years_seen"].append({"table": nm, **{str(n): r4(float(width(even(p, q, n))[0])) for n in (19, 50, 100, 200, 400, 1000)}, **{f"packed_{n}": r4(float(width(packed(p, q, n))[0])) for n in (19, 200, 1000)}})
        long = new_year(even(p, q, 2000))[1][0]
        out["tables"][-1]["year_from_which_all_over_15_days"] = next((i + 1 for i in range(2000 - p) if (np.abs(long[i:i + p]) > 15).all()), None)
        picks, wd = every_table(p, q); ALL[nm] = wd
        out["every_table"].append({"table": nm, "ways": len(wd), "min": r4(wd.min()), "median": r4(np.median(wd)), "max": r4(wd.max()), "even_rank_from_smallest": int((wd < w - 1e-9).sum()) + 1,
                                   "same_as_min": int((wd < wd.min() + 1e-9).sum())})
    e8, e11 = out["tables"][1]["width_days"], out["tables"][2]["width_days"]; w19 = ALL["19年に7回"]
    out["tables19_wider_than_even8"] = {"count": int((w19 > e8).sum()), "pct": r4(100.0 * float((w19 > e8).mean())), "wider_than_even11_pct": r4(100.0 * float((w19 > e11).mean())), "wider_than_packed8_pct": r4(100.0 * float((w19 > out["tables"][1]["packed_width_days"]).mean())), "wider_than_even8_min_by_table_pct": r4(100.0 * float((w19 > ALL["8年に3回"].min()).mean()))}
    # 何年続けて入れるかと幅（19年に7回）
    picks, _ = every_table(19, 7); one = np.zeros((len(picks), 38), dtype=np.int64); np.put_along_axis(one, picks, 1, axis=1); one[:, 19:] = one[:, :19]
    run = np.zeros(len(picks), dtype=int); now = np.zeros(len(picks), dtype=int)
    for j in range(38):
        now = np.where(one[:, j] == 1, now + 1, 0); run = np.maximum(run, now)
    rows = [[int(r), int((run == r).sum()), r4(w19[run == r].min()), r4(np.median(w19[run == r])), r4(w19[run == r].max()), r4(100.0 * float((w19[run == r] > e8).mean()))] for r in range(1, 8)]
    head = ["leap_years_in_a_row", "ways", "min_width", "median_width", "max_width", "wider_than_even8_pct"]; write(RES / "tables19_by_run.csv", head, rows); out["tables19_by_run"] = [dict(zip(head, r)) for r in rows]
    # 回りごとに、並べ方をでたらめに決め直す
    rng = np.random.default_rng([NO, 1]); out["shuffled_each_cycle"] = []
    for p, q, nm, _ in TABLES:
        n = LOOK // p + 1; u = rng.random((4000, n, p)); lp = (u.argsort(2).argsort(2) < q).astype(np.int64).reshape(4000, -1)[:, :LOOK]; s = width(lp)
        out["shuffled_each_cycle"].append({"table": nm, "runs": 4000, "mean": r4(s.mean()), "p10": r4(np.sort(s)[399]), "p90": r4(np.sort(s)[3599])})
    # 節目で決める閏月
    b = by_marks(); out["by_marks_200_years"] = [r4(float(np.ptp(b[a:a + LOOK]))) for a in (0, 100, 200)]
    write(DATA / "new_year_by_year.csv", ["year"] + [f"{p}y_{q}_days" for p, q, _, _ in TABLES] + ["19y_7_packed_days"], [[y + 1] + [r4(D[nm][y]) for _, _, nm, _ in TABLES] + [r4(new_year(packed(19, 7, LOOK))[1][0][y])] for y in range(LOOK)])
    write(RES / "years_seen.csv", list(out["years_seen"][0]), [list(r.values()) for r in out["years_seen"]])

    # ---- 図1：新年の日のずれ ----
    fig, axs = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw={"height_ratios": [1, 1]}); y = np.arange(1, LOOK + 1)
    for p, q, nm, c in TABLES: axs[0].plot(y, D[nm], color=c, lw=1.3, label=nm)
    axs[0].set_title("なるべく等しい間で入れる：3年に1回は200年で200日あまり早くなる"); axs[0].legend(frameon=False, ncol=2, loc="lower left"); axs[0].set_ylabel("新年の日のずれ（日）")
    axs[1].plot(y, new_year(packed(19, 7, LOOK))[1][0], color=GRAY, lw=1.3, label="19年に7回・回りの終わりの7年にまとめる")
    axs[1].plot(y, D["8年に3回"], color=PURPLE, lw=1.3, label="8年に3回・等しい間"); axs[1].plot(y, D["19年に7回"], color=BLUE, lw=1.5, label="19年に7回・等しい間")
    axs[1].set_title("同じ19年に7回でも、まとめて入れると8年に3回より大きくゆれる"); axs[1].legend(frameon=False, loc="lower left", fontsize=9.5); axs[1].set_ylabel("新年の日のずれ（日）"); axs[1].set_ylim(-250, 70); axs[1].set_xlabel("年")
    for ax in axs: ax.axhline(0, color=INK, lw=.7)
    fig.tight_layout(); save(fig, "a4075_new_year_drift.png", SRC)
    # ---- 図2：見る年数 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); n = [19, 50, 100, 200, 400, 1000]
    for (p, q, nm, c), r in zip(TABLES, out["years_seen"]):
        v = [r[str(a)] for a in n]; ax.plot(n, v, color=c, marker="o", ms=5, lw=2, label=nm); ax.text(1050, v[-1] * (.9 if p == 11 else 1.06 if p == 8 else 1), f"{round_half_up(v[-1], 0):,.0f}日", color=c, va="center", fontsize=10)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(n); ax.set_xticklabels([f"{a:,}" for a in n]); ax.set_yticks([30, 100, 300, 1000]); ax.set_yticklabels(["30", "100", "300", "1,000"]); ax.minorticks_off(); ax.set_xlim(17, 1500)
    ax.set_xlabel("見る年数（年。目盛りは等しい倍率の幅）"); ax.set_ylabel("新年の日の動く幅（日）"); ax.set_title("19年だけ見ると、8年・11年・19年の表の幅はほとんど同じ"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a4075_years_seen.png", SRC)
    # ---- 図3：19年に7回のすべての並べ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); ax.hist(w19, bins=np.arange(25, 136, 5), color=LIGHT, edgecolor="white", lw=.6)
    top = ax.get_ylim()[1] * 1.22; ax.set_ylim(0, top)
    for v, c, s, h, al in ((out["tables"][3]["width_days"], BLUE, "19年に7回\n等しい間", .97, "left"), (e8, PURPLE, "8年に3回\n等しい間", .97, "left"), (out["tables"][3]["packed_width_days"], INK, "19年に7回\n7年続けて", .97, "right")):
        ax.axvline(v, color=c, lw=1.8, ls="--"); ax.text(v + (1 if al == "left" else -1), top * h, s, color=c, va="top", ha=al, fontsize=10)
    ax.set_xlabel("新年の日の、200年の間に動く幅（日）"); ax.set_ylabel("並べ方の数"); ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}")); ax.set_title("19年のうち7年を選ぶ50,388通りの並べ方と、動く幅")
    save(fig, "a4075_every_table.png", SRC)
    finish(out, t0)


def finish(out, t0):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    assert out["field_check"]["all_equal"]
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
