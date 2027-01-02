"""4074 ±1日のぶれで書きとめた年の節目の日から1年の長さを見込み、両端の2つで割るときと全部に直線を当てるときの外れを比べる（暦の合わせ方）"""
import csv, json, time
from common import *
NO, RUNS = 4074, 40000
SRC = "出典：作成者が置いた架空の記録（乱数の種4074。記事4074）"
MIN = 1440.0
MEAN_ABS = math.sqrt(2 / math.pi)      # 山の形のばらつきで、大きさの平均÷標準偏差
r4 = lambda v: int(v) if isinstance(v, (int, np.integer)) else round_half_up(v, 4)
WAYS = (("ends", "両端の2つで割る", ORANGE), ("line", "全部に直線を当てる", BLUE))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert {len(r) for r in csv.reader(open(path, encoding="utf-8"))} == {len(head)}


def writers(years, span):
    """記録ごとの、書く人の番号（span 年ごとに替わる）"""
    return np.arange(years + 1) // span


def notes(years, blur=1.0, habit=0.0, span=10, seed=(NO, 1), runs=RUNS):
    """記録（日の番号）。habit は、書く人ごとの癖（いつも同じ日数だけずれる）の標準偏差"""
    rng = np.random.default_rng(list(seed))
    if not habit:
        return noted_days(rng, runs, years, blur)
    start = rng.random((runs, 1)); z = rng.standard_normal((runs, years + 1)); w = writers(years, span)
    b = rng.standard_normal((runs, w[-1] + 1)) * habit
    return np.floor(np.arange(years + 1) * YEAR + start + blur * z + b[:, w])


def weights(years):
    """見込みを「記録に重みを掛けて足したもの」と書いたときの重み"""
    t = np.arange(years + 1) - years / 2; e = np.zeros(years + 1); e[0], e[-1] = -1 / years, 1 / years
    return {"ends": e, "line": t / (t ** 2).sum()}


def formula_sd(years, blur=1.0, habit=0.0, span=10):
    """式の標準偏差（分）。ぶれと切り捨ての分（1/12日）は記録ごとに別々、癖は同じ人の記録に同じだけ効く"""
    w = writers(years, span)
    return {k: MIN * math.sqrt((blur ** 2 + 1 / 12) * (v ** 2).sum() + habit ** 2 * (np.bincount(w, weights=v) ** 2).sum()) for k, v in weights(years).items()}


def miss(x):
    """外れ（見込み−本当の長さ、分）"""
    return {"ends": (length_by_ends(x) - YEAR) * MIN, "line": (length_by_line(x) - YEAR) * MIN}


def summary(years, **k):
    m = miss(notes(years, **k)); f = formula_sd(years, **{a: b for a, b in k.items() if a in ("blur", "habit", "span")}); o = {}
    for key, v in m.items():
        o[key] = {"mean_abs_min": r4(np.abs(v).mean()), "half_width": r4(half_width(np.abs(v))), "sd_min": r4(v.std()), "formula_mean_abs_min": r4(MEAN_ABS * f[key]), "formula_sd_min": r4(f[key]),
                  "shorter_than_quarter_pct": r4(100.0 * float((v < (365.25 - YEAR) * MIN - 1e-6).mean())), "same_as_quarter_pct": r4(100.0 * float((np.abs(v - (365.25 - YEAR) * MIN) <= 1e-6).mean()))}
    o["line_closer_pct"] = r4(100.0 * float((np.abs(m["line"]) < np.abs(m["ends"])).mean()))
    return o


def missing(years, lost=0.3):
    """記録が lost の割合で、でたらめに抜けたとき。残った最初と最後で割る・残った全部に直線を当てる"""
    x = notes(years); keep = np.random.default_rng([NO, 2]).random(x.shape) >= lost
    n = np.arange(years + 1, dtype=float); c = keep.sum(1); ok = c >= 2
    first, last = keep.argmax(1), years - keep[:, ::-1].argmax(1); i = np.arange(len(x)); ok &= last > first
    ends = np.where(ok, (x[i, last] - x[i, first]) / np.maximum(last - first, 1), np.nan)
    t = n - (keep @ n / np.maximum(c, 1))[:, None]; line = np.where(ok, (x * t * keep).sum(1) / np.maximum((t ** 2 * keep).sum(1), 1e-9), np.nan)
    return {"used_runs": int(ok.sum()), "records_mean": r4(c.mean()), "ends": r4(np.nanmean(np.abs(ends - YEAR)) * MIN), "line": r4(np.nanmean(np.abs(line - YEAR)) * MIN)}


def ends_whole_days(years, cells=2000):
    """両端の外れの平均（分）。日の差が整数にしかならない分まで入れて、起こりうる組を全部足す（ぶれ1日）"""
    below = lambda v: 0.5 * (1 + math.erf(v / math.sqrt(2))); whole = math.floor(years * YEAR); part = years * YEAR - whole; total = 0.0
    for i in range(cells):
        u = (i + 0.5) / cells
        a = [(k, below(k + 1 - u) - below(k - u)) for k in range(-9, 10)]
        b = [(k, below(k + 1 - u - part) - below(k - u - part)) for k in range(-9, 11)]
        total += sum(p * q * abs(j - k - part) for k, p in a for j, q in b)
    return r4(total / cells / years * MIN)


def more_runs(years):
    """別の種10通り（各4万回、合わせて40万回）の平均"""
    q = [summary(years, seed=(NO * 100 + s, 1)) for s in range(11, 21)]
    f = lambda v: r4(sum(v) / len(v))
    return {k: f([v[k]["mean_abs_min"] for v in q]) for k, _, _ in WAYS} | {f"{k}_range": [min(v[k]["mean_abs_min"] for v in q), max(v[k]["mean_abs_min"] for v in q)] for k, _, _ in WAYS} | {"line_closer_pct": f([v["line_closer_pct"] for v in q])}


def cross(years, span=10):
    """式で、直線と両端の外れが並ぶ癖の大きさ（日）"""
    w = weights(years); g = writers(years, span); p = {k: ((v ** 2).sum() * 13 / 12, (np.bincount(g, weights=v) ** 2).sum()) for k, v in w.items()}
    d = p["line"][1] - p["ends"][1]
    return r4(math.sqrt((p["ends"][0] - p["line"][0]) / d)) if d > 0 else None


def main():
    t0 = time.time(); out = {"main": {}, "remakes5": {}}
    for y in (20, 100):
        out["main"][str(y)] = summary(y); q = [summary(y, seed=(NO * 100 + s, 1)) for s in range(1, 6)]
        out["remakes5"][str(y)] = {k: [min(v[k]["mean_abs_min"] for v in q), max(v[k]["mean_abs_min"] for v in q)] for k, _, _ in WAYS} | \
            {"shorter_ends": [min(v["ends"]["shorter_than_quarter_pct"] for v in q), max(v["ends"]["shorter_than_quarter_pct"] for v in q)], "shorter_line": [min(v["line"]["shorter_than_quarter_pct"] for v in q), max(v["line"]["shorter_than_quarter_pct"] for v in q)],
             "line_closer": [min(v["line_closer_pct"] for v in q), max(v["line_closer_pct"] for v in q)]}
    out["minutes_from_quarter_day_year"] = r4((365.25 - YEAR) * MIN)
    m20, m100 = out["main"]["20"], out["main"]["100"]
    out["ratio_ends_over_line"] = {"20": r4(m20["ends"]["mean_abs_min"] / m20["line"]["mean_abs_min"]), "100": r4(m100["ends"]["mean_abs_min"] / m100["line"]["mean_abs_min"])}
    out["more_runs_400000"] = {str(y): more_runs(y) for y in (20, 100)}
    out["ends_whole_days_min"] = {str(y): ends_whole_days(y) for y in (20, 100)}
    # 書く人の癖
    rows = []
    for y in (20, 100):
        for h in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            s = summary(y, habit=h); rows.append([y, 10, h] + [s[k][n] for k in ("ends", "line") for n in ("mean_abs_min", "half_width", "formula_mean_abs_min")] + [s["line_closer_pct"]])
        for span in (5, 20, 50):
            if span < y:
                s = summary(y, habit=1.0, span=span); rows.append([y, span, 1.0] + [s[k][n] for k in ("ends", "line") for n in ("mean_abs_min", "half_width", "formula_mean_abs_min")] + [s["line_closer_pct"]])
    head = ["years", "writer_changes_every_years", "habit_sd_days", "ends_mean_abs_min", "ends_half_width", "ends_formula", "line_mean_abs_min", "line_half_width", "line_formula", "line_closer_pct"]
    write(RES / "writer_habit.csv", head, rows); out["writer_habit"] = [dict(zip(head, r)) for r in rows]
    out["habit_remakes5"] = {}
    for y in (20, 100):
        for h in (1.0, 2.0):
            q = [summary(y, habit=h, seed=(NO * 100 + s, 1)) for s in range(1, 6)]
            out["habit_remakes5"][f"{y}_{h}"] = {k: [min(v[k]["mean_abs_min"] for v in q), max(v[k]["mean_abs_min"] for v in q)] for k, _, _ in WAYS}
    out["habit_where_equal_days_formula"] = {"20": cross(20), "100": cross(100)}
    # ぶれの大きさ
    rows = []
    for b in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0):
        r = [b]
        for y in (20, 100):
            s = summary(y, blur=b); r += [s["ends"]["mean_abs_min"], s["ends"]["formula_mean_abs_min"], s["line"]["mean_abs_min"], s["line"]["formula_mean_abs_min"]]
        rows.append(r)
    head = ["blur_sd_days"] + [f"{k}_{y}_{n}" for y in (20, 100) for k in ("ends", "line") for n in ("mean_abs_min", "formula_min")]
    write(RES / "blur.csv", head, rows); out["blur"] = [dict(zip(head, r)) for r in rows]
    # 年の数
    rows = []
    for y in (5, 10, 20, 30, 40, 50, 60, 80, 100, 200):
        s = summary(y, runs=RUNS if y <= 100 else 20000); rows.append([y] + [s[k][n] for k in ("ends", "line") for n in ("mean_abs_min", "formula_mean_abs_min", "shorter_than_quarter_pct")])
    head = ["years", "ends_mean_abs_min", "ends_formula_min", "ends_shorter_pct", "line_mean_abs_min", "line_formula_min", "line_shorter_pct"]
    write(RES / "by_years.csv", head, rows); out["by_years"] = [dict(zip(head, r)) for r in rows]
    f = {y: formula_sd(y) for y in range(20, 401)}
    out["years_to_halve_from_20_formula"] = {k: next(y for y in range(20, 401) if f[y][k] <= f[20][k] / 2) for k, _, _ in WAYS}
    out["line_years_as_good_as_100_ends_formula"] = next(y for y in range(20, 401) if f[y]["line"] <= f[100]["ends"])
    # 3割抜けたとき
    out["missing30"] = {str(y): missing(y) for y in (20, 100)}
    # 別の作り：1回ずつ、標準の当てはめの道具で直線を当てる
    gap = 0.0
    for y in (20, 100):
        x = notes(y)[:300]; g = [np.polyfit(np.arange(y + 1), v, 1)[0] for v in x]; gap = max(gap, float(np.abs(np.array(g) - length_by_line(x)).max() * MIN))
    out["another_way_largest_gap_min"] = r4(gap)
    m = {y: miss(notes(y)) for y in (20, 100)}
    write(DATA / "runs_first2000.csv", ["run", "ends_20_min", "line_20_min", "ends_100_min", "line_100_min"], [[i + 1] + [r4(m[y][k][i]) for y in (20, 100) for k in ("ends", "line")] for i in range(2000)])

    # ---- 図1：主な値 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for j, (k, nm, c) in enumerate(WAYS):
        for i, y in enumerate((20, 100)):
            s = out["main"][str(y)][k]; px = i + (j - .5) * .38
            ax.bar(px, s["mean_abs_min"], width=.36, color=c, label=nm if i == 0 else None); ax.text(px, s["mean_abs_min"] + 2, f"{round_half_up(s['mean_abs_min'], 1):.1f}分", ha="center")
            ax.plot([px - .2, px + .2], [s["formula_mean_abs_min"]] * 2, color=INK, ls=":", lw=1.8, label="式の値" if i == j == 0 else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["20年分（21個）", "100年分（101個）"]); ax.set_ylabel("1年の長さの外れの平均（分）"); ax.set_ylim(0, 98)
    ax.set_title("1日のぶれだけなら、直線の外れは両端の約半分・約4分の1（式どおり）"); ax.legend(frameon=False, loc="upper right")
    save(fig, "a4074_four_values.png", SRC)
    # ---- 図2：癖 ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6)); hh = np.linspace(0, 3, 61)
    for ax, y in zip(axs, (20, 100)):
        for k, nm, c in WAYS:
            ax.plot(hh, [MEAN_ABS * formula_sd(y, habit=h)[k] for h in hh], color=INK, ls=":", lw=1.3, label="式の値" if k == "line" else None)
            q = [r for r in out["writer_habit"] if r["years"] == y and r["writer_changes_every_years"] == 10]
            ax.plot([r["habit_sd_days"] for r in q], [r[f"{k}_mean_abs_min"] for r in q], color=c, marker="o", ms=6, lw=0, label=nm)
        ax.set_ylim(0, 350 if y == 20 else 60); ax.set_xlabel("書く人ごとの癖の大きさ（標準偏差、日）"); ax.set_title(f"{y}年分"); ax.set_ylabel("外れの平均（分）")
    axs[0].legend(frameon=False, loc="upper left"); fig.suptitle("10年ごとに書く人が替わると、20年分では癖1日あたりで並び、その先は両端が小さい", fontsize=12.5)
    fig.tight_layout(); save(fig, "a4074_writer_habit.png", SRC)
    # ---- 図3：ぶれが小さいとき ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4)); bs = [r["blur_sd_days"] for r in out["blur"]][:5]; xs = np.arange(len(bs))
    for ax, y in zip(axs, (20, 100)):
        for j, (k, nm, c) in enumerate(WAYS):
            v = [r[f"{k}_{y}_mean_abs_min"] for r in out["blur"]][:5]; g = [r[f"{k}_{y}_formula_min"] for r in out["blur"]][:5]
            ax.bar(xs + (j - .5) * .38, v, width=.36, color=c, label=nm)
            for i in xs: ax.plot([xs[i] + (j - .5) * .38 - .19, xs[i] + (j - .5) * .38 + .19], [g[i]] * 2, color=INK, ls=":", lw=1.6, label="式の値" if i == 0 and j == 1 else None)
        ax.set_xticks(xs); ax.set_xticklabels([f"{b:g}" for b in bs]); ax.set_xlabel("ぶれの大きさ（標準偏差、日）"); ax.set_ylabel("外れの平均（分）"); ax.set_title(f"{y}年分")
    axs[0].legend(frameon=False, loc="upper left"); fig.suptitle("ぶれがなくなると、数えた外れは式より小さくなる所がある（100年分の直線で差が大きい）", fontsize=12.5)
    fig.tight_layout(); save(fig, "a4074_small_blur.png", SRC)
    finish(out, t0)


def finish(out, t0):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    assert out["field_check"]["all_equal"]
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
